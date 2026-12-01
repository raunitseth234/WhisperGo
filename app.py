#!/usr/bin/env python3
"""
VoiceTyper — Real-time Speech to Text for Mac
Supports English & Hindi | Types directly into any app
Press Right ⌥ Option once → Speak in real time → Press Right ⌥ again to stop

Fast single-pass MLX Whisper (Apple Silicon Metal GPU) + low-voice AGC
+ instant native Quartz/NSPasteboard typing.
"""

import threading
import time
import queue
import re
import sys

import numpy as np
import sounddevice as sd
from scipy.signal import butter, sosfilt, sosfilt_zi
import rumps
import AppKit
import Quartz
import ApplicationServices
import mlx.core as mx
import mlx_whisper
from mlx_whisper.audio import log_mel_spectrogram, pad_or_trim, N_SAMPLES, N_FRAMES
from mlx_whisper.decoding import DecodingOptions, decode
from mlx_whisper.transcribe import ModelHolder
from huggingface_hub import snapshot_download
from pynput import keyboard as kb

# ─────────────────────────────────────────────────────────
#  CONFIG  (you can tweak these)
# ─────────────────────────────────────────────────────────
MODELS = {
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "medium":   "mlx-community/whisper-medium-mlx",
    "small":    "mlx-community/whisper-small-mlx",
}
DEFAULT_MODEL     = "large-v3"    # best Hindi + English accuracy

HOTKEY            = kb.Key.alt_r  # Right Option ⌥ key
SAMPLE_RATE       = 16000
CHUNK_SECS        = 0.08          # 80 ms audio frames
PRE_SPEECH_CHUNKS = 5             # ~0.40s pre-roll so soft starting syllables aren't clipped
PAUSE_SECS        = 0.42          # snappy natural pause → flush immediately
SOFT_BREAK_SECS   = 3.5           # during continuous speech, split at next breath dip
MICRO_DIP_SECS    = 0.20          # 200ms dip between clauses
MAX_SEG_SECS      = 6.5           # cap so nonstop speech streams smoothly in real time
MIN_SPEECH_RMS    = 0.0010        # sensitive to quiet / low voices
MIN_SPEECH_PEAK   = 0.0035
TOGGLE_DEBOUNCE   = 0.18          # seconds between hotkey toggles

# 80 Hz high-pass filter removes DC offset, Mac fan hum & desk rumble
HP_SOS = butter(2, 80, btype="highpass", fs=SAMPLE_RATE, output="sos")
ARTIFACT_RE = re.compile(
    r"(\[[^\]]*\]|\([^)]*(?:music|applause|silence|laughter|blank)[^)]*\)|♪+)",
    re.IGNORECASE,
)
VK_ANSI_V = 9
# ─────────────────────────────────────────────────────────


class VoiceTyper(rumps.App):
    def __init__(self):
        super().__init__("⏳", quit_button=None)

        # ── State ─────────────────────────────────────────
        self.model_key       = DEFAULT_MODEL
        self.model_repo      = MODELS[DEFAULT_MODEL]
        self.model_path      = None
        self.model_ready     = False
        self.load_error      = None
        self.model_lock      = threading.Lock()

        self.toggle_mode     = True       # True = press once to start, press again to stop
        self.lang_mode       = "auto"     # "auto" (EN+HI) | "en" | "hi"

        self.is_recording    = False
        self.is_transcribing = False
        self.hotkey_down     = False
        self.last_toggle_ts  = 0.0

        self.buf_lock        = threading.Lock()
        self.audio_buffer    = []
        self.silence_count   = 0
        self.micro_dip_count = 0
        self.speech_chunks   = 0
        self.has_speech      = False
        self.noise_floor     = 0.0012
        self.vad_zi          = sosfilt_zi(HP_SOS) * 0.0

        self.session_context = ""
        self.last_lang       = None
        self._clip_lock      = threading.Lock()
        self._restore_timer  = None
        self._saved_clip     = None

        self.stream          = None
        self.listener        = None
        self.transcribe_q    = queue.Queue()

        self._last_title     = None
        self._last_status    = None

        # ── Menu ──────────────────────────────────────────
        self.status_item = rumps.MenuItem("Loading model…", callback=None)
        self.toggle_btn  = rumps.MenuItem("Start Recording", callback=self._menu_toggle_recording)

        self.mode_menu = rumps.MenuItem("Mode")
        self.mode_toggle_item = rumps.MenuItem(
            "Press Right ⌥ to start / stop", callback=self._select_toggle_mode
        )
        self.mode_hold_item = rumps.MenuItem(
            "Hold Right ⌥ to talk", callback=self._select_hold_mode
        )
        self.mode_toggle_item.state = 1
        self.mode_menu.add(self.mode_toggle_item)
        self.mode_menu.add(self.mode_hold_item)

        self.lang_menu = rumps.MenuItem("Language")
        self.lang_auto_item = rumps.MenuItem("Auto (English + हिंदी)", callback=lambda _: self._set_lang("auto"))
        self.lang_en_item   = rumps.MenuItem("English only",            callback=lambda _: self._set_lang("en"))
        self.lang_hi_item   = rumps.MenuItem("Hindi only (हिंदी)",      callback=lambda _: self._set_lang("hi"))
        self.lang_auto_item.state = 1
        self.lang_menu.add(self.lang_auto_item)
        self.lang_menu.add(self.lang_en_item)
        self.lang_menu.add(self.lang_hi_item)

        self.model_menu = rumps.MenuItem("Model")
        self.model_items = {
            "large-v3": rumps.MenuItem("large-v3 — best accuracy", callback=lambda _: self._switch_model("large-v3")),
            "medium":   rumps.MenuItem("medium — balanced fast",   callback=lambda _: self._switch_model("medium")),
            "small":    rumps.MenuItem("small — fastest",          callback=lambda _: self._switch_model("small")),
        }
        self.model_items[self.model_key].state = 1
        for k in ("large-v3", "medium", "small"):
            self.model_menu.add(self.model_items[k])

        self.menu = [
            self.status_item,
            self.toggle_btn,
            None,
            self.mode_menu,
            self.lang_menu,
            self.model_menu,
            None,
            rumps.MenuItem("How to use", callback=self.show_help),
            rumps.MenuItem("Quit", callback=self.quit_app),
        ]

        # ── Boot ──────────────────────────────────────────
        self.ui_timer = rumps.Timer(self._sync_ui, 0.08)
        self.ui_timer.start()

        threading.Thread(target=self._warm_up_model, daemon=True).start()
        threading.Thread(target=self._transcription_worker, daemon=True).start()

    # ─────────────── Main-thread UI sync ─────────────────

    def _desired_ui(self):
        if self.load_error:
            return "❌", f"❌  Error: {self.load_error}", "Start Recording"
        if not self.model_ready:
            return "⏳", f"⏳  Loading {self.model_key} model…", "Start Recording"
        if self.is_recording:
            hint = "Press Right ⌥ to stop" if self.toggle_mode else "Release Right ⌥ to stop"
            return "🔴", f"🔴  Listening — {hint}", "Stop Recording"
        if self.is_transcribing or not self.transcribe_q.empty():
            return "⚡", "⚡  Finishing transcription…", "Start Recording"
        if not ApplicationServices.AXIsProcessTrusted():
            return "A", "⚠️  Enable Accessibility for Terminal", "Start Recording"
        hint = "Press Right ⌥ to start" if self.toggle_mode else "Hold Right ⌥ to talk"
        return "A", f"✅  Ready — {hint}", "Start Recording"

    def _sync_ui(self, _):
        title, status, btn_title = self._desired_ui()
        if title != self._last_title:
            self.title = title
            self._last_title = title
        if status != self._last_status:
            self.status_item.title = status
            self._last_status = status
        if self.toggle_btn.title != btn_title:
            self.toggle_btn.title = btn_title

    # ─────────────── Menu actions ────────────────────────

    def _menu_toggle_recording(self, _):
        if self.is_recording:
            self._stop_recording()
        else:
            self._start_recording()

    def _select_toggle_mode(self, _):
        self.toggle_mode = True
        self.mode_toggle_item.state = 1
        self.mode_hold_item.state   = 0

    def _select_hold_mode(self, _):
        self.toggle_mode = False
        self.mode_toggle_item.state = 0
        self.mode_hold_item.state   = 1

    def _set_lang(self, lang):
        self.lang_mode = lang
        self.lang_auto_item.state = 1 if lang == "auto" else 0
        self.lang_en_item.state   = 1 if lang == "en" else 0
        self.lang_hi_item.state   = 1 if lang == "hi" else 0

    def _switch_model(self, key):
        if key == self.model_key and self.model_ready:
            return
        self.model_key = key
        self.model_repo = MODELS[key]
        for k, item in self.model_items.items():
            item.state = 1 if k == key else 0
        self.model_ready = False
        self.load_error = None
        threading.Thread(target=self._warm_up_model, daemon=True).start()

    # ─────────────── Model loading (offline-first) ───────

    def _resolve_model_path(self, repo):
        """Use local cache immediately if available; only download if missing."""
        try:
            return snapshot_download(repo_id=repo, local_files_only=True)
        except Exception:
            return snapshot_download(repo_id=repo, local_files_only=False)

    def _warm_up_model(self):
        """Load cached model & pre-compile Metal shaders for instant first use."""
        self.load_error = None
        try:
            local_path = self._resolve_model_path(self.model_repo)
            dummy = np.zeros(int(SAMPLE_RATE * 0.5), dtype=np.float32)

            with self.model_lock:
                self.model_path = local_path
                model = ModelHolder.get_model(local_path, mx.float16)
                mel = log_mel_spectrogram(dummy, n_mels=model.dims.n_mels, padding=N_SAMPLES)
                mel_seg = pad_or_trim(mel, N_FRAMES, axis=-2).astype(mx.float16)
                feats = model.encoder(mel_seg[None])[0]
                model.detect_language(feats)
                decode(
                    model,
                    feats,
                    DecodingOptions(
                        language="en",
                        task="transcribe",
                        temperature=0.0,
                        without_timestamps=True,
                        sample_len=16,
                    ),
                )
                self.model_ready = True

            if self.listener is None:
                self._start_hotkey_listener()

        except Exception as e:
            self.load_error = str(e)
            print(f"[VoiceTyper] Model load error: {e}", file=sys.stderr)

    # ─────────────── Hotkey listener ─────────────────────

    def _start_hotkey_listener(self):
        def on_press(key):
            if key != HOTKEY or self.hotkey_down:
                return
            self.hotkey_down = True

            if self.toggle_mode:
                now = time.monotonic()
                if now - self.last_toggle_ts < TOGGLE_DEBOUNCE:
                    return
                self.last_toggle_ts = now
                if self.is_recording:
                    self._stop_recording()
                else:
                    self._start_recording()
            else:
                if not self.is_recording:
                    self._start_recording()

        def on_release(key):
            if key != HOTKEY:
                return
            self.hotkey_down = False
            if not self.toggle_mode and self.is_recording:
                self._stop_recording()

        self.listener = kb.Listener(
            on_press=on_press, on_release=on_release, daemon=True
        )
        self.listener.start()

    # ─────────────── Recording & low-voice VAD ───────────

    def _reset_buffer_unlocked(self):
        self.audio_buffer    = []
        self.silence_count   = 0
        self.micro_dip_count = 0
        self.speech_chunks   = 0
        self.has_speech      = False

    def _start_recording(self):
        if not self.model_ready:
            try:
                rumps.notification("VoiceTyper", "", "Model still loading — please wait a moment.")
            except Exception:
                pass
            return

        if self.is_recording:
            return

        with self.buf_lock:
            self._reset_buffer_unlocked()
            self.noise_floor     = 0.0012
            self.vad_zi          = sosfilt_zi(HP_SOS) * 0.0
            self.session_context = ""
            self.last_lang       = None

        self.is_recording = True

        def audio_callback(indata, frames, t, status):
            if not self.is_recording:
                return

            chunk = indata.copy().flatten()
            seg_to_queue = None

            with self.buf_lock:
                if not self.is_recording:
                    return

                clean_chunk, self.vad_zi = sosfilt(HP_SOS, chunk, zi=self.vad_zi)
                speech_rms = float(np.sqrt(np.mean(clean_chunk ** 2) + 1e-10))

                if speech_rms < self.noise_floor * 1.8:
                    self.noise_floor = min(
                        0.010, max(0.0003, 0.90 * self.noise_floor + 0.10 * speech_rms)
                    )

                silence_thresh = max(0.0020, self.noise_floor * 2.2)
                speech_trigger = max(0.0025, self.noise_floor * 2.6)

                self.audio_buffer.append(chunk)

                if speech_rms >= speech_trigger:
                    self.has_speech = True
                    self.speech_chunks += 1
                    self.silence_count = 0
                    self.micro_dip_count = 0
                elif speech_rms < silence_thresh:
                    self.silence_count += 1
                    self.micro_dip_count += 1
                else:
                    self.silence_count = 0
                    self.micro_dip_count += 1

                if not self.has_speech:
                    if len(self.audio_buffer) > PRE_SPEECH_CHUNKS:
                        self.audio_buffer = self.audio_buffer[-PRE_SPEECH_CHUNKS:]
                    return

                silence_secs   = self.silence_count * CHUNK_SECS
                micro_dip_secs = self.micro_dip_count * CHUNK_SECS
                total_secs     = len(self.audio_buffer) * CHUNK_SECS

                should_flush = (
                    (silence_secs >= PAUSE_SECS and self.speech_chunks >= 3 and total_secs >= 0.55)
                    or (total_secs >= SOFT_BREAK_SECS and micro_dip_secs >= MICRO_DIP_SECS and self.speech_chunks >= 6)
                    or (total_secs >= MAX_SEG_SECS)
                )

                if should_flush:
                    seg_to_queue = np.concatenate(self.audio_buffer)
                    self._reset_buffer_unlocked()

            if seg_to_queue is not None:
                self.transcribe_q.put(seg_to_queue)

        try:
            self.stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=int(SAMPLE_RATE * CHUNK_SECS),
                callback=audio_callback,
            )
            self.stream.start()
        except Exception as e:
            self.is_recording = False
            print(f"[VoiceTyper] Microphone error: {e}", file=sys.stderr)
            try:
                rumps.notification("VoiceTyper", "Microphone Error", str(e))
            except Exception:
                pass

    def _stop_recording(self):
        self.is_recording = False

        stream = self.stream
        self.stream = None
        if stream:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

        seg_to_queue = None
        with self.buf_lock:
            if self.audio_buffer and self.has_speech:
                seg_to_queue = np.concatenate(self.audio_buffer)
            self._reset_buffer_unlocked()

        if seg_to_queue is not None:
            self.transcribe_q.put(seg_to_queue)

    # ─────────────── Single-pass audio + EN/HI inference ─

    def _prepare_audio(self, audio):
        """
        Clean <80 Hz rumble and apply automatic gain normalization so low/soft
        voices sound crisp without amplifying pure silence.
        """
        x = audio - np.mean(audio)
        x = sosfilt(HP_SOS, x).astype(np.float32)

        rms = float(np.sqrt(np.mean(x ** 2) + 1e-10))
        peak = float(np.max(np.abs(x)))

        if rms < MIN_SPEECH_RMS or peak < MIN_SPEECH_PEAK:
            return None

        p99 = float(np.percentile(np.abs(x), 99.5))
        gain = min(20.0, 0.07 / max(rms, 1e-4), 0.70 / max(p99, 1e-4))
        if gain > 1.0:
            x = np.clip(x * gain, -0.98, 0.98).astype(np.float32)

        return x

    def _select_en_or_hi(self, probs, duration_secs):
        """Strictly classify between English ('en') and Hindi ('hi') only."""
        en_prob = probs.get("en", 0.0)
        hi_prob = (
            probs.get("hi", 0.0)
            + 0.85 * probs.get("ur", 0.0)
            + 0.30 * probs.get("ne", 0.0)
            + 0.30 * probs.get("mr", 0.0)
        )

        if duration_secs < 1.8 and self.last_lang in ("en", "hi"):
            if abs(hi_prob - en_prob) < 0.12:
                return self.last_lang

        return "hi" if hi_prob > en_prob else "en"

    def _clean_text(self, raw_text):
        """Strip non-speech artifacts and normalize punctuation spacing."""
        text = ARTIFACT_RE.sub("", raw_text)
        text = re.sub(r"\s+([,.;:!?।])", r"\1", text)
        text = re.sub(r"\s{2,}", " ", text).strip()
        if not text or not any(ch.isalnum() for ch in text):
            return ""
        return text

    def _transcribe_single_pass(self, audio):
        """
        Encode audio ONCE on Metal GPU, detect EN vs HI from those features,
        and decode directly without timestamp overhead (~2x faster).
        """
        duration_secs = len(audio) / SAMPLE_RATE

        # Safety fallback if an unusually long (>28s) clip ever arrives
        if len(audio) > SAMPLE_RATE * 28:
            lang = None if self.lang_mode == "auto" else self.lang_mode
            res = mlx_whisper.transcribe(
                audio,
                path_or_hf_repo=self.model_path,
                language=lang,
                task="transcribe",
                verbose=None,
                temperature=(0.0, 0.2),
                without_timestamps=True,
            )
            return lang or res.get("language", "en"), self._clean_text(res.get("text", ""))

        model = ModelHolder.get_model(self.model_path, mx.float16)
        mel = log_mel_spectrogram(audio, n_mels=model.dims.n_mels, padding=N_SAMPLES)
        mel_seg = pad_or_trim(mel, N_FRAMES, axis=-2).astype(mx.float16)

        # Single encoder forward pass shared by language ID and decoding
        audio_features = model.encoder(mel_seg[None])[0]

        if self.lang_mode == "auto":
            _, probs = model.detect_language(audio_features)
            lang = self._select_en_or_hi(probs, duration_secs)
        else:
            lang = self.lang_mode

        prompt = (
            self.session_context[-120:]
            if (self.session_context and lang == self.last_lang)
            else None
        )
        max_tokens = min(140, max(32, int(duration_secs * 14) + 24))

        res = decode(
            model,
            audio_features,
            DecodingOptions(
                language=lang,
                task="transcribe",
                temperature=0.0,
                without_timestamps=True,
                sample_len=max_tokens,
                prompt=prompt,
            ),
        )

        # Single-step fallback only if decoding got stuck in repetition
        if res.compression_ratio > 2.4:
            res = decode(
                model,
                audio_features,
                DecodingOptions(
                    language=lang,
                    task="transcribe",
                    temperature=0.2,
                    without_timestamps=True,
                    sample_len=max_tokens,
                    prompt=prompt,
                ),
            )

        if res.no_speech_prob > 0.72 or (res.no_speech_prob > 0.55 and res.avg_logprob < -0.60):
            return lang, ""

        return lang, self._clean_text(res.text)

    def _transcription_worker(self):
        """Dedicated thread: enhances audio → single-pass EN/HI decode → types."""
        while True:
            try:
                audio = self.transcribe_q.get(timeout=0.3)
            except queue.Empty:
                continue

            if not self.model_ready or not self.model_path:
                continue

            if len(audio) < int(SAMPLE_RATE * 0.22):
                continue

            enhanced = self._prepare_audio(audio)
            if enhanced is None:
                continue

            self.is_transcribing = True
            try:
                with self.model_lock:
                    lang, text = self._transcribe_single_pass(enhanced)

                if text:
                    self.last_lang = lang
                    self.session_context = (self.session_context + " " + text).strip()[-220:]
                    self._type_into_app(text + " ")

            except Exception as e:
                print(f"[VoiceTyper] Transcription error: {e}", file=sys.stderr)

            finally:
                self.is_transcribing = False

    # ─────────────── Instant native typing ───────────────

    def _cancel_restore_timer_unlocked(self):
        if self._restore_timer is not None:
            self._restore_timer.cancel()
            self._restore_timer = None

    def _schedule_clipboard_restore(self, expected_text):
        with self._clip_lock:
            self._cancel_restore_timer_unlocked()
            if self._saved_clip is None:
                return

            def restore():
                with self._clip_lock:
                    saved = self._saved_clip
                    if saved is None:
                        return
                    try:
                        pb = AppKit.NSPasteboard.generalPasteboard()
                        current = pb.stringForType_(AppKit.NSPasteboardTypeString)
                        if current == expected_text:
                            pb.clearContents()
                            pb.setString_forType_(saved, AppKit.NSPasteboardTypeString)
                    except Exception:
                        pass
                    finally:
                        self._saved_clip = None
                        self._restore_timer = None

            self._restore_timer = threading.Timer(0.35, restore)
            self._restore_timer.daemon = True
            self._restore_timer.start()

    def _type_into_app(self, text):
        """
        Instant (~10ms) UTF-8 safe typing at cursor via NSPasteboard + Quartz Cmd+V,
        preserving the user's original clipboard after the paste settles.
        """
        pb = AppKit.NSPasteboard.generalPasteboard()
        with self._clip_lock:
            self._cancel_restore_timer_unlocked()
            if self._saved_clip is None:
                prev = pb.stringForType_(AppKit.NSPasteboardTypeString)
                if prev is not None:
                    self._saved_clip = str(prev)

        pb.clearContents()
        pb.setString_forType_(text, AppKit.NSPasteboardTypeString)

        ev_down = Quartz.CGEventCreateKeyboardEvent(None, VK_ANSI_V, True)
        Quartz.CGEventSetFlags(ev_down, Quartz.kCGEventFlagMaskCommand)
        ev_up = Quartz.CGEventCreateKeyboardEvent(None, VK_ANSI_V, False)
        Quartz.CGEventSetFlags(ev_up, Quartz.kCGEventFlagMaskCommand)

        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_down)
        time.sleep(0.008)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_up)
        time.sleep(0.04)

        self._schedule_clipboard_restore(text)

    # ─────────────── Help & Quit ─────────────────────────

    def show_help(self, _):
        rumps.alert(
            title="VoiceTyper — How to use",
            message=(
                "1. Click where you want to type (any app)\n"
                "2. Press Right ⌥ (Option) once to start\n"
                "3. Speak naturally in English or Hindi — text types live!\n"
                "4. Press Right ⌥ again when done to stop\n\n"
                "──────────────────────────────────\n"
                "🔴 Listening   ⚡ Finishing   A Ready\n\n"
                "Tip: Open the menu to switch between\n"
                "Toggle / Hold mode, Language, or Model."
            ),
            ok="Got it!",
        )

    def quit_app(self, _):
        self.is_recording = False
        with self._clip_lock:
            self._cancel_restore_timer_unlocked()
        if self.stream:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
        if self.listener:
            self.listener.stop()
        rumps.quit_application()


if __name__ == "__main__":
    VoiceTyper().run()
