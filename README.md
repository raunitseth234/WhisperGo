# 🎙 VoiceTyper — Real-time Speech to Text for Mac

Speak in **English or Hindi**, text appears instantly in any app — just like WhisperFlow.  
Works in Notes, Chrome, WhatsApp, Telegram, Word — anywhere you can type.

---

## ⚡ Quick Start

**Step 1 — Install (run once):**
```bash
cd ~/WhisperTyper
./setup.sh
```

**Step 2 — Download AI model (run once, ~1.5 GB):**
```bash
.venv/bin/python3 download_model.py
```

**Step 3 — Launch:**
```bash
./run.sh
```

---

## 🕹 How to Use

| Action | What to do |
|--------|-----------|
| **Start real-time typing** | Press **Right ⌥ Option** key **once** |
| **Speak** | Talk naturally in English or Hindi — text types live! |
| **Stop** | Press **Right ⌥ Option** key **again** |

> Works in **any app** — text is typed directly at your cursor position.
> You can also switch between **Toggle mode** (default) and **Hold-to-Talk** in the menu bar (`Mode` submenu).

---

## 📊 Menu Bar Icons

| Icon | Meaning |
|------|---------|
| `⏳` | Loading AI model |
| `A` | Ready — press Right ⌥ to start |
| `🔴` | Listening & typing in real time |
| `⚡` | Finishing final transcription |

---

## 🔧 First-Time Permissions (macOS)

The first time you run VoiceTyper, macOS will ask for two permissions:

1. **Microphone** — to hear your voice (prompted automatically)
2. **Accessibility** — to type into other apps

   > System Settings → Privacy & Security → Accessibility → click `+` → add **Terminal**

---

## 🤖 Accuracy Settings

You can switch models from the menu bar:

| Model | Download | Speed | Best for |
|-------|----------|-------|---------|
| `small` | 460 MB | ⚡⚡⚡ Fastest | Quick English notes |
| `medium` | 1.5 GB | ⚡⚡ Fast | Balanced English + Hindi |
| `large-v3` | 3 GB | ⚡ Accurate | **Best Hindi + English** (default) |

---

## 📁 Project Files

```
WhisperTyper/
├── app.py              ← Main app (menu bar + recording + transcription)
├── download_model.py   ← One-time model downloader
├── setup.sh            ← Install all dependencies
├── run.sh              ← Launch the app
└── .venv/              ← Python virtual environment
```

---

## 💡 Tips

- **Mix languages freely** — say "aaj ka weather kaisa hai" or switch mid-sentence
- **Speak naturally** — no need to pause between words
- **Text appears on pauses** — natural sentence breaks trigger transcription
- If text types in the wrong app — click your target app first, then hold the hotkey
