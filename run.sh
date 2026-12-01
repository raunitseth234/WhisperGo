#!/bin/bash
# ─────────────────────────────────────────────────
#  VoiceTyper — Launch Script
# ─────────────────────────────────────────────────

set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="$DIR/.venv"
PYTHON="$VENV/bin/python3"

# Check venv exists
if [ ! -f "$PYTHON" ]; then
    echo "❌  Virtual environment not found. Please run ./setup.sh first."
    exit 1
fi

# Check core deps
if ! "$PYTHON" -c "import mlx_whisper, sounddevice, rumps, pynput" 2>/dev/null; then
    echo "❌  Missing Python packages. Please run ./setup.sh first."
    exit 1
fi

echo ""
echo "A  Starting VoiceTyper…"
echo "   Model will load in ~2-5 seconds from local cache."
echo "   Press Right ⌥ (Option) once to start, press again to stop."
echo "   Look for the A icon in your menu bar."
echo ""

cd "$DIR"
"$PYTHON" app.py
