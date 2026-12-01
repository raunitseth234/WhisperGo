#!/bin/bash
# ─────────────────────────────────────────────────────
#  VoiceTyper — One-time Setup Script
#  Run this ONCE to install everything needed
# ─────────────────────────────────────────────────────

set -e
DIR="$(cd "$(dirname "$0")" && pwd)"

BOLD="\033[1m"
GREEN="\033[0;32m"
YELLOW="\033[1;33m"
RED="\033[0;31m"
NC="\033[0m"

echo ""
echo -e "${BOLD}🎙  VoiceTyper — Setup${NC}"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# ── 1. Homebrew ───────────────────────────────────────
echo -e "${BOLD}[1/4] Checking Homebrew…${NC}"
if ! command -v brew &>/dev/null; then
    echo -e "${YELLOW}  Installing Homebrew…${NC}"
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
fi
echo -e "${GREEN}  ✅  Homebrew ready${NC}"
echo ""

# ── 2. System packages ────────────────────────────────
echo -e "${BOLD}[2/4] Installing system packages…${NC}"
brew install python@3.11 portaudio ffmpeg pkgconf 2>&1 | grep -E "✅|🍺|Already|Skipping|Error" || true
echo -e "${GREEN}  ✅  System packages ready${NC}"
echo ""

# ── 3. Python venv ────────────────────────────────────
echo -e "${BOLD}[3/4] Setting up Python environment…${NC}"
PYTHON="/opt/homebrew/bin/python3.11"
VENV="$DIR/.venv"

if [ ! -d "$VENV" ]; then
    "$PYTHON" -m venv "$VENV"
    echo -e "${GREEN}  ✅  Virtual environment created${NC}"
else
    echo -e "${GREEN}  ✅  Virtual environment already exists${NC}"
fi

echo "  Installing packages (mlx-whisper, sounddevice, rumps, pynput)…"
"$VENV/bin/pip" install --quiet mlx-whisper sounddevice numpy rumps pynput
echo -e "${GREEN}  ✅  Python packages installed${NC}"
echo ""

# ── 4. Download model ─────────────────────────────────
echo -e "${BOLD}[4/4] Downloading Whisper model…${NC}"
echo "  Downloading medium model (~1.5 GB) — this runs once only."
echo ""
"$VENV/bin/python3" "$DIR/download_model.py"

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo -e "${GREEN}${BOLD}✅  All done! VoiceTyper is ready.${NC}"
echo ""
echo -e "  Launch with: ${BOLD}./run.sh${NC}"
echo ""
echo -e "${YELLOW}${BOLD}  ⚠️  First launch — grant these permissions:${NC}"
echo "  1. Microphone (prompted automatically)"
echo "  2. Accessibility:"
echo "     System Settings → Privacy & Security → Accessibility"
echo "     Click + and add Terminal (or iTerm2)"
echo ""
