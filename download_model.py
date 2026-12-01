#!/usr/bin/env python3
"""
Pre-downloads and warms up the Whisper medium model.
Run this ONCE after setup.sh
"""
import os
import sys
import numpy as np

MODEL_REPO = "mlx-community/whisper-medium-mlx"
CACHE_DIR  = os.path.expanduser("~/.cache/voicetyper/models")

print(f"\n🤖  Downloading Whisper model: {MODEL_REPO}")
print("    (~1.5 GB download — cached forever after this)\n")

try:
    import mlx_whisper

    print("  Warming up Metal GPU…")
    dummy = np.zeros(16000, dtype=np.float32)
    mlx_whisper.transcribe(
        dummy,
        path_or_hf_repo=MODEL_REPO,
        language="en",
        verbose=False,
    )
    print(f"\n  ✅  Model ready!")
    print(f"  ✅  Metal GPU warmed up — first transcription will be instant.\n")

except Exception as e:
    print(f"\n❌  Error: {e}")
    print("    Make sure you ran ./setup.sh first.")
    sys.exit(1)
