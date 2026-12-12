"""Where is the app running? Server mode (public website) and Hugging Face ZeroGPU support.

Import this module BEFORE anything that imports torch: ZeroGPU requires `spaces` to be imported first.

Server mode is on when the app runs inside a Hugging Face Space (SPACE_ID is set), or when started with
`--server` / HV_SERVER=1 (to test the server behaviour on your own computer).
"""
from __future__ import annotations

import os
import sys

SERVER = bool(os.getenv("SPACE_ID")) or os.getenv("HV_SERVER") == "1" or "--server" in sys.argv
ZERO_GPU = bool(os.getenv("SPACES_ZERO_GPU"))

if ZERO_GPU:
    import spaces  # provided by the ZeroGPU runtime


def gpu(duration: int):
    """On ZeroGPU: borrow a GPU for at most `duration` seconds while the function runs. Elsewhere: do nothing."""
    if ZERO_GPU:
        return spaces.GPU(duration=duration)
    return lambda fn: fn
