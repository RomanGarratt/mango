"""Mango's offline voice: Kokoro (local, Apache 2.0) plus a pitch drop for an older, deeper gentleman.
synth(text) -> path of a 22050 Hz mono 16-bit wav that Cozmo's speaker can play."""

import hashlib
import os
import wave

import numpy as np
from kokoro_onnx import Kokoro

from .config import DATA, MODELS

OUT = DATA / "voice"
os.makedirs(OUT, exist_ok=True)
VOICE, SPEED, PITCH = "bm_george", 1.0, 0.88  # PITCH < 1 lowers the voice
_k = None


def _model():
    global _k
    if _k is None:
        _k = Kokoro(str(MODELS / "kokoro-v1.0.int8.onnx"), str(MODELS / "voices-v1.0.bin"))
    return _k


def synth(text, voice=None, speed=None, pitch=None, name=None):
    """Your own voice server on port 8790 if one is running (text in, path of a wav out); otherwise Kokoro."""
    if voice is None:
        try:
            import urllib.request

            with urllib.request.urlopen(
                urllib.request.Request("http://127.0.0.1:8790/say", text.encode()), timeout=20
            ) as r:
                p = r.read().decode()
                if os.path.exists(p):
                    return p
        except Exception:
            pass
    return kokoro(text, voice, speed, pitch, name)


def kokoro(text, voice=None, speed=None, pitch=None, name=None):
    voice, speed, pitch = voice or VOICE, speed or SPEED, pitch or PITCH
    samples, sr = _model().create(text, voice=voice, speed=speed / pitch, lang="en-gb")
    # lower pitch by stretching: playing more samples at the same rate lowers pitch and slows;
    # speed was raised above by 1/pitch so the pace stays the same
    n = int(len(samples) / pitch)
    x = np.interp(np.linspace(0, len(samples) - 1, n), np.arange(len(samples)), samples)
    # resample to 22050 Hz for Cozmo
    m = int(len(x) * 22050 / sr)
    y = np.interp(np.linspace(0, len(x) - 1, m), np.arange(len(x)), x)
    y = y / (np.max(np.abs(y)) + 1e-9) * 0.85  # stays below pycozmo's u-law overflow
    pcm = (y * 32767).astype(np.int16)
    name = name or hashlib.md5(f"{voice}{speed}{pitch}{text}".encode()).hexdigest()[:12]
    path = str(OUT / (name + ".wav"))
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(22050)
        w.writeframes(pcm.tobytes())
    return path
