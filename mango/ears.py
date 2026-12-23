"""Hands-free hearing for Mango: always listening on the headset mic, no button needed.
Finds where speech starts and stops by loudness, then transcribes locally with faster-whisper.
Paused while Mango himself is speaking."""

import collections
import threading
import time

import numpy as np
import sounddevice as sd

SR, FRAME = 16000, 480  # 30 ms frames
END_SILENCE, MAX_SPEECH = 0.7, 15.0  # seconds
JUNK = {"", "you", "thank you.", "thanks for watching.", "bye.", "thank you", ".", "uh", "um"}


class Listener:
    def __init__(self, model_fn, device, on_text, is_paused, log=print):
        self.model_fn, self.device, self.on_text, self.is_paused, self.log = (
            model_fn,
            device,
            on_text,
            is_paused,
            log,
        )
        self.enabled, self.hearing = True, False
        self.q = collections.deque(maxlen=2000)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        noise = []
        buf, speaking, silent_for, loud_run = [], False, 0.0, 0
        pre = collections.deque(maxlen=10)  # keep 300 ms before speech starts
        thr = 0.02
        with sd.InputStream(
            samplerate=SR, channels=1, dtype="float32", blocksize=FRAME, device=self.device
        ) as s:
            t0 = time.time()
            while True:
                frame, _ = s.read(FRAME)
                frame = frame[:, 0]
                rms = float(np.sqrt(np.mean(frame**2)) + 1e-9)
                if time.time() - t0 < 1.5:  # learn the room's noise level first
                    noise.append(rms)
                    thr = max(0.012, 3.5 * float(np.median(noise)))
                    continue
                if not self.enabled or self.is_paused():
                    buf, speaking, loud_run = [], False, 0
                    self.hearing = False
                    pre.clear()
                    continue
                if not speaking:
                    pre.append(frame)
                    loud_run = loud_run + 1 if rms > thr else 0
                    if loud_run >= 4:  # 120 ms of voice: speech started
                        speaking, buf, silent_for = True, list(pre), 0.0
                        self.hearing = True
                else:
                    buf.append(frame)
                    silent_for = silent_for + FRAME / SR if rms < thr * 0.8 else 0.0
                    if silent_for >= END_SILENCE or len(buf) * FRAME / SR > MAX_SPEECH:
                        audio = np.concatenate(buf)
                        speaking, loud_run = False, 0
                        self.hearing = False
                        pre.clear()
                        if len(audio) / SR > 0.5:
                            threading.Thread(target=self._transcribe, args=(audio,), daemon=True).start()

    def _transcribe(self, audio):
        segs, _ = self.model_fn().transcribe(audio, language="en", beam_size=1, vad_filter=True)
        segs = [x for x in segs if x.no_speech_prob < 0.6]
        text = " ".join(x.text for x in segs).strip()
        if text.lower().strip() in JUNK:
            return
        self.on_text(text, audio)  # the audio too, so his voice print can tell who spoke
