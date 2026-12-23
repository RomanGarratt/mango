"""Mango knows his owner's voice: a voice print (256 numbers per sample, never a recording) from WeSpeaker's English
ResNet34 model, run offline with sherpa-onnx (Apache 2.0). Stored in Mango's memory next to his owner's face."""

import numpy as np
import sherpa_onnx

from .config import MODELS, OWNER

MODEL = str(MODELS / "wespeaker_en_voxceleb_resnet34.onnx")
THRESHOLD = (
    0.68  # average similarity to his owner's voice samples to say "that is my owner". In testing the same
)
# voice scored 0.89 to 0.93; a different but similar British male voice 0.72 to 0.78 (too close
# for comfort, so the console prints every score and you should tune this on your own)
MAX_SAMPLES = 8


class VoiceID:
    def __init__(self, memory):
        self.mem = memory
        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=MODEL, num_threads=2)
        self.ex = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
        self.training = 0  # utterances still to collect while learning his owner's voice

    def embed(self, audio16k):
        if audio16k is None or len(audio16k) < 16000 * 0.8:
            return None  # under 0.8 s is too short to judge
        s = self.ex.create_stream()
        s.accept_waveform(16000, np.asarray(audio16k, dtype=np.float32))
        s.input_finished()
        if not self.ex.is_ready(s):
            return None
        v = np.asarray(self.ex.compute(s), dtype=np.float32)
        return v / (np.linalg.norm(v) + 1e-9)

    def owner(self):
        return self.mem.find_name(OWNER)

    def enrolled(self):
        p = self.owner()
        return bool(p and p.get("voice"))

    def start_training(self, n=4):
        p = self.owner()
        if p:
            p["voice"] = []
            self.mem.save()
        self.training = n

    def learn(self, vec):
        p = self.owner()
        if p is None or vec is None:
            return False
        p["voice"] = (p.get("voice", []) + [vec.tolist()])[-MAX_SAMPLES:]
        self.mem.save()
        self.training = max(0, self.training - 1)
        return True

    def forget(self):
        p = self.owner()
        if p:
            p["voice"] = []
            self.mem.save()

    def score(self, vec):
        p = self.owner()
        if vec is None or not p or not p.get("voice"):
            return None
        sims = sorted(
            (float(np.dot(vec, np.asarray(s, dtype=np.float32))) for s in p["voice"]), reverse=True
        )[:3]
        return sum(sims) / len(sims)

    def is_owner(self, audio16k):
        """(decision, score): True / False when his voice is learned, None when it is not or the clip is too short."""
        vec = self.embed(audio16k)
        if vec is None:
            return None, None, None
        sc = self.score(vec)
        if sc is None:
            return None, None, vec
        return sc >= THRESHOLD, sc, vec
