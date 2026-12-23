"""Mango's eyes: faces (OpenCV YuNet finds them, SFace turns each into a signature) and drinks on his fortress
(NanoDet, COCO classes bottle, wine glass and cup). Everything runs on the PC; frames are never saved.
Models are from OpenCV's official model zoo, fetched by get_models.py (YuNet and SFace MIT/Apache, NanoDet Apache 2.0)."""

import collections
import importlib.util
import threading
import time

import cv2
import numpy as np

from .config import MODELS, OWNER

YUNET = str(MODELS / "face_detection_yunet_2023mar.onnx")
SFACE = str(MODELS / "face_recognition_sface_2021dec.onnx")
NANODET = str(MODELS / "object_detection_nanodet_2022nov.onnx")
MATCH = 0.48  # average similarity to call it a known person (OpenCV's guide is 0.363; stricter for his grey camera)
OWNER_MATCH = 0.56  # his owner needs a clearly stronger match than anyone else
MARGIN = 0.06  # and the best person must beat the second best by this much, or it counts as a stranger
MIN_FACE = 34  # pixels wide; smaller faces in his 320x240 view are too blurry to recognise reliably
DRINKS = {39: "bottle", 40: "glass", 41: "cup"}
COCO = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
]
# things that a tiny grey camera at floor level gets wrong too often to announce (still counted if very sure)
DOUBTFUL = {
    "airplane",
    "train",
    "boat",
    "bus",
    "truck",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "horse",
    "sheep",
    "cow",
    "skis",
    "snowboard",
    "surfboard",
    "kite",
    "fire hydrant",
    "parking meter",
    "stop sign",
    "traffic light",
    "hot dog",
    "broccoli",
    "carrot",
    "baseball bat",
    "baseball glove",
    "tennis racket",
    "frisbee",
    "tie",
    "hair drier",
    "toothbrush",
}


def _nanodet():
    """The zoo's NanoDet helper, adapted for OpenCV 5: its graph engine returns the outputs grouped (all class maps,
    then all box maps) instead of interleaved, and this model has three levels (strides 8, 16, 32). The outputs are
    paired back up by size and the anchors rebuilt for the levels that exist. The downloaded file is not modified."""
    s = importlib.util.spec_from_file_location("nanodet_zoo", MODELS / "nanodet.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    n = m.NanoDet(NANODET, prob_threshold=0.4, iou_threshold=0.6)
    names = n.net.getUnconnectedOutLayersNames()
    n.net.setInput(cv2.dnn.blobFromImage(np.zeros((416, 416, 3), np.float32)))
    shapes = [o.shape for o in n.net.forward(names)]
    cls_i = sorted([i for i, sh in enumerate(shapes) if sh[-1] == 80], key=lambda i: -shapes[i][-2])
    box_i = sorted([i for i, sh in enumerate(shapes) if sh[-1] != 80], key=lambda i: -shapes[i][-2])
    order = [k for pair in zip(cls_i, box_i) for k in pair]
    n.strides = tuple(int(round(416 / np.sqrt(shapes[i][-2]))) for i in cls_i)
    n.anchors_mlvl = []
    for st in n.strides:
        fh = fw = 416 // st
        xv, yv = np.meshgrid(np.arange(fw) * st, np.arange(fh) * st)
        n.anchors_mlvl.append(np.column_stack((xv.flatten() + 0.5 * (st - 1), yv.flatten() + 0.5 * (st - 1))))

    def infer(img):
        n.net.setInput(n.pre_process(img))
        outs = n.net.forward(names)
        return n.post_process([outs[k] for k in order])

    n.infer = infer
    return n


def _cos(a, b):
    a, b = np.asarray(a, dtype=np.float32).ravel(), np.asarray(b, dtype=np.float32).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


class Eyes:
    def __init__(self, cli, memory, on_face, on_drink, moving, log=print, on_object=None):
        self.cli, self.mem, self.on_face, self.on_drink, self.moving, self.log = (
            cli,
            memory,
            on_face,
            on_drink,
            moving,
            log,
        )
        self.on_object = on_object
        self.seen_streak = {}  # object name -> consecutive checks it was seen
        self.learning, self.learn_until, self.learned = (
            None,
            0.0,
            0,
        )  # person being taught after an introduction
        self.frame, self.frame_t = None, 0.0
        self.enabled = True
        self.det = cv2.FaceDetectorYN.create(YUNET, "", (320, 240), 0.7, 0.3, 20)
        self.rec = cv2.FaceRecognizerSF.create(SFACE, "")
        try:
            self.nano = _nanodet()
        except Exception as e:
            self.nano = None
            self.log("cup finder off:", e)
        self.recent = collections.deque(
            maxlen=4
        )  # who was seen in the last few frames ("?" = stranger); 3 of 4 to count
        self.present, self.present_since = None, 0.0  # person id, or "?" for a stranger, or None
        self.last_sig, self.last_sig_t = None, 0.0  # the latest face signature, for naming
        self.last_greet = {}
        self.drink_streak, self.drink_out, self.last_drink_alert = 0, True, 0.0
        import pycozmo

        cli.add_handler(pycozmo.event.EvtNewRawCameraImage, self._on_image)
        threading.Thread(target=self._loop, daemon=True).start()

    def _on_image(self, cli, image):
        self.frame, self.frame_t = image, time.time()

    def face_now(self):
        """Who he is looking at, for the page and the brain."""
        if self.present is None:
            return None
        if self.present == "?":
            return {"name": None, "stranger": True}
        p = self.mem.get(self.present)
        return {"name": p["name"] if p else None, "stranger": False}

    def learn(self, pid, secs=8, samples=6):
        """After his owner introduces someone: collect several clear views of their face over a few seconds."""
        self.learning, self.learn_until, self.learned, self.learn_target = pid, time.time() + secs, 0, samples

    def fresh_sig(self, within=12):
        return self.last_sig if time.time() - self.last_sig_t < within else None

    def _loop(self):
        last_drink_check = 0.0
        while True:
            try:
                if not self.enabled or self.frame is None or time.time() - self.frame_t > 2:
                    time.sleep(0.3)
                    continue
                img = cv2.cvtColor(np.array(self.frame.convert("L")), cv2.COLOR_GRAY2BGR)
                self._faces(img)
                if self.nano and time.time() - last_drink_check > 1.5 and not self.moving():
                    last_drink_check = time.time()
                    self._look(img)
            except Exception as e:
                self.log("eyes error:", e)
                time.sleep(1)
            time.sleep(0.25)

    def _faces(self, img):
        h, w = img.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(img)
        if faces is None or len(faces) == 0:
            self.recent.append(None)
        else:
            f = max(faces, key=lambda r: r[2] * r[3])  # the biggest, nearest face
            if f[2] < MIN_FACE:  # too small to tell who it is: wait until closer
                self.recent.append(None)
                return self._settle()
            sig = self.rec.feature(self.rec.alignCrop(img, f)).ravel()
            self.last_sig, self.last_sig_t = sig, time.time()
            if self.learning and time.time() < self.learn_until and self.learned < self.learn_target:
                self.mem.push_sig(self.learning, sig)
                self.learned += 1
                self.recent.append(self.learning)
                return self._settle()
            self.learning = None
            # Per person: the average of their 3 closest views (one lucky view no longer decides), then the best
            # person must clearly beat the runner up. His owner needs a higher score than anyone else, because
            # calling a guest his owner is the worst mistake he can make.
            scored = []
            for p in self.mem.people():
                if not p["sigs"]:
                    continue
                sims = sorted((_cos(sig, s) for s in p["sigs"]), reverse=True)[:3]
                scored.append((sum(sims) / len(sims), p))
            scored.sort(key=lambda t: -t[0])
            best, score = (scored[0][1], scored[0][0]) if scored else (None, 0.0)
            runner = scored[1][0] if len(scored) > 1 else 0.0
            need = OWNER_MATCH if best and best["name"] == OWNER else MATCH
            if best and (score < need or score - runner < MARGIN):
                best = None
            if best:
                self.recent.append(best["id"])
                if 0.62 <= score < 0.75:
                    self.mem.add_sig(best["id"], sig)  # only very clear matches teach him new angles
            else:
                self.recent.append("?")
        self._settle()

    def _settle(self):
        # someone counts as present once seen in 2 of the last 4 frames; gone after 4 empty frames
        counts = collections.Counter(x for x in self.recent if x)
        top = counts.most_common(1)[0] if counts else None
        now = (
            top[0] if top and top[1] >= 3 else (None if all(x is None for x in self.recent) else self.present)
        )
        if now != self.present:
            self.present, self.present_since = now, time.time()
            if now is not None:
                pid = None if now == "?" else now
                key = pid or "?"
                if time.time() - self.last_greet.get(key, 0) > (300 if key == "?" else 600):
                    self.last_greet[key] = time.time()
                    self.on_face(self.mem.get(pid) if pid else None)

    def _look(self, img):
        """One look around: name the objects in view (exploring), and on the fortress watch for drinks."""
        sq = cv2.resize(img, (416, 312))
        pad = np.zeros((416, 416, 3), np.uint8)
        pad[52:364] = sq
        preds = self.nano.infer(pad)
        rows = [(int(r[-1]), float(r[-2])) for r in (preds if len(preds) else [])]
        now_seen = set()
        for cls, conf in rows:
            if cls >= len(COCO) or COCO[cls] == "person":
                continue  # people are the face finder's job
            name = COCO[cls]
            if conf >= (0.75 if name in DOUBTFUL else 0.5):
                now_seen.add(name)
        for name in list(self.seen_streak):
            if name not in now_seen:
                del self.seen_streak[name]
        for name in now_seen:
            self.seen_streak[name] = self.seen_streak.get(name, 0) + 1
            if self.seen_streak[name] == 2 and self.on_object:  # seen in two looks in a row: real
                self.on_object(name)
        if self.mem.location() == "fortress":
            self._drinks(rows)

    def _drinks(self, rows):
        seen = None
        for cls, conf in rows:
            if cls in DRINKS and conf >= 0.45:
                seen = DRINKS[cls]
                break
        if seen:
            self.drink_streak += 1
            if self.drink_streak >= 2 and self.drink_out and time.time() - self.last_drink_alert > 120:
                self.drink_out, self.last_drink_alert = False, time.time()
                self.on_drink(seen)
        else:
            self.drink_streak = 0
            if time.time() - self.last_drink_alert > 60:
                self.drink_out = True  # it was removed: re-arm
