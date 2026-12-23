"""Mango's control API, for a phone or tablet page you put in front of it.
Binds to 127.0.0.1 only: nothing outside this PC can reach it. Whatever page you build must sign people in, check
the origin and forward to this. Driving is a short lease: the page must keep sending while a finger is down,
so a dropped connection or a closed tab stops him within half a second."""

import base64
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pycozmo

PORT = 8791
VMAX = 150
LEASE = 0.5
ACTIONS = ("nod", "shake", "look_up", "look_down", "puff_up", "square_up", "victory_spin", "sulk", "back_off")


class Control:
    def __init__(self, m, cli, mind, listener, answer, log, lines, memory=None, eyes=None, name_face=None):
        self.m, self.cli, self.mind, self.listener, self.answer, self.log, self.lines = (
            m,
            cli,
            mind,
            listener,
            answer,
            log,
            lines,
        )
        self.memory, self.eyes, self.name_face = memory, eyes, name_face
        self.volume = 85  # percent; his speaker
        self.drive = (0, 0, 0.0)  # left, right, lease expiry
        self.jpeg, self.cam_on, self.cam_last_ask = None, False, 0.0
        cli.add_handler(pycozmo.event.EvtNewRawCameraImage, self._on_image)
        threading.Thread(target=self._camera_watch, daemon=True).start()

    # ---------- camera: on only while a page is looking ----------
    def _on_image(self, cli, image):
        try:
            buf = io.BytesIO()
            image.convert("L").save(buf, "JPEG", quality=70)
            self.jpeg = buf.getvalue()
        except Exception:
            pass

    def _camera_watch(self):
        while True:
            want = time.time() - self.cam_last_ask < 8 or bool(
                self.eyes and self.eyes.enabled
            )  # his eyes need it too
            if want != self.cam_on:
                try:
                    self.cli.enable_camera(enable=want, color=False)
                    self.cam_on = want
                except Exception:
                    pass
            time.sleep(0.5)

    def drive_now(self):
        l, r, until = self.drive
        return (l, r) if time.time() < until else None

    def state(self):
        s = self.mind.state()
        try:
            batt = round(float(self.cli.battery_voltage), 2)
        except Exception:
            batt = None
        s.update(
            {
                "ok": True,
                "battery_v": batt,
                "busy": self.m.busy,
                "hands_free": self.listener.enabled,
                "hearing": self.listener.hearing,
                "camera": self.cam_on,
                "lines": self.lines,
                "volume": self.volume,
                "face": self.eyes.face_now() if self.eyes else None,
                "location": self.memory.location() if self.memory else None,
                "log": list(self.log)[-30:],
            }
        )
        return s

    def handle(self, method, path, body):
        if method == "GET" and path == "/state":
            return 200, self.state()
        if method == "GET" and path == "/memory":
            return 200, (self.memory.public() if self.memory else {"people": [], "moments": []})
        if method == "GET" and path == "/camera":
            self.cam_last_ask = time.time()
            if not self.jpeg:
                return 200, {"jpeg": None}
            return 200, {"jpeg": base64.b64encode(self.jpeg).decode()}
        if method != "POST":
            return 404, {"error": "not found"}
        if path == "/drive":
            l = max(-VMAX, min(VMAX, int(body.get("l", 0))))
            r = max(-VMAX, min(VMAX, int(body.get("r", 0))))
            if l == 0 and r == 0:
                self.drive = (0, 0, 0.0)
                self.cli.stop_all_motors()
            else:
                self.drive = (l, r, time.time() + LEASE)
            self.mind.driven()
            return 200, {"ok": True}
        if path == "/head":
            a = float(body.get("angle", 0.1))
            a = max(pycozmo.MIN_HEAD_ANGLE.radians, min(pycozmo.MAX_HEAD_ANGLE.radians, a))
            self.m.head = a
            self.cli.set_head_angle(a)
            self.mind.driven()
            return 200, {"ok": True}
        if path == "/lift":
            h = float(body.get("height", pycozmo.MIN_LIFT_HEIGHT.mm))
            h = max(pycozmo.MIN_LIFT_HEIGHT.mm, min(pycozmo.MAX_LIFT_HEIGHT.mm, h))
            self.m.lift = h
            self.cli.set_lift_height(h)
            self.mind.driven()
            return 200, {"ok": True}
        if path == "/action":
            name = str(body.get("name", ""))
            if name not in ACTIONS:
                return 400, {"error": "unknown action"}
            self.mind.driven()
            threading.Thread(target=self.m.act, args=(name,), daemon=True).start()
            return 200, {"ok": True}
        if path == "/say":
            text = str(body.get("text", "")).strip()[:300]
            if not text:
                return 400, {"error": "empty"}
            self.answer(text)
            return 200, {"ok": True}
        if path == "/line":
            n = int(body.get("n", 0))
            if not 0 <= n < len(self.lines):
                return 400, {"error": "no such line"}
            self.m.line(n)
            return 200, {"ok": True}
        if path == "/toggle":
            what = body.get("what")
            if what == "roam":
                return 200, {"roam": self.mind.toggle()}
            if what == "hands_free":
                self.listener.enabled = not self.listener.enabled
                return 200, {"hands_free": self.listener.enabled}
            return 400, {"error": "unknown toggle"}
        if path == "/volume":
            v = max(0, min(100, int(body.get("level", 85))))
            self.volume = v
            self.cli.set_volume(int(65535 * v / 100))
            return 200, {"ok": True, "volume": v}
        if path == "/location" and self.memory:
            where = body.get("where")
            if not self.memory.set_location(where):
                return 400, {"error": "unknown place"}
            self.memory.moment("Moved to the fortress" if where == "fortress" else "Moved down to the floor")
            return 200, {"ok": True, "location": where}
        if path == "/name" and self.name_face:
            name = " ".join(str(body.get("name", "")).split())[:40]
            if not name:
                return 400, {"error": "empty name"}
            return 200, self.name_face(name, str(body.get("relation", ""))[:40])
        if path == "/forget" and self.memory:
            return (
                (200, {"ok": True})
                if self.memory.forget(str(body.get("id", "")))
                else (404, {"error": "no such person"})
            )
        if path == "/stop":
            # Stop everything: motors off now, and he stays still (no roaming, fidgeting or reflex moves) until Resume.
            # The page can still drive him by hand; reflex lines can still be spoken.
            self.drive = (0, 0, 0.0)
            self.mind.frozen = True
            self.cli.stop_all_motors()
            self.mind.log("[stopped: holding still until Resume]")
            return 200, {"ok": True, "frozen": True}
        if path == "/resume":
            self.mind.frozen = False
            self.mind.log("[resumed]")
            return 200, {"ok": True, "frozen": False}
        return 404, {"error": "not found"}


def start(ctl):
    class H(BaseHTTPRequestHandler):
        def _go(self, method):
            n = min(int(self.headers.get("Content-Length", 0) or 0), 4096)
            try:
                body = json.loads(self.rfile.read(n) or b"{}") if method == "POST" else {}
            except ValueError:
                body = {}
            try:
                code, out = ctl.handle(
                    method, self.path.split("?")[0], body if isinstance(body, dict) else {}
                )
            except Exception as e:
                code, out = 500, {"error": str(e)[:200]}
            data = json.dumps(out).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._go("GET")

        def do_POST(self):
            self._go("POST")

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
