"""Mango's edge guard (written after three near falls off the desk).

Cozmo has ONE cliff sensor, under his front. He cannot see an edge behind him, and every reverse in the old code
(backing away from an edge, getting unstuck, fidgeting, the back_off move, his owner driving backwards) was blind.

Every wheel command now goes through this guard, whoever sends it (free roam, fidgets, his moves, the controller,
the control page):
- Edge-safe mode is on unless he was told he is on the floor, and stays on for the session once he meets an edge.
- In edge-safe mode he only reverses over ground he just drove forward across in a straight line (his own track),
  minus a margin. After a turn, being picked up or a fresh start that track is zero, so he cannot reverse at all.
  A blocked reverse keeps any turning part of the command, so he can still turn around and face the way he goes.
- A live check stops the wheels if he is still rolling backwards once the track runs out.
- Wheel speed is capped in edge-safe mode, spins included.
- His firmware's own stop-at-edge is re-sent every few seconds so it cannot quietly lapse.
"""

import math
import threading
import time

import pycozmo

F = pycozmo.robot.RobotStatusFlag
MARGIN_MM = 20  # never use the last 20 mm of known track
TRACK_CAP_MM = 150  # the most track he remembers
TURN_RESET_RAD = 0.26  # about 15 degrees off the track's heading and the track no longer counts
JUMP_MM = 120  # a pose jump this big in one update (new origin after a put down) resets the track
EDGE_SPEED_CAP = 100  # mm/s per wheel in edge-safe mode
REARM_EVERY = 3.0


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class EdgeGuard:
    def __init__(self, cli, location=lambda: None, log=print, on_block=None):
        self.cli, self.location, self.log = cli, location, log
        self.on_block = on_block or (lambda: None)
        self._raw = cli.drive_wheels  # the real command, bound before we replace it
        self.ref = None  # (x, y, heading) where the current straight track began
        self.track = 0.0  # how far forward along it he has come
        self.last_xy = None
        self.edge_seen = False
        self.last_turn = 0  # +1 left, -1 right: the way he last turned
        self.last_block_log = 0.0
        self.lock = threading.RLock()
        self.stop_flag = False
        cli.add_handler(pycozmo.event.EvtRobotStateUpdated, self._on_state)
        cli.add_handler(pycozmo.event.EvtCliffDetectedChange, self._on_cliff)
        cli.add_handler(pycozmo.event.EvtRobotPickedUpChange, self._on_pickup)
        cli.drive_wheels = self.drive_wheels
        self.arm()
        threading.Thread(target=self._rearm, daemon=True).start()

    # ---------- state ----------
    def edge_safe(self):
        try:
            loc = self.location()
        except Exception:
            loc = None
        return self.edge_seen or loc != "floor"

    def reverse_budget(self):
        with self.lock:
            return max(0.0, self.track - MARGIN_MM)

    def reset_track(self, why=""):
        with self.lock:
            self.ref, self.track = None, 0.0

    def state(self):
        return {
            "edge_safe": self.edge_safe(),
            "reverse_mm": round(self.reverse_budget()),
            "edge_seen": self.edge_seen,
        }

    def _pose(self):
        p = self.cli.pose
        return p.position.x, p.position.y, p.rotation.angle_z.radians

    def _on_state(self, cli, *a):
        try:
            x, y, h = self._pose()
        except Exception:
            return
        with self.lock:
            if self.last_xy and math.hypot(x - self.last_xy[0], y - self.last_xy[1]) > JUMP_MM:
                self.ref = None
            self.last_xy = (x, y)
            if self.ref is None:
                self.ref, self.track = (x, y, h), 0.0
            else:
                rx, ry, rh = self.ref
                dh = _wrap(h - rh)
                if abs(dh) > TURN_RESET_RAD:
                    self.last_turn = 1 if dh > 0 else -1
                    self.ref, self.track = (x, y, h), 0.0
                else:
                    along = (x - rx) * math.cos(rh) + (y - ry) * math.sin(rh)
                    if along > TRACK_CAP_MM:  # slide the start forward so only the last stretch counts
                        shift = along - TRACK_CAP_MM
                        self.ref = (rx + shift * math.cos(rh), ry + shift * math.sin(rh), rh)
                        along = TRACK_CAP_MM
                    self.track = max(0.0, along)
            budget = self.track - MARGIN_MM
        # live check: rolling backwards with no known ground behind him
        if self.edge_safe() and budget <= 0:
            try:
                back = (cli.left_wheel_speed.mmps + cli.right_wheel_speed.mmps) / 2
            except Exception:
                back = 0
            if back < -8:
                self._raw(0, 0)
                cli.stop_all_motors()
                self._blocked("rolling backwards past his track")

    def _on_cliff(self, cli, state):
        if state:
            if not self.edge_seen:
                self.log("[edge guard] edge seen: edge-safe mode on for this session")
            self.edge_seen = True
            try:
                cli.stop_all_motors()  # software backup to the firmware stop
            except Exception:
                pass

    def _on_pickup(self, cli, state):
        self.reset_track("picked up" if state else "put down")
        self.last_xy = None

    def arm(self):
        try:
            self.cli.conn.send(pycozmo.protocol_encoder.EnableStopOnCliff(enable=True))
            return True
        except Exception as e:
            self.log("[edge guard] firmware edge stop not set:", e)
            return False

    def _rearm(self):
        while not self.stop_flag:
            time.sleep(REARM_EVERY)
            self.arm()

    def _blocked(self, why):
        now = time.time()
        if now - self.last_block_log > 4:
            self.last_block_log = now
            self.log(f"[edge guard] no blind reversing ({why})")
            try:
                self.on_block()
            except Exception:
                pass

    # ---------- the one door to the wheels ----------
    def drive_wheels(self, lwheel_speed, rwheel_speed, lwheel_acc=0.0, rwheel_acc=0.0, duration=None):
        l, r = float(lwheel_speed), float(rwheel_speed)
        if not self.edge_safe():
            return self._raw(l, r, lwheel_acc, rwheel_acc, duration=duration)
        cap = EDGE_SPEED_CAP
        l, r = max(-cap, min(cap, l)), max(-cap, min(cap, r))
        fwd, turn = (l + r) / 2, (l - r) / 2
        if fwd < -1:
            budget = self.reverse_budget()
            if budget <= 0:
                l, r = turn, -turn  # keep the turn, drop the reverse
                self._blocked("nothing known behind him")
            elif duration is not None and -fwd * duration > budget:
                ok_secs = budget / -fwd
                self._raw(l, r, lwheel_acc, rwheel_acc, duration=ok_secs)
                self._blocked("reverse cut short at the end of his track")
                rest = duration - ok_secs
                if abs(turn) > 1:
                    return self._raw(turn, -turn, duration=rest)
                time.sleep(rest)
                return None
        return self._raw(l, r, lwheel_acc, rwheel_acc, duration=duration)

    def heading(self):
        try:
            return self._pose()[2]
        except Exception:
            return None

    def turn_by(self, rad, direction, speed=90, timeout=5.0, keep_going=lambda: True):
        """Turn in place until his heading has changed by rad (measured, because his treads slip on the desk)."""
        h0 = self.heading()
        self.drive_wheels(-speed * direction, speed * direction)
        t_end = time.time() + timeout
        try:
            while time.time() < t_end and keep_going():
                h = self.heading()
                if h0 is not None and h is not None and abs(_wrap(h - h0)) >= rad:
                    break
                time.sleep(0.03)
        finally:
            self.cli.stop_all_motors()
