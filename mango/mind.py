"""Mango's awareness and free will, modeled on what the original Cozmo noticed.
Senses: picked up (and again), put down, tipped over, edge ahead, bumped or shaken, on the charger, low battery.
Each sense gets an instant reflex (face, move, a line from lines.json) with no waiting on the AI.
Lines rotate like a shuffled deck: none repeats until the whole list has been used.
Motion layers: his owner driving -> hands off. Listening -> attentive (capped, so room noise cannot freeze him).
Conversation -> keeps fidgeting and shuffling while he talks. Alone -> roams and thinks out loud.
Safety always wins: edge -> stop, back up only along his own track, turn away (edge.py); held or tipped -> no driving; slow speeds; stuck -> back up and turn."""

import json
import math
import random
import threading
import time

import numpy as np
import pycozmo

from .config import OWNER, ROOT

F = pycozmo.robot.RobotStatusFlag
UPRIGHT = pycozmo.robot.RobotOrientation.ON_THREADS
ROAM_SPEED = 70
CONVERSATION_WINDOW = 25  # seconds after the last exchange he stays "in conversation"
ALONE_AFTER = 8  # seconds after his owner last drove him by hand before he wanders again
THOUGHT_EVERY = (30, 60)
LISTEN_CAP = 10  # seconds of continuous "hearing" before it is treated as room noise


def load_lines():
    d = json.loads((ROOT / "lines.json").read_text(encoding="utf-8").replace("{owner}", OWNER))
    return {k: v for k, v in d.items() if not k.startswith("_")}


LINES = load_lines()
REFLEX_LINES = LINES  # kept for older callers (the "ack" list)
FACES = {
    "picked_up": "Fury",
    "picked_again": "Annoyance",
    "put_down": "Skepticism",
    "tipped": "Despair",
    "cliff": "Fear",
    "no_reverse": "Skepticism",
    "bumped": "Surprise",
    "charger": "Tiredness",
    "low_battery": "Tiredness",
}


class Deck:
    """Shuffled rotation: every item once before any repeats, and never the same one twice in a row."""

    def __init__(self, items):
        self.items, self.pile, self.last = list(items), [], None

    def draw(self):
        if not self.pile:
            self.pile = self.items[:]
            random.shuffle(self.pile)
            if len(self.pile) > 1 and self.pile[-1] == self.last:
                self.pile.insert(0, self.pile.pop())
        self.last = self.pile.pop()
        return self.last


class Mind:
    def __init__(self, cli, body, brain, tts, log=print, said=None):
        self.cli, self.body, self.brain, self.tts, self.log = cli, body, brain, tts, log
        self.said = said or (lambda who, text: None)  # feeds the line log on the control page
        self.decks = {k: Deck(v) for k, v in LINES.items()}
        self.enabled = True
        self.last_drive = self.last_talk = 0.0
        self.listening, self.listen_since = False, 0.0
        self.cliff = self.held = self.tipped = False
        self.pickups = []  # times he was picked up, for "again"
        self.notes, self.next_thought = [], time.time() + 25
        self.last_reflex, self.last_bump, self.last_batt_warn = {}, 0.0, 0.0
        self.stop_flag = False
        self.mem = None  # set by the app: his memory (location for patrol speed)
        self.frozen = False  # Stop everything: no moving on his own until Resume
        self.guard = None  # set by the app: the edge guard (edge.py)
        cli.add_handler(pycozmo.event.EvtCliffDetectedChange, self._on_cliff)
        cli.add_handler(pycozmo.event.EvtRobotPickedUpChange, self._on_pickup)
        cli.add_handler(pycozmo.event.EvtRobotOrientationChange, self._on_orientation)
        cli.add_handler(pycozmo.event.EvtRobotOnChargerChange, self._on_charger)
        threading.Thread(target=self._warm_lines, daemon=True).start()
        threading.Thread(target=self._loop, daemon=True).start()
        threading.Thread(target=self._watch_imu, daemon=True).start()

    # ---------- signals from the app ----------
    def driven(self):
        self.last_drive = time.time()

    def talked(self):
        self.last_talk = time.time()

    def in_conversation(self):
        return time.time() - self.last_talk < CONVERSATION_WINDOW

    def set_listening(self, on):
        if on and not self.listening:
            self.listen_since = time.time()
        self.listening = on

    def attentive_now(self):
        return self.listening and time.time() - self.listen_since < LISTEN_CAP

    def toggle(self):
        self.enabled = not self.enabled
        if not self.enabled:
            self.cli.stop_all_motors()
        self.log(f"[free roam {'ON' if self.enabled else 'OFF'}]")
        return self.enabled

    def note(self, s):
        self.notes = (self.notes + [s])[-5:]

    def state(self):
        return {
            "held": self.held,
            "cliff": self.cliff,
            "tipped": self.tipped,
            "roam": self.enabled,
            "frozen": self.frozen,
            "in_conversation": self.in_conversation(),
            "listening": self.listening,
            "on_charger": self._status(F.IS_ON_CHARGER),
            **(self.guard.state() if self.guard else {}),
        }

    # ---------- reflexes ----------
    def _warm_lines(self):
        for k, lines in LINES.items():  # pre-make every reflex line once, then they are instant
            if k.startswith("thought"):
                continue
            for l in lines:
                try:
                    self.tts.synth(l)
                except Exception:
                    pass

    def face(self, name, secs=2.0):
        def show():
            try:
                from PIL import Image

                expr = getattr(pycozmo.expressions, name)()
                self.cli.enable_procedural_face(False)
                # faces render at 128x64; Cozmo's screen takes 128x32 (every other row)
                img = Image.fromarray(np.array(expr.render().convert("L"))[::2]).convert("1")
                t_end = time.time() + secs
                while time.time() < t_end:
                    self.cli.display_image(img)
                    time.sleep(0.25)
            except Exception as e:
                self.log("face error:", e)
            finally:
                try:
                    self.cli.enable_procedural_face(True)
                except Exception:
                    pass

        threading.Thread(target=show, daemon=True).start()

    def reflex(self, kind, move=None, cooldown=4.0):
        now = time.time()
        if now - self.last_reflex.get(kind, 0) < cooldown:
            return
        self.last_reflex[kind] = now
        self.face(FACES.get(kind, "Surprise"), 2.5)
        line = self.decks[kind].draw()
        self.log(f"Mango: {line}   [{kind}]")
        self.said("mango", line)
        try:
            self.cli.play_audio(self.tts.synth(line))
        except Exception as e:
            self.log("voice error:", e)
        if move and not self.frozen:
            threading.Thread(target=move, daemon=True).start()

    def _flail(self):
        """Cozmo's classic protest when lifted: arms flap, treads wriggle briefly at low speed."""
        for _ in range(3):
            if not self.held:
                break
            self.cli.set_lift_height(pycozmo.MAX_LIFT_HEIGHT.mm)
            self.cli.drive_wheels(60, -60, duration=0.2)
            time.sleep(0.3)
            self.cli.set_lift_height(pycozmo.MIN_LIFT_HEIGHT.mm)
            self.cli.drive_wheels(-60, 60, duration=0.2)
            time.sleep(0.3)
        self.cli.stop_all_motors()

    def _on_pickup(self, cli, state):
        self.held = state
        if state:
            cli.stop_all_motors()
            now = time.time()
            self.pickups = [t for t in self.pickups if now - t < 300] + [now]
            again = len(self.pickups) >= 2
            self.note(
                f"{OWNER} picked you up{' AGAIN, ' + str(len(self.pickups)) + ' times in 5 minutes' if again else ''}"
            )
            self.reflex("picked_again" if again else "picked_up", self._flail, cooldown=2)
        else:
            self.note("you were put back down")
            self.reflex("put_down", cooldown=2)

    def _on_cliff(self, cli, state):
        self.cliff = state
        if state:
            cli.stop_all_motors()
            if not self.held:
                self.note("you nearly drove off an edge")
                self.reflex("cliff", cooldown=6)

    def _on_orientation(self, cli, orientation):
        # PyCozmo 0.9.0 decides "on his side" from pose_angle_rad, which is his HEADING,
        # so every turn of more than about 23 degrees looked like falling over and froze him. Its orientation
        # events are ignored; tilt is measured from the accelerometer in _watch_imu instead.
        return

    def _on_charger(self, cli, state):
        if state:
            self.note("you were put on your charger")
            self.reflex("charger", cooldown=30)

    def _watch_imu(self):
        """A sudden jolt while he is not driving himself = bumped or shaken."""
        last, tipped_since = None, None
        g0, calib = None, []  # gravity direction when he is standing on his treads, learned at start
        while not self.stop_flag:
            try:
                a = self.cli.accel
                v = np.array([a.x, a.y, a.z], dtype=float)
                if last is not None:
                    jolt = float(np.linalg.norm(v - last))
                    still = not (self.cli.robot_status & F.ARE_WHEELS_MOVING)
                    if jolt > 4000 and still and not self.held and time.time() - self.last_bump > 5:
                        self.last_bump = time.time()
                        self.note("something bumped into you")
                        self.reflex("bumped", cooldown=5)
                last = v
                # tilt: angle between gravity now and gravity when he stood normally at start
                if g0 is None:
                    if not self.held and float(np.linalg.norm(v)) > 1:
                        calib.append(v / np.linalg.norm(v))
                        if len(calib) >= 20:
                            g0 = np.mean(calib, axis=0)
                            g0 /= np.linalg.norm(g0)
                elif not self.held:
                    cosang = float(np.dot(v / (np.linalg.norm(v) + 1e-9), g0))
                    self.tipped = cosang < 0.6  # more than about 53 degrees off upright
                    if self.tipped:
                        self.cli.stop_all_motors() if tipped_since is None else None
                if self.tipped and not self.held:
                    tipped_since = tipped_since or time.time()
                    if (
                        time.time() - tipped_since > 1.2
                        and time.time() - (self.pickups[-1] if self.pickups else 0) > 2
                    ):
                        if self.last_reflex.get("tipped", 0) < tipped_since:
                            self.note("you got tipped over")
                            self.reflex("tipped", cooldown=5)
                else:
                    tipped_since = None
                if self.held:
                    self.tipped = False  # in his owner's hands is not "tipped over"
                v_batt = self.cli.battery_voltage
                if 0 < v_batt < 3.5 and time.time() - self.last_batt_warn > 600:
                    self.last_batt_warn = time.time()
                    self.reflex("low_battery", cooldown=600)
            except Exception:
                pass
            time.sleep(0.05)

    # ---------- motion layers ----------
    def _status(self, flag):
        try:
            return bool(self.cli.robot_status & flag)
        except Exception:
            return False

    def _safe(self):
        return not (self.held or self.cliff or self.tipped)

    def _hands_off(self):
        return time.time() - self.last_drive < 3

    def alone(self):
        """Free to wander: on by default, and also while talking.
        Only hand driving, Stop everything, the charger, being held, tipped or at an edge stop him."""
        return (
            self.enabled
            and not self.frozen
            and time.time() - self.last_drive > ALONE_AFTER
            and not self._status(F.IS_ON_CHARGER)
        )

    def _loop(self):
        while not self.stop_flag:
            try:
                if self.frozen:
                    time.sleep(0.2)  # Stop everything holds until Resume
                elif self.cliff and not self.held:
                    self._escape_cliff()
                elif not self._safe() or self._hands_off():
                    time.sleep(0.15)
                elif self.alone():
                    # thoughts out loud only when nobody is talking with him; wandering continues either way
                    if time.time() >= self.next_thought and not self.in_conversation() and not self.body.busy:
                        self._think_out_loud()
                    else:
                        self._roam_step()
                else:
                    self._fidget()
            except Exception as e:
                self.log("mind error:", e)
                time.sleep(1)

    def _attentive(self):
        self.cli.set_head_angle(0.45 + random.uniform(-0.05, 0.05))
        time.sleep(0.5)

    def _fidget(self):
        """Never frozen: shuffles, turns a little and glances around, also while he is talking.
        While he speaks his head belongs to his talking gestures, so he only uses his treads."""
        r = random.random()
        can_drive = self.enabled and not self._status(F.IS_ON_CHARGER)
        speaking = self.body.busy
        if r < 0.4 and not speaking:
            self.cli.set_head_angle(random.uniform(-0.1, 0.45))
        elif r < 0.55 and not speaking:
            self.cli.set_lift_height(pycozmo.MIN_LIFT_HEIGHT.mm + random.uniform(0, 15))
        elif can_drive:
            if random.random() < 0.6:
                d = random.choice((1, -1))
                self.cli.drive_wheels(-70 * d, 70 * d, duration=random.uniform(0.3, 0.8))
            else:  # a little shuffle; never backwards on the desk (he cannot see behind him)
                d = 1 if self._careful() else random.choice((1, -1))
                self.cli.drive_wheels(55 * d, 55 * d, duration=random.uniform(0.3, 0.6))
        t_end = time.time() + random.uniform(0.8, 2.5)
        while time.time() < t_end and not self.attentive_now() and not self._hands_off() and self._safe():
            time.sleep(0.1)

    def _escape_cliff(self):
        """Edge ahead: back up a little along the track he just came in on (the guard allows only that), then turn
        until his MEASURED heading has changed by 120 to 170 degrees, so he really faces away. The old fixed-time
        turn gave only about 60 degrees on the desk because his treads slip, so he often drove straight back at it."""
        self.cli.stop_all_motors()
        time.sleep(0.2)
        self.cli.drive_wheels(-60, -60, duration=0.5)
        time.sleep(0.2)
        g = self.guard
        d = -g.last_turn if g and g.last_turn and g.reverse_budget() <= 0 else random.choice((1, -1))
        if g:
            g.turn_by(
                math.radians(random.uniform(120, 170)), d, keep_going=lambda: not (self.held or self.frozen)
            )
        else:
            self.cli.drive_wheels(-120 * d, 120 * d, duration=1.6)
        time.sleep(0.2)
        self.cliff = self._status(F.CLIFF_DETECTED)

    def _pose(self):
        p = self.cli.pose
        return p.position.x, p.position.y

    def _on_fortress(self):
        return bool(self.mem) and self.mem.location() == "fortress"

    def _careful(self):
        """Edge-safe: the guard decides (desk, or any edge met this session); fortress location without it."""
        return self.guard.edge_safe() if self.guard else self._on_fortress()

    def _roam_step(self):
        """On the fortress (his owner's desk) he patrols at a crawl in short hops, with his firmware edge stop on."""
        choice = random.random()
        ROAM_SPEED = 40 if self._careful() else globals()["ROAM_SPEED"]
        ok = lambda: self.alone() and self._safe() and not self._hands_off()
        if choice < 0.6:
            x0, y0 = self._pose()
            secs = random.uniform(0.8, 1.5) if self._careful() else random.uniform(1.2, 3.0)
            # drive_wheels(duration=...) blocks in PyCozmo, so the safety checks below used to run only
            # AFTER the hop. Now the wheels start, and every 50 ms a pickup, Stop, an edge or his owner's hand stops them.
            self.cli.drive_wheels(ROAM_SPEED, ROAM_SPEED)
            t_end = time.time() + secs
            try:
                while time.time() < t_end:
                    if not ok():
                        return
                    time.sleep(0.05)
            finally:
                self.cli.stop_all_motors()
            if not self._on_fortress() and random.random() < 0.7:  # exploring: stop and take a proper look
                for a in (random.uniform(-0.1, 0.35), random.uniform(0.0, 0.5)) if not self.body.busy else ():
                    if not ok():
                        break
                    self.cli.set_head_angle(a)
                    time.sleep(random.uniform(0.9, 1.6))
            if math.hypot(self._pose()[0] - x0, self._pose()[1] - y0) < 0.25 * ROAM_SPEED * secs:
                self.note("you bumped into something and got stuck")
                self.cli.drive_wheels(-70, -70, duration=0.7)
                time.sleep(0.2)  # the guard allows only his own track
                d = random.choice((1, -1))
                if self.guard:
                    self.guard.turn_by(math.radians(random.uniform(70, 140)), d, keep_going=ok)
                else:
                    self.cli.drive_wheels(-110 * d, 110 * d, duration=1.4)
                time.sleep(0.2)
        elif choice < 0.85:
            d = random.choice((1, -1))
            secs = random.uniform(0.6, 2.0)
            self.cli.drive_wheels(-110 * d, 110 * d, duration=secs)
            time.sleep(secs + 0.2)
        else:
            if self.body.busy:
                time.sleep(0.8)
                return  # talking: his head belongs to his talking gestures
            for a in (random.uniform(-0.2, 0.5), random.uniform(-0.3, 0.6), 0.1):
                if not ok():
                    return
                self.cli.set_head_angle(a)
                time.sleep(random.uniform(0.6, 1.4))

    def _think_out_loud(self):
        self.next_thought = time.time() + random.uniform(*THOUGHT_EVERY)
        alone = int(time.time() - max(self.last_talk, self.last_drive))
        hour = time.strftime("%I %p").lstrip("0")
        recent = "; ".join(self.notes) if self.notes else "nothing much"
        self.notes = []
        topic, style = self.decks["thought_topics"].draw(), self.decks["thought_styles"].draw()
        event = (
            f"(Nobody is talking to you. You have been on your own for about {max(1, alone // 60)} minutes, "
            f"roaming the floor of {OWNER}'s room. It is about {hour}. Recently: {recent}. "
            f"Say {style} out loud, about {topic}. One short sentence, something you have not said before.)"
        )
        self.body.busy = True
        try:
            self.body.respond(event)
        finally:
            self.body.busy = False
