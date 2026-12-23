"""Mango live: PlayStation controller + hold-to-talk + his local brain and offline voice.
Controller: left stick drive, right stick head, R2 lift up, L2 lift down,
  hold L1 to talk, Cross nod, Square square up, Triangle victory spin, Circle back off,
  D-pad his recorded lines, R1 a random line, Options stop everything.
Keyboard (click this window first): WASD drive, I/K head, U/J lift, hold T to talk,
  1-5 lines, F square up, V spin, N nod, Space stop, Esc quit."""

import collections
import os
import random
import threading
import time

os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1"
import numpy as np
import pycozmo
import pygame
import sounddevice as sd
from pygame._sdl2 import controller as gc

from . import brain, tts
from . import control as control_mod
from . import ears as ears_mod
from . import edge as edge_mod
from . import eyes as eyes_mod
from . import memory as memory_mod
from . import mind as mind_mod
from . import voiceid as voiceid_mod
from .config import MIC, OWNER

VOICE = None
MEM, EYES = None, None
SELF_FACT = (
    "i like",
    "i love",
    "i hate",
    "my favorite",
    "my favourite",
    "i always",
    "i usually",
    "i never",
    "i work",
    "i study",
    "i play",
    "i'm into",
    "i am into",
)
HABIT = (
    "always",
    "usually",
    "never",
    "every",
    "likes",
    "like",
    "loves",
    "love",
    "hates",
    "hate",
    "favorite",
    "favourite",
    "works",
    "work",
    "studies",
    "plays",
    "keeps",
    "tends",
    "often",
    "is a",
    "is an",
    "allergic",
)


def learn_facts(text):
    """After he answers: if his owner said something lasting about someone Mango knows (or about himself), save one
    short fact to that person's memory. Only habits, likes and what people do; never what is happening right now.
    Runs in the background; never slows a reply."""
    low = " " + text.lower() + " "
    if not any(f" {h} " in low or f" {h}" in low for h in HABIT):
        return
    for p in MEM.people():
        rel = p["relation"].lower().replace(f"{OWNER.lower()}'s ", "")
        hit = (
            (p["name"].lower() in low)
            or (rel and f" {rel} " in low)
            or (p["name"] == OWNER and any(k in low for k in SELF_FACT))
        )
        if hit:
            fact = brain.extract_fact(text, p["name"], p["relation"])
            if fact and MEM.add_note(p["name"], fact):
                print(f"  (Mango will remember about {p['name']}: {fact})", flush=True)
                MEM.moment(f"Learned something about {p['name']}")


def context():
    """What his brain is told about who is here, who he knows and where he is."""
    if not MEM:
        return None
    f = EYES.face_now() if EYES else None
    present = (f["name"] if f and f.get("name") else "a stranger you do not know") if f else None
    return MEM.context(present)


LOG = collections.deque(maxlen=60)  # what was said, for the control page


def logline(who, text):
    if text:
        LOG.append({"t": round(time.time(), 1), "who": who, "text": text})


LINES = brain.LINES
HMAX, HMIN = pycozmo.MAX_HEAD_ANGLE.radians, pycozmo.MIN_HEAD_ANGLE.radians
LMAX, LMIN = pycozmo.MAX_LIFT_HEIGHT.mm, pycozmo.MIN_LIFT_HEIGHT.mm
VMAX, DEAD = 150.0, 0.15

# ---------- ears ----------
_whisper = None


def ears():
    global _whisper
    if _whisper is None:
        from faster_whisper import WhisperModel

        # CPU on purpose: base.en is fast enough there and leaves the graphics card to his voice
        _whisper = WhisperModel("base.en", device="cpu", compute_type="int8")
    return _whisper


def mic_device():
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0 and MIC and MIC.lower() in d["name"].lower():
            return i
    return None


class Recorder:
    def __init__(self):
        self.buf, self.stream = [], None

    def start(self):
        self.buf = []
        self.stream = sd.InputStream(
            samplerate=16000,
            channels=1,
            dtype="float32",
            device=mic_device(),
            callback=lambda d, f, t, s: self.buf.append(d.copy()),
        )
        self.stream.start()

    def stop(self):
        if not self.stream:
            return None
        self.stream.stop()
        self.stream.close()
        self.stream = None
        return np.concatenate(self.buf)[:, 0] if self.buf else None


# ---------- body ----------
class Mango:
    def __init__(self, cli):
        self.cli, self.head, self.lift, self.busy = cli, 0.0, LMIN, False

    def line(self, n):
        if 0 <= n < len(LINES):
            self.cli.play_audio(tts.synth(LINES[n]))

    def speak(self, text):
        """Sentence by sentence: the next sentence is generated while the current one plays,
        and he gestures while he talks instead of standing still."""
        import re
        import wave as _w

        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()] or [text]
        nxt = {}

        def make(i):
            nxt[i] = tts.synth(parts[i])

        make(0)
        for i in range(len(parts)):
            th = threading.Thread(target=make, args=(i + 1,), daemon=True) if i + 1 < len(parts) else None
            if th:
                th.start()
            path = nxt.pop(i)
            with _w.open(path) as f:
                dur = f.getnframes() / f.getframerate()
            self.cli.play_audio(path)
            self.talk_gestures(dur)
            if th:
                th.join()
        self.neutral()

    def talk_gestures(self, dur):
        """Small head bobs, an occasional arm flick, for as long as the sentence lasts."""
        base, t_end = max(self.head, 0.05), time.time() + dur
        while time.time() < t_end:
            self.cli.set_head_angle(float(np.clip(base + random.uniform(-0.08, 0.12), HMIN, HMAX)))
            if random.random() < 0.15:
                self.cli.set_lift_height(LMIN + random.uniform(5, 20))
            time.sleep(random.uniform(0.25, 0.5))
        self.cli.set_lift_height(LMIN)

    def neutral(self):
        self.head, self.lift = 0.1, LMIN
        self.cli.set_head_angle(0.1)
        self.cli.set_lift_height(LMIN)

    def act(self, name):
        c = self.cli
        if name == "nod":
            for a in (0.3, -0.2, 0.3, 0.0):
                c.set_head_angle(a)
                time.sleep(0.25)
        elif name == "shake":
            for d in (1, -1, 1, -1):
                c.drive_wheels(-90 * d, 90 * d, duration=0.15)
                time.sleep(0.2)
        elif name == "look_up":
            c.set_head_angle(HMAX * 0.8)
        elif name == "look_down":
            c.set_head_angle(HMIN * 0.8)
        elif name == "puff_up":
            c.set_head_angle(HMAX * 0.6)
            c.set_lift_height(LMAX)
        elif name == "square_up":  # posture only: never moves toward anyone
            c.set_head_angle(HMAX * 0.5)
            for h in (LMAX, LMIN, LMAX, LMIN, LMAX):
                c.set_lift_height(h)
                time.sleep(0.25)
        elif name == "victory_spin":
            c.set_lift_height(LMAX)
            c.drive_wheels(-180, 180, duration=2.5)
            time.sleep(2.7)
            c.set_lift_height(LMIN)
        elif name == "sulk":
            c.set_head_angle(HMIN)
            c.set_lift_height(LMIN)
            c.drive_wheels(-80, 80, duration=0.6)
        elif name == "back_off":
            c.drive_wheels(-80, -80, duration=0.5)

    def respond(self, event):
        self.cli.set_head_angle(HMAX * 0.35)  # "hmm": looks up the moment he heard you
        r = brain.think(event, context())
        print(f"Mango ({r['secs']}s): {r['say']}   [{r['action']}]", flush=True)
        if MEM and event.startswith(f"{OWNER} says:"):
            threading.Thread(
                target=learn_facts, args=(event[len(f"{OWNER} says:") :].strip(),), daemon=True
            ).start()
        logline("mango", r["say"])
        # the reaction happens NOW, while his voice is being generated, instead of after
        frozen = bool(MIND and MIND.frozen)  # after Stop everything he talks but does not move
        mover = threading.Thread(target=self.act, args=("none" if frozen else r["action"],), daemon=True)
        mover.start()
        if r["line"]:
            self.line(r["line"] - 1)
        elif r["say"]:
            self.speak(r["say"])  # voice is generated while the reaction plays
        mover.join(timeout=3)
        self.neutral()


def run_bg(m, fn, *a):
    wait = fn in (
        heard,
        answer,
    )  # what his owner says is never dropped: wait for Mango to finish his own thought
    if m.busy and not wait:
        return

    def w():
        t0 = time.time()
        while m.busy and time.time() - t0 < 20:
            time.sleep(0.1)
        m.busy = True
        try:
            fn(*a)
        except Exception as e:
            print("error:", e, flush=True)
        finally:
            m.busy = False

    threading.Thread(target=w, daemon=True).start()


MIND = None
RELATIONS = {
    "mom",
    "mother",
    "dad",
    "father",
    "brother",
    "sister",
    "friend",
    "girlfriend",
    "boyfriend",
    "cousin",
    "grandma",
    "grandpa",
    "grandmother",
    "grandfather",
    "roommate",
    "uncle",
    "aunt",
    "neighbor",
    "neighbour",
    "buddy",
    "wife",
    "husband",
}
NOT_NAMES = {
    "tired",
    "fine",
    "good",
    "here",
    "back",
    "home",
    "the",
    "a",
    "an",
    "it",
    "so",
    "just",
    "not",
    "going",
    "done",
    "busy",
    "sorry",
    "ok",
    "okay",
    "hungry",
    "sure",
    "ready",
    "leaving",
    "off",
    "out",
    "sleepy",
    "bored",
    "mango",
    "you",
    "me",
}
PENDING = {"name": None, "relation": "", "t": 0.0}


def parse_intro(text):
    """'this is my mom', 'meet my friend Jake', 'this is Sarah', 'I'm Sam', 'my name is Sam' -> (name, relation)."""
    import re

    t = text.strip().rstrip(".!?")
    m = re.search(
        r"\b(?:this is|that's|that is|meet|say hi to|say hello to)\s+(?:my\s+)?([A-Za-z]+)(?:[\s,]+([A-Za-z]+))?",
        t,
        re.I,
    )
    if m:
        a, b = m.group(1), m.group(2)
        if a.lower() in RELATIONS:
            if b and b[0].isupper() and b.lower() not in NOT_NAMES:
                return b, f"{OWNER}'s {a.lower()}"
            return a.title(), f"{OWNER}'s {a.lower()}"
        if a.lower() not in NOT_NAMES and a[0].isupper():
            return a, ""
    m = re.search(r"\b(?i:my name is|call me|i am|i'm|it's me,?)\s+([A-Z][a-z]+)\b", t)
    if m and m.group(1).lower() not in NOT_NAMES:
        return m.group(1), ""
    return None, ""


def name_face(name, relation=""):
    """Give whoever he is looking at a name. Used by voice and by the Mango page."""
    sig = EYES.fresh_sig() if EYES else None
    if sig is None:
        PENDING.update(name=name, relation=relation, t=time.time())
        return {"ok": True, "waiting": True, "note": f"Look at Mango so he can see {name}'s face."}
    p = MEM.enroll(name, sig, relation, fresh=True)  # an introduction re-teaches their face from scratch
    MEM.bond(p["name"], 0.5)
    if EYES:
        EYES.learn(p["id"])  # take several more views over the next few seconds
    return {"ok": True, "name": p["name"]}


def speaker_of(audio):
    """Who is talking, by voice: his owner, someone else (named by face if Mango can see them), or his owner by default
    before his voice is learned. Also collects samples while Mango is learning his owner's voice."""
    if not VOICE or audio is None:
        return OWNER, None
    if VOICE.training:
        vec = VOICE.embed(audio)
        if vec is not None and VOICE.learn(vec):
            left = VOICE.training
            print(f"  (learning {OWNER}'s voice: {left} more)", flush=True)
            return OWNER, ("done" if left == 0 else "more")
        return OWNER, "more"
    ok, sc, _ = VOICE.is_owner(audio)
    if ok is None:
        return OWNER, None
    if ok:
        print(f"  (voice: {OWNER}, {sc:.2f})", flush=True)
        return OWNER, None
    f = EYES.face_now() if EYES else None
    who = f["name"] if f and f.get("name") and f["name"] != OWNER else "someone"
    print(f"  (voice: not {OWNER}, {sc:.2f}; treating as {who})", flush=True)
    return who, None


def answer(m, text, who=OWNER, training=None):
    print(("You:" if who == OWNER else f"{who.title()}:"), text, flush=True)
    logline("you" if who == OWNER else "other", text if who == OWNER else f"{who.title()}: {text}")
    if MIND:
        MIND.talked()
    low = text.lower()
    if (
        VOICE
        and who == OWNER
        and ("learn my voice" in low or "learn what i sound like" in low or "remember my voice" in low)
    ):
        VOICE.start_training(4)
        m.respond(
            f"({OWNER} wants you to learn his voice. Tell him to say four more sentences to you, any sentences.)"
        )
        MIND.talked()
        return
    if VOICE and who == OWNER and "forget my voice" in low:
        VOICE.forget()
        m.respond(f"({OWNER} asked you to forget his voice. You did. Say so in character.)")
        return
    if training == "more":
        m.respond(
            f"({OWNER} is teaching you his voice. He just said: {text}. Acknowledge briefly; {VOICE.training} more to go.)"
        )
        return
    if training == "done":
        MEM.moment(f"Learned {OWNER}'s voice")
        m.respond(
            f"(You have now learned {OWNER}'s voice and will know it from anyone else's. Say so, in character.)"
        )
        return
    if who != OWNER:
        # someone else: polite but not his boss; no learning facts, no orders, no naming people
        m.respond(
            f"{who.title() if who != 'someone' else 'Someone whose voice you do not know'} says: {text}"
        )
        return
    if MEM and ("on the desk" in low or "on your fortress" in low or "on the fortress" in low):
        MEM.set_location("fortress")
        MEM.moment("Placed on the fortress")
    elif MEM and "on the floor" in low:
        MEM.set_location("floor")
        MEM.moment("Put down on the floor")
    if MEM:
        who, rel = parse_intro(text)
        if who:
            res = name_face(who, rel)
            ev = (
                f"({OWNER} just introduced {who} to you"
                + (f", {rel}" if rel else "")
                + ". "
                + (
                    "You can see their face and will remember it from now on. Greet them in character.)"
                    if not res.get("waiting")
                    else "You cannot see their face yet. Tell them to come round and look at you properly.)"
                )
            )
            m.respond(ev)
            MIND.talked()
            return
        MEM.bond(OWNER, 0.05)
    if random.random() < 0.35 and MIND:  # a quick "Hm." or "Right." so he never feels dead air
        try:
            m.cli.play_audio(tts.synth(random.choice(mind_mod.REFLEX_LINES["ack"])))
        except Exception:
            pass
    m.respond(f"{OWNER} says: " + text)
    if MIND:
        MIND.talked()


def heard(m, audio):
    if audio is None or len(audio) < 8000:
        print("(too short, hold the button while you talk)", flush=True)
        return
    segs, _ = ears().transcribe(audio, language="en", beam_size=1, vad_filter=True)
    text = " ".join(s.text for s in segs).strip()
    if not text:
        print("(didn't catch that)", flush=True)
        return
    who, training = speaker_of(audio)
    answer(m, text, who, training)


def main():
    pygame.init()
    gc.init()
    screen = pygame.display.set_mode((520, 160))
    pygame.display.set_caption("Mango")
    font = pygame.font.SysFont("segoeui", 18)
    pads = [gc.Controller(i) for i in range(pygame.joystick.get_count()) if gc.is_controller(i)]
    print(__doc__)
    print("controllers:", [p.name for p in pads] or "none yet (plug in or pair, it is picked up live)")
    rec, talking = Recorder(), False
    talking_ref = [False]
    with pycozmo.connect(enable_procedural_face=True) as cli:
        cli.set_volume(int(65535 * 0.85))

        # Edge guard : every wheel command from here on goes through it. It keeps his firmware edge stop
        # armed and allows reversing only along the track he just drove, because he has no sensor behind him.
        def edge_blocked():
            if MIND and MIND._hands_off():
                MIND.reflex("no_reverse", cooldown=12)  # his owner is driving: say why

        guard = edge_mod.EdgeGuard(
            cli,
            location=lambda: MEM.location() if MEM else None,
            log=lambda *a: print(*a, flush=True),
            on_block=edge_blocked,
        )
        m = Mango(cli)
        print("warming up his brain, ears and voice...", flush=True)
        brain.think(f"{OWNER} just switched you on.")
        tts.synth("Right.")
        threading.Thread(target=ears, daemon=True).start()
        m.line(0)
        global MIND
        mind = MIND = mind_mod.Mind(cli, m, brain, tts, log=lambda *a: print(*a, flush=True), said=logline)
        mind.guard = guard

        def on_text(text, audio=None):
            low = text.lower()
            who, training = speaker_of(audio)
            # his owner: in a conversation he can just keep talking. Anyone else must say "Mango" every time.
            if training or "mango" in low or (who == OWNER and mind.in_conversation()):
                run_bg(m, answer, m, text, who, training)
            else:
                print(f"(heard '{text}' from {who} without 'Mango')", flush=True)

        listener = ears_mod.Listener(
            ears,
            mic_device(),
            on_text,
            lambda: m.busy or talking_ref[0],
            log=lambda *a: print(*a, flush=True),
        )
        global MEM, EYES
        MEM = memory_mod.Memory()
        mind.mem = MEM
        global VOICE
        try:
            VOICE = voiceid_mod.VoiceID(MEM)
            print(
                "Voice print: "
                + (
                    f"knows {OWNER}'s voice."
                    if VOICE.enrolled()
                    else "say 'Mango, learn my voice' to teach him."
                ),
                flush=True,
            )
        except Exception as e:
            print("voice print off:", e, flush=True)

        def greet(person):
            if person:
                gap = MEM.seen(person["id"])
                ago = (
                    "a while"
                    if gap is None
                    else (f"{int(gap // 60)} minutes" if gap < 7200 else f"{int(gap // 3600)} hours")
                )
                ev = (
                    f"({person['name']}'s face just appeared in front of you. You last saw them {ago} ago. "
                    f"Greet them in character, and bring up something you remember if it fits.)"
                )
            else:
                if PENDING["name"] and time.time() - PENDING["t"] < 45 and EYES.fresh_sig() is not None:
                    p = MEM.enroll(PENDING["name"], EYES.fresh_sig(), PENDING["relation"])
                    PENDING["name"] = None
                    EYES.learn(p["id"])
                    ev = f"(Now you can see {p['name']}'s face, the person {OWNER} introduced. You will remember it. Greet them.)"
                else:
                    mind.face("Suspicion", 2.0)
                    ev = "(A face you do not know is right in front of you. Demand to know who they are, in character.)"
            run_bg(m, lambda: (m.respond(ev), mind.talked()))

        def drink(kind):
            recent = [
                p
                for p in MEM.people()
                if p["last_seen"] and time.time() - p["last_seen"] < 300 and p["name"] != OWNER
            ]
            blame = recent[0]["name"] if recent else None
            MEM.drink(kind, blame)
            mind.reflex("drink_alert", cooldown=30)
            ev = (
                f"(A {kind} just appeared on your fortress, {OWNER}'s desk"
                + (f", and {blame} was here a moment ago" if blame else "")
                + ". Demand a coaster and accuse the culprit, in character.)"
            )
            threading.Timer(2.5, lambda: run_bg(m, lambda: m.respond(ev))).start()

        try:
            last_find = [0.0]

            def found(name):
                """Exploring: remember every object he spots; say something when it is a first, at most once a minute."""
                p = cli.pose
                new = MEM.discover(name, (p.position.x, p.position.y))
                if new:
                    print(f"  (Mango discovered: {name})", flush=True)
                    mind.note(f"you discovered a {name} while exploring")
                    if time.time() - last_find[0] > 60 and not m.busy and not mind.frozen:
                        last_find[0] = time.time()
                        ev = f"(While exploring you just spotted a {name} for the first time. React in one short line, in character.)"
                        run_bg(m, lambda: m.respond(ev))

            EYES = eyes_mod.Eyes(
                cli,
                MEM,
                greet,
                drink,
                lambda: bool(cli.robot_status & pycozmo.robot.RobotStatusFlag.ARE_WHEELS_MOVING),
                log=lambda *a: print(*a, flush=True),
                on_object=found,
            )
            cli.enable_camera(enable=True, color=False)
            print(f"Eyes on: he knows {len(MEM.people())} people; location {MEM.location()}.", flush=True)
        except Exception as e:
            print("eyes could not start:", e, flush=True)
        ctl = control_mod.Control(
            m,
            cli,
            mind,
            listener,
            lambda t: run_bg(m, answer, m, t),
            LOG,
            brain.LINES,
            memory=MEM,
            eyes=EYES,
            name_face=name_face,
        )
        try:
            control_mod.start(ctl)
            print("control API is up, on this PC only.", flush=True)
        except OSError as e:
            print("control API could not start:", e, flush=True)
        print(
            "Just talk: say 'Mango' to start, then keep chatting with no button. H toggles hands-free.",
            flush=True,
        )
        print(
            "Free roam is ON: leave him alone and he wanders and talks to himself. R (or Share) toggles it.",
            flush=True,
        )
        clock, last_drive = pygame.time.Clock(), (0, 0)
        running = True
        while running:
            talking_ref[0] = talking
            mind.set_listening(talking or listener.hearing)
            for e in pygame.event.get():
                if e.type == pygame.KEYDOWN and e.key not in (
                    pygame.K_t,
                    pygame.K_h,
                    pygame.K_r,
                    pygame.K_ESCAPE,
                ):
                    mind.driven()
                if e.type == pygame.CONTROLLERBUTTONDOWN and e.button not in (
                    pygame.CONTROLLER_BUTTON_LEFTSHOULDER,
                    pygame.CONTROLLER_BUTTON_BACK,
                ):
                    mind.driven()
                if e.type == pygame.KEYDOWN and e.key == pygame.K_h:
                    listener.enabled = not listener.enabled
                    print(f"[hands-free listening {'ON' if listener.enabled else 'OFF'}]", flush=True)
                if e.type == pygame.KEYDOWN and e.key == pygame.K_r:
                    mind.toggle()
                if e.type == pygame.CONTROLLERBUTTONDOWN and e.button == pygame.CONTROLLER_BUTTON_BACK:
                    mind.toggle()
                if e.type == pygame.QUIT:
                    running = False
                elif e.type == pygame.CONTROLLERDEVICEADDED:
                    pads.append(gc.Controller(e.device_index))
                    print("controller connected:", pads[-1].name, flush=True)
                elif e.type == pygame.CONTROLLERBUTTONDOWN:
                    b = e.button
                    if b == pygame.CONTROLLER_BUTTON_LEFTSHOULDER and not talking:
                        rec.start()
                        talking = True
                        cli.set_head_angle(HMAX * 0.5)
                        print("listening...", flush=True)
                    elif b == pygame.CONTROLLER_BUTTON_A:
                        run_bg(m, m.act, "nod")
                    elif b == pygame.CONTROLLER_BUTTON_X:
                        run_bg(m, lambda: (m.act("square_up"), m.line(2)))
                    elif b == pygame.CONTROLLER_BUTTON_Y:
                        run_bg(m, lambda: (m.act("victory_spin"), m.line(3)))
                    elif b == pygame.CONTROLLER_BUTTON_B:
                        run_bg(m, m.act, "back_off")
                    elif b == pygame.CONTROLLER_BUTTON_RIGHTSHOULDER:
                        m.line(random.randrange(len(LINES)))
                    elif b == pygame.CONTROLLER_BUTTON_DPAD_UP:
                        m.line(0)
                    elif b == pygame.CONTROLLER_BUTTON_DPAD_RIGHT:
                        m.line(1)
                    elif b == pygame.CONTROLLER_BUTTON_DPAD_DOWN:
                        m.line(2)
                    elif b == pygame.CONTROLLER_BUTTON_DPAD_LEFT:
                        m.line(4)
                    elif (
                        b == pygame.CONTROLLER_BUTTON_START
                    ):  # Options: Stop everything, press again to resume
                        mind.frozen = not mind.frozen
                        cli.stop_all_motors()
                        print(
                            "[stopped: holding still until Resume]" if mind.frozen else "[resumed]",
                            flush=True,
                        )
                elif (
                    e.type == pygame.CONTROLLERBUTTONUP
                    and e.button == pygame.CONTROLLER_BUTTON_LEFTSHOULDER
                    and talking
                ):
                    talking = False
                    run_bg(m, heard, m, rec.stop())
                elif e.type == pygame.KEYDOWN:
                    k = e.key
                    if k == pygame.K_ESCAPE:
                        running = False
                    elif k == pygame.K_t and not talking:
                        rec.start()
                        talking = True
                        cli.set_head_angle(HMAX * 0.5)
                        print("listening...", flush=True)
                    elif k == pygame.K_SPACE:
                        cli.stop_all_motors()
                    elif k == pygame.K_n:
                        run_bg(m, m.act, "nod")
                    elif k == pygame.K_f:
                        run_bg(m, lambda: (m.act("square_up"), m.line(2)))
                    elif k == pygame.K_v:
                        run_bg(m, lambda: (m.act("victory_spin"), m.line(3)))
                    elif pygame.K_1 <= k <= pygame.K_5:
                        m.line(k - pygame.K_1)
                    elif k == pygame.K_i:
                        m.head = min(m.head + 0.15, HMAX)
                        cli.set_head_angle(m.head)
                    elif k == pygame.K_k:
                        m.head = max(m.head - 0.15, HMIN)
                        cli.set_head_angle(m.head)
                    elif k == pygame.K_u:
                        m.lift = min(m.lift + 15, LMAX)
                        cli.set_lift_height(m.lift)
                    elif k == pygame.K_j:
                        m.lift = max(m.lift - 15, LMIN)
                        cli.set_lift_height(m.lift)
                elif e.type == pygame.KEYUP and e.key == pygame.K_t and talking:
                    talking = False
                    run_bg(m, heard, m, rec.stop())

            # continuous drive: controller stick, else WASD held
            fwd = turn = 0.0
            for p in pads:
                ly = -p.get_axis(pygame.CONTROLLER_AXIS_LEFTY) / 32767
                lx = p.get_axis(pygame.CONTROLLER_AXIS_LEFTX) / 32767
                if abs(ly) > DEAD or abs(lx) > DEAD:
                    fwd, turn = ly, lx
                ry = -p.get_axis(pygame.CONTROLLER_AXIS_RIGHTY) / 32767
                if abs(ry) > 0.25:
                    m.head = float(np.clip(m.head + ry * 0.04, HMIN, HMAX))
                    cli.set_head_angle(m.head)
                l2 = p.get_axis(pygame.CONTROLLER_AXIS_TRIGGERLEFT) / 32767
                r2 = p.get_axis(pygame.CONTROLLER_AXIS_TRIGGERRIGHT) / 32767
                if r2 > 0.2 or l2 > 0.2:
                    m.lift = float(np.clip(m.lift + (r2 - l2) * 3, LMIN, LMAX))
                    cli.set_lift_height(m.lift)
            kp = pygame.key.get_pressed()
            if fwd == 0 and turn == 0:
                fwd = (kp[pygame.K_w] - kp[pygame.K_s]) * 0.8
                turn = (kp[pygame.K_d] - kp[pygame.K_a]) * 0.8
            if fwd or turn:
                mind.driven()
            remote = ctl.drive_now() if not (fwd or turn) else None  # the control page is driving
            l = int(np.clip((fwd + turn) * VMAX, -VMAX * 1.3, VMAX * 1.3))
            r = int(np.clip((fwd - turn) * VMAX, -VMAX * 1.3, VMAX * 1.3))
            if remote:
                l, r = remote
            if (l, r) != last_drive or (l or r):
                if l or r:
                    cli.drive_wheels(l, r, duration=0.15)  # short lease: if this program stalls, he stops
                elif last_drive != (0, 0):
                    cli.stop_all_motors()
                last_drive = (l, r)

            screen.fill((18, 18, 22))
            msg = "LISTENING..." if talking else ("thinking..." if m.busy else "ready")
            screen.blit(
                font.render(f"Mango  |  {msg}  |  controllers: {len(pads)}", True, (230, 200, 120)), (14, 14)
            )
            hf = "hands-free ON (say 'Mango')" if listener.enabled else "hands-free OFF (hold L1 or T)"
            screen.blit(
                font.render(f"{hf}  |  roam {'ON' if mind.enabled else 'OFF'}", True, (200, 200, 200)),
                (14, 50),
            )
            if listener.hearing:
                screen.blit(font.render("hearing you...", True, (120, 220, 140)), (14, 86))
            screen.blit(font.render("H hands-free, R roam, Esc quit", True, (140, 140, 140)), (14, 122))
            pygame.display.flip()
            clock.tick(20)
        cli.stop_all_motors()
    pygame.quit()


def run():
    try:
        main()
    except Exception as e:
        print("\nMango could not start:", e)
        if "connect" in str(e).lower() or "Cozmo" in str(e):
            print("This PC is not on his Wi-Fi. Take him off the charger, lift his arms once to wake him,")
            print("connect to the network his face shows (it starts with Cozmo), and run this again.")
