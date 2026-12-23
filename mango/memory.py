"""Mango's memory: the people he knows, what he knows about them, how close he is to each, the moments
he remembers, and where he is (his fortress, his owner's desk, or the floor).

Rules: kept only on this PC, in memory.json in his data folder. A face is stored as a face signature (128 numbers), never a photo. Only people his owner names are
remembered; strangers are seen, never stored. Everything can be viewed and deleted through his control API."""

import json
import os
import secrets
import threading
import time

from .config import DATA, OWNER

PATH = DATA / "memory.json"
MAX_SIGS, MAX_NOTES, MAX_MOMENTS = 10, 20, 200


def _ago(t):
    if not t:
        return "never"
    s = time.time() - t
    if s < 90:
        return "just now"
    if s < 3600:
        return f"{int(s // 60)} minutes ago"
    if s < 86400 * 2:
        return f"{int(s // 3600)} hours ago"
    return f"{int(s // 86400)} days ago"


class Memory:
    def __init__(self):
        PATH.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.d = {
            "people": [],
            "moments": [],
            "location": "floor",
            "fortress": {"drinks_spotted": 0},
            "objects": {},
        }
        if os.path.exists(PATH):
            try:
                with open(PATH, encoding="utf-8") as f:
                    self.d.update(json.load(f))
            except (OSError, ValueError):
                pass
        if not self.find_name(OWNER):  # his owner is always his person; his face is learned when he says so
            self.d["people"].append(self._new(OWNER, "his person, the owner of the fortress"))
            self.save()

    def _new(self, name, relation=""):
        return {
            "id": secrets.token_hex(4),
            "name": name,
            "relation": relation,
            "notes": [],
            "sigs": [],
            "first_met": time.time(),
            "last_seen": 0,
            "times_seen": 0,
            "bond": 1.0,
        }

    def save(self):
        with self.lock:
            tmp = PATH.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.d, f)
            os.replace(tmp, PATH)

    # ---------- people ----------
    def people(self):
        return self.d["people"]

    def find_name(self, name):
        n = name.strip().lower()
        return next((p for p in self.d["people"] if p["name"].lower() == n), None)

    def get(self, pid):
        return next((p for p in self.d["people"] if p["id"] == pid), None)

    def enroll(self, name, sig, relation="", fresh=False):
        """fresh=True (an introduction): forget their old face views and learn them again from scratch."""
        name = " ".join(name.split())[:40].title() if name.islower() else " ".join(name.split())[:40]
        p = self.find_name(name)
        if not p:
            p = self._new(name, relation)
            self.d["people"].append(p)
            self.moment(f"Met {name} for the first time")
        if sig is not None:
            p["sigs"] = [] if fresh else p["sigs"]
            p["sigs"] = (p["sigs"] + [list(map(float, sig))])[-MAX_SIGS:]
        p["last_seen"], p["times_seen"] = time.time(), p["times_seen"] + 1
        self.save()
        return p

    def push_sig(self, pid, sig):
        """Teaching after an introduction: newest views replace the oldest."""
        p = self.get(pid)
        if p:
            p["sigs"] = (p["sigs"] + [list(map(float, sig))])[-MAX_SIGS:]
            self.save()

    def add_sig(self, pid, sig):
        p = self.get(pid)
        if p and len(p["sigs"]) < MAX_SIGS:
            p["sigs"].append(list(map(float, sig)))
            self.save()

    def seen(self, pid):
        p = self.get(pid)
        if not p:
            return None
        gap = time.time() - (p["last_seen"] or 0)
        p["last_seen"], p["times_seen"] = time.time(), p["times_seen"] + 1
        if gap > 3600:
            p["bond"] = min(10.0, p["bond"] + 0.3)
        self.save()
        return gap

    def add_note(self, name, note):
        p = self.find_name(name)
        if not p or not note:
            return False
        note = " ".join(note.split())[:160]
        if note.lower() in (n.lower() for n in p["notes"]):
            return False
        p["notes"] = (p["notes"] + [note])[-MAX_NOTES:]
        self.save()
        return True

    def bond(self, name, delta):
        p = self.find_name(name)
        if p:
            p["bond"] = max(0.0, min(10.0, p["bond"] + delta))
            self.save()

    def forget_object(self, name):
        if self.d.get("objects", {}).pop(name, None) is None:
            return False
        self.save()
        return True

    def forget(self, pid):
        p = self.get(pid)
        if not p:
            return False
        if p["name"] == OWNER:  # his owner stays; forgetting him clears his face and notes
            p["sigs"], p["notes"] = [], []
        else:
            self.d["people"] = [x for x in self.d["people"] if x["id"] != pid]
        self.d["moments"] = [m for m in self.d["moments"] if p["name"] not in m["text"]]
        self.save()
        return True

    # ---------- moments and place ----------
    def moment(self, text):
        self.d["moments"] = (self.d["moments"] + [{"t": time.time(), "text": text[:200]}])[-MAX_MOMENTS:]
        self.save()

    def set_location(self, where):
        if where in ("fortress", "floor"):
            self.d["location"] = where
            self.save()
            return True
        return False

    def location(self):
        return self.d.get("location", "floor")

    def discover(self, name, pose=None):
        """An object he has seen while exploring. Returns True the first time he ever finds this kind of thing."""
        objs = self.d.setdefault("objects", {})
        o = objs.get(name)
        new = o is None
        if new:
            o = objs[name] = {"count": 0, "first_seen": time.time(), "where": self.location()}
            self.moment(
                f"Discovered a {name}" + (" on the fortress" if self.location() == "fortress" else "")
            )
        o["count"] += 1
        o["last_seen"] = time.time()
        if pose:
            o["pose"] = [round(pose[0]), round(pose[1])]
        if not new and o["count"] % 10 == 0:
            self.save()
        elif new:
            self.save()
        return new

    def drink(self, kind, blame=None):
        self.d["fortress"]["drinks_spotted"] = self.d["fortress"].get("drinks_spotted", 0) + 1
        self.moment(f"A {kind} appeared on the fortress" + (f"; {blame} was nearby" if blame else ""))

    # ---------- what the brain gets told ----------
    def context(self, present=None):
        lines = [
            f"Where you are: {'on ' + OWNER + chr(39) + 's desk, your fortress' if self.location() == 'fortress' else 'on the floor'}."
        ]
        if present:
            lines.append(f"In front of you right now: {present}.")
        for p in self.d["people"][:12]:
            mood = (
                "very close"
                if p["bond"] >= 6
                else "friendly"
                if p["bond"] >= 3
                else "still deciding about them"
            )
            bit = f"- {p['name']}" + (f" ({p['relation']})" if p["relation"] else "")
            bit += f": seen {p['times_seen']} times, last {_ago(p['last_seen'])}; you feel {mood}."
            if p["notes"]:
                bit += " You know: " + "; ".join(p["notes"][-5:]) + "."
            lines.append(bit)
        recent = self.d["moments"][-6:]
        if recent:
            lines.append(
                "Recent memories: " + "; ".join(f"{m['text']} ({_ago(m['t'])})" for m in recent) + "."
            )
        objs = self.d.get("objects", {})
        if objs:
            top = sorted(objs.items(), key=lambda kv: -kv[1].get("last_seen", 0))[:10]
            lines.append(
                "Things you have found exploring: "
                + ", ".join(f"{k} (seen {v['count']}x, {_ago(v.get('last_seen'))})" for k, v in top)
                + "."
            )
        n = self.d["fortress"].get("drinks_spotted", 0)
        if n:
            lines.append(f"Drinks caught on your fortress so far: {n}.")
        return "\n".join(lines)

    def public(self):
        return {
            "location": self.location(),
            "drinks_spotted": self.d["fortress"].get("drinks_spotted", 0),
            "people": [
                {
                    "id": p["id"],
                    "name": p["name"],
                    "relation": p["relation"],
                    "notes": p["notes"][-8:],
                    "times_seen": p["times_seen"],
                    "last_seen": p["last_seen"],
                    "bond": round(p["bond"], 1),
                    "knows_face": bool(p["sigs"]),
                    "knows_voice": bool(p.get("voice")),
                }
                for p in self.d["people"]
            ],
            "moments": self.d["moments"][-30:],
            "objects": sorted(
                (
                    {
                        "name": k,
                        "count": v["count"],
                        "last_seen": v.get("last_seen", 0),
                        "where": v.get("where", ""),
                    }
                    for k, v in self.d.get("objects", {}).items()
                ),
                key=lambda o: -o["last_seen"],
            )[:40],
        }
