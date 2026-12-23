import json
from types import SimpleNamespace as NS

import pytest

from mango import brain, control, memory, mind
from tests.desk import simulate


@pytest.mark.parametrize("seed", range(1, 7))
def test_the_guard_keeps_him_on_the_desk(seed):
    robot = simulate(minutes=15, seed=seed)
    assert robot.edges > 0, "he never met an edge, so this run proves nothing"
    assert sum(robot.falls.values()) == 0


def test_without_the_guard_he_falls():
    assert sum(simulate(minutes=30, seed=1, guarded=False).falls.values()) > 0


@pytest.fixture
def quiet(monkeypatch):
    monkeypatch.setattr(brain, "history", [])
    monkeypatch.setattr(brain, "recent_says", [])
    monkeypatch.setattr(brain, "CLAUDE_KEY", None)


def test_the_small_brain_answers_when_the_big_one_fails(quiet, monkeypatch):
    def call(model, *rest):
        if model == brain.MODEL:
            raise TimeoutError
        return json.dumps({"say": "I am still here, regrettably.", "action": "nod"})

    monkeypatch.setattr(brain, "_call", call)
    reply = brain.think("Sam says: hello")
    assert (reply["say"], reply["action"]) == ("I am still here, regrettably.", "nod")
    assert brain.last_model == brain.FALLBACK


def test_he_cannot_invent_a_move(quiet, monkeypatch):
    monkeypatch.setattr(brain, "_call", lambda *a: json.dumps({"say": "Charge!", "action": "attack"}))
    assert brain.think("Sam says: go")["action"] == "none"


def test_he_does_not_repeat_himself(quiet, monkeypatch):
    lines = iter(["A fine day for it.", "A fine day for it!", "Frankly, I prefer the rug."])
    monkeypatch.setattr(brain, "_call", lambda *a: json.dumps({"say": next(lines), "action": "none"}))
    brain.think("Sam says: morning")
    assert brain.think("Sam says: morning")["say"] == "Frankly, I prefer the rug."


def test_forgetting_someone_removes_every_trace(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "PATH", tmp_path / "memory.json")
    m = memory.Memory()
    person = m.enroll("Jo", [0.1] * 128, "a friend")
    m.add_note("Jo", "Jo likes tea")
    assert "Jo likes tea" in m.context()
    assert m.forget(person["id"])
    assert "Jo" not in (tmp_path / "memory.json").read_text()


def test_every_line_is_used_before_one_repeats():
    deck = mind.Deck(["a", "b", "c"])
    drawn = [deck.draw() for _ in range(30)]
    assert all(sorted(drawn[i : i + 3]) == ["a", "b", "c"] for i in range(0, 30, 3))
    assert all(x != y for x, y in zip(drawn, drawn[1:]))


@pytest.fixture
def panel(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(control, "threading", NS(Thread=lambda **k: NS(start=lambda: None)))
    monkeypatch.setattr(control, "time", NS(time=lambda: now[0]))
    stops = []
    cli = NS(add_handler=lambda *a: None, stop_all_motors=lambda: stops.append(1))
    him = NS(driven=lambda: None, frozen=False, log=lambda *a: None)
    ctl = control.Control(NS(busy=False), cli, him, None, None, [], [])
    return NS(ctl=ctl, now=now, stops=stops, mind=him)


def test_driving_stops_when_the_page_goes_quiet(panel):
    panel.ctl.handle("POST", "/drive", {"l": 900, "r": -900})
    assert panel.ctl.drive_now() == (control.VMAX, -control.VMAX)
    panel.now[0] += control.LEASE + 0.01
    assert panel.ctl.drive_now() is None


def test_stop_holds_until_resume(panel):
    panel.ctl.handle("POST", "/stop", {})
    assert panel.stops and panel.mind.frozen
    panel.ctl.handle("POST", "/resume", {})
    assert not panel.mind.frozen
