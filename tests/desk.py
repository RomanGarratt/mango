"""A simulated desk. It runs Mango's real roaming, fidgeting and edge code against a pretend robot in virtual time
and counts how often he goes over. Usage: python -m tests.desk [minutes] [seed]"""

import math
import random
import sys
import types
from types import SimpleNamespace as NS

import pycozmo

from mango import edge, mind

F = pycozmo.robot.RobotStatusFlag
DESK_W, DESK_H = 700.0, 450.0
SENSOR = 28.0  # mm ahead of his centre: his only cliff sensor
BALANCE = -8.0  # his weight sits just behind the middle; past the edge, he goes over
SLIP = 0.45  # his treads slip on a desk, so he turns less than half as far as the wheels say


class Clock:
    def __init__(self):
        self.t, self.robot = 1000.0, None

    def time(self):
        return self.t

    def sleep(self, seconds):
        end = self.t + max(0.0, seconds)
        while self.t < end - 1e-9:
            step = min(0.01, end - self.t)
            self.t += step
            self.robot.step(step)


class Robot:
    """The parts of pycozmo's client that the edge guard and the mind use."""

    def __init__(self, clock):
        self.clock, self.handlers = clock, {}
        self.l = self.r = 0.0
        self.robot_status = 0
        self.falls = {"reverse": 0, "forward": 0, "turn": 0}
        self.edges = 0
        self.conn = NS(send=lambda packet: None)
        self.centre()

    def centre(self):
        self.x, self.y, self.h = DESK_W / 2, DESK_H / 2, random.uniform(-math.pi, math.pi)
        self.l = self.r = 0.0

    def add_handler(self, event, fn):
        self.handlers.setdefault(event, []).append(fn)

    def dispatch(self, event, *args):
        for fn in self.handlers.get(event, []):
            fn(self, *args)

    @property
    def pose(self):
        return pycozmo.util.Pose(self.x, self.y, 0, angle_z=pycozmo.util.Angle(radians=self.h))

    @property
    def left_wheel_speed(self):
        return NS(mmps=self.l)

    @property
    def right_wheel_speed(self):
        return NS(mmps=self.r)

    def drive_wheels(self, l, r, lacc=0.0, racc=0.0, duration=None):
        self.l, self.r = float(l), float(r)
        if duration is not None:
            self.clock.sleep(duration)
            self.stop_all_motors()

    def stop_all_motors(self):
        self.l = self.r = 0.0

    def set_head_angle(self, angle):
        pass

    def set_lift_height(self, height):
        pass

    def over(self, ahead):
        x, y = self.x + ahead * math.cos(self.h), self.y + ahead * math.sin(self.h)
        return not (0 <= x <= DESK_W and 0 <= y <= DESK_H)

    def step(self, dt):
        v, w = (self.l + self.r) / 2, (self.r - self.l) / 45.0 * SLIP
        self.x += v * dt * math.cos(self.h)
        self.y += v * dt * math.sin(self.h)
        self.h += w * dt
        cliff = self.over(SENSOR)
        if cliff != bool(self.robot_status & F.CLIFF_DETECTED):
            self.robot_status ^= F.CLIFF_DETECTED
            if cliff:
                self.edges += 1
                self.l = self.r = 0.0  # his firmware stops him at an edge he can see
            self.dispatch(pycozmo.event.EvtCliffDetectedChange, cliff)
        if self.over(BALANCE):
            self.falls["reverse" if v < -1 else "forward" if v > 1 else "turn"] += 1
            self.centre()
            self.robot_status &= ~F.CLIFF_DETECTED
            self.dispatch(pycozmo.event.EvtRobotPickedUpChange, True)
            self.dispatch(pycozmo.event.EvtRobotPickedUpChange, False)
        self.dispatch(pycozmo.event.EvtRobotStateUpdated)


def simulate(minutes, seed, guarded=True):
    random.seed(seed)
    clock = Clock()
    robot = clock.robot = Robot(clock)
    fake = types.SimpleNamespace(time=clock.time, sleep=clock.sleep)
    saved = mind.time, edge.time, edge.threading
    no_threads = NS(Thread=lambda **k: NS(start=lambda: None), RLock=edge.threading.RLock)
    mind.time = edge.time = fake
    edge.threading = no_threads
    try:
        m = mind.Mind.__new__(mind.Mind)  # his mind without the voice, face and sensor threads
        m.cli, m.log = robot, lambda *a: None
        m.enabled, m.frozen, m.listening, m.listen_since = True, False, False, 0.0
        m.last_drive = m.last_talk = 0.0
        m.cliff = m.held = m.tipped = False
        m.pickups, m.notes = [], []
        m.mem = NS(location=lambda: "fortress")
        m.body = NS(busy=False)
        m.reflex = lambda *a, **k: None
        m.guard = None
        robot.add_handler(pycozmo.event.EvtCliffDetectedChange, m._on_cliff)
        if guarded:
            m.guard = edge.EdgeGuard(robot, location=lambda: "fortress", log=lambda *a: None)
        end = clock.t + minutes * 60
        while clock.t < end:
            r = random.random()
            if m.cliff:
                m._escape_cliff()
            elif r < 0.70:
                m._roam_step()
            elif r < 0.85:  # just after somebody drove him
                m.last_drive = clock.t - 4
                m._fidget()
                m.last_drive = 0.0
            elif r < 0.93:  # his brain picks the back_off move
                robot.drive_wheels(-80, -80, duration=0.5)
            else:  # somebody pulls the stick back for a second
                m.last_drive = clock.t
                for _ in range(7):
                    robot.drive_wheels(-120, -120, duration=0.15)
                m.last_drive = 0.0
    finally:
        mind.time, edge.time, edge.threading = saved
    return robot


if __name__ == "__main__":
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 30
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    for guarded in (False, True):
        robot = simulate(minutes, seed, guarded)
        print(
            f"guard {'on ' if guarded else 'off'}: {minutes:.0f} minutes, {robot.edges} edges met, falls {robot.falls}"
        )
