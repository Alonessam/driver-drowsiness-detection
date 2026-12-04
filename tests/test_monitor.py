"""Tests of PERCLOS, the decision rules, the alarm, the session log and the complete monitor (synthetic sequences)."""
import csv

import pytest

from drowsiness.alarm import Alarm
from drowsiness.decision import ATTENTION, FATIGUED, NORMAL, DecisionEngine
from drowsiness.monitor import DrowsinessMonitor
from drowsiness.perclos import PerclosTracker
from drowsiness.session_log import SessionLog

FPS = 30
OPEN, CLOSED = 0.30, 0.10          # EAR
CALM, WIDE = 0.05, 0.9             # MAR
PITCH0 = 12.0                      # pitch of the calibration pose


# ---------------------------------------------------------------- PERCLOS
def feed_perclos(tracker, segments, t0_s=0.0):
    t = t0_s
    for duration, closed in segments:
        for _ in range(round(duration * FPS)):
            tracker.update(t * 1000, closed)
            t += 1 / FPS
    return t


def test_perclos_is_none_until_enough_time_was_observed():
    p = PerclosTracker()
    feed_perclos(p, [(10.0, True)])
    assert p.perclos is None
    feed_perclos(p, [(15.0, True)], t0_s=10.0)
    assert p.perclos == pytest.approx(1.0, abs=0.02)


def test_perclos_fraction_of_closed_time():
    p = PerclosTracker()
    feed_perclos(p, [(8.0, False), (2.0, True)] * 5)      # 20 % closed
    assert p.perclos == pytest.approx(0.20, abs=0.02)


def test_perclos_only_looks_at_the_last_60_seconds():
    p = PerclosTracker()
    t = feed_perclos(p, [(30.0, True)])
    feed_perclos(p, [(60.0, False)], t0_s=t)
    assert p.perclos == pytest.approx(0.0, abs=0.02)


def test_perclos_ignores_frames_without_a_face():
    p = PerclosTracker()
    feed_perclos(p, [(10.0, False), (10.0, None), (10.0, True), (10.0, False)])
    assert p.perclos == pytest.approx(10 / 30, abs=0.03)       # only the 30 s with a face count
    assert p.observed_s == pytest.approx(30, abs=0.5)


def test_perclos_reset():
    p = PerclosTracker()
    feed_perclos(p, [(30.0, True)])
    p.reset()
    assert p.perclos is None and p.observed_s == 0


# ---------------------------------------------------------------- decision rules
def decide(engine, t_s=100.0, long_closure=False, perclos=None, yawns=0, head=False, calibrating=False):
    return engine.update(t_s * 1000, long_closure, perclos, yawns, head, calibrating)


def test_nothing_is_normal():
    d = decide(DecisionEngine())
    assert d.state == NORMAL and not d.alarm


def test_long_eye_closure_is_fatigued_with_alarm():
    d = decide(DecisionEngine(), long_closure=True)
    assert d.state == FATIGUED and d.alarm and "eyes closed" in d.reasons[0]


def test_head_drop_is_fatigued():
    assert decide(DecisionEngine(), head=True).state == FATIGUED


def test_perclos_thresholds():
    e = DecisionEngine()
    assert decide(e, perclos=0.14).state == NORMAL
    assert decide(e, perclos=0.17).state == ATTENTION and not decide(e, perclos=0.17).alarm
    assert decide(DecisionEngine(), perclos=0.22).state == FATIGUED


def test_three_yawns_in_five_minutes_is_attention_but_two_are_not():
    assert decide(DecisionEngine(), yawns=2).state == NORMAL
    d = decide(DecisionEngine(), yawns=3)
    assert d.state == ATTENTION and not d.alarm


def test_fatigue_is_held_briefly_after_the_cause_ends():
    e = DecisionEngine(hold_s=1.5)
    assert decide(e, t_s=10.0, long_closure=True).state == FATIGUED
    assert decide(e, t_s=11.0).state == FATIGUED          # still within the hold time
    assert decide(e, t_s=12.0).state == NORMAL


def test_fatigue_wins_over_attention():
    assert decide(DecisionEngine(), perclos=0.17, yawns=4, head=True).state == FATIGUED


def test_calibration_is_always_normal():
    assert decide(DecisionEngine(), long_closure=True, head=True, calibrating=True).state == NORMAL


# ---------------------------------------------------------------- alarm and log
def test_alarm_without_sound_tracks_its_state():
    a = Alarm(sound=False)
    a.start(); a.start()
    assert a.active and a.activations == 1
    a.stop()
    assert not a.active
    a.start()
    assert a.activations == 2


def test_the_alarm_thread_makes_the_first_beep_almost_immediately():
    import time

    class RecordingAlarm(Alarm):
        def __init__(self):
            super().__init__(sound=True, pause_s=0.01)
            self.beeps = []

        def _beep(self):
            self.beeps.append(time.monotonic())
            time.sleep(0.02)

    alarm = RecordingAlarm()
    start = time.monotonic()
    alarm.start()
    deadline = start + 1.0
    while not alarm.beeps and time.monotonic() < deadline:
        time.sleep(0.001)
    alarm.stop()
    assert alarm.beeps and alarm.beeps[0] - start < 0.05        # far below the 0.5 s budget of the requirement
    time.sleep(0.1)
    count = len(alarm.beeps)
    time.sleep(0.1)
    assert len(alarm.beeps) == count                             # it really stops


def test_muting_stops_an_active_alarm_and_unmuting_restarts_it():
    import time

    class RecordingAlarm(Alarm):
        def __init__(self):
            super().__init__(sound=True, pause_s=0.01)
            self.beeps = 0

        def _beep(self):
            self.beeps += 1
            time.sleep(0.01)

    alarm = RecordingAlarm()
    alarm.start()
    time.sleep(0.1)
    alarm.set_sound(False)                 # bug found in WP7: the beeping went on until the alarm ended
    time.sleep(0.1)
    count = alarm.beeps
    time.sleep(0.1)
    assert alarm.active and alarm.beeps == count and not alarm.beeping
    alarm.set_sound(True)                  # unmuting during the same alarm beeps again at once
    time.sleep(0.1)
    assert alarm.beeps > count
    alarm.stop()


def test_session_log_writes_rows(tmp_path):
    path = tmp_path / "logs" / "session.csv"
    with SessionLog(path) as log:
        log.write(1.234, "yawn", "open since 0.1 s", "NORMAL")
    rows = list(csv.reader(open(path, encoding="utf-8-sig")))
    assert rows[0] == ["time_s", "event", "detail", "state"]
    assert rows[1] == ["1.23", "yawn", "open since 0.1 s", "NORMAL"]


# ---------------------------------------------------------------- complete monitor
def run(monitor, segments, t0_s=0.0):
    """segments: [(duration_s, ear, mar, pitch)]. Returns the end time."""
    t = t0_s
    for duration, ear, mar, pitch in segments:
        for _ in range(round(duration * FPS)):
            monitor.process_values(t * 1000, ear, mar, pitch)
            t += 1 / FPS
    return t


@pytest.fixture
def monitor():
    m = DrowsinessMonitor(alarm=Alarm(sound=False))
    run(m, [(4.0, OPEN, CALM, PITCH0)])
    assert not m.calibrating
    return m


def test_alarm_starts_within_half_a_second_after_1_5_seconds_of_closed_eyes(monitor):
    t0 = 4.0 + 1.0
    run(monitor, [(1.0, OPEN, CALM, PITCH0), (3.0, CLOSED, CALM, PITCH0)], t0_s=4.0)
    assert monitor.state == FATIGUED and monitor.alarm_episodes == 1
    latency = monitor.alarm_started_ms / 1000.0 - (t0 + 1.5)
    assert -1e-6 <= latency <= 0.5                # requirement: at most 0.5 s after the 1.5 s are exceeded
    assert latency < 2 / FPS                      # in fact within one or two frames


def test_alarm_stops_after_the_eyes_open(monitor):
    run(monitor, [(1.0, OPEN, CALM, PITCH0), (2.0, CLOSED, CALM, PITCH0), (3.0, OPEN, CALM, PITCH0)], t0_s=4.0)
    assert monitor.state == NORMAL and not monitor.alarm.active


def test_ordinary_blinks_never_raise_the_alarm(monitor):
    run(monitor, [(3.3, OPEN, CALM, PITCH0), (0.2, CLOSED, CALM, PITCH0)] * 40 + [(1.0, OPEN, CALM, PITCH0)], t0_s=4.0)  # 6 % closed
    assert monitor.alarm_episodes == 0 and monitor.eyes.blink_count == 40


def test_head_drop_raises_the_alarm(monitor):
    run(monitor, [(1.0, OPEN, CALM, PITCH0), (2.0, OPEN, CALM, PITCH0 + 30)], t0_s=4.0)
    assert monitor.state == FATIGUED
    assert any(e.kind == "head_drop" for e in monitor.events)


def test_three_yawns_give_attention_not_an_alarm(monitor):
    t = 4.0
    for _ in range(3):
        t = run(monitor, [(2.0, OPEN, CALM, PITCH0), (2.0, OPEN, WIDE, PITCH0)], t0_s=t)
    t = run(monitor, [(1.0, OPEN, CALM, PITCH0)], t0_s=t)
    assert monitor.yawns.yawn_count == 3
    assert monitor.state == ATTENTION and monitor.alarm_episodes == 0


def test_sustained_slow_blinking_raises_perclos_attention_then_fatigue(monitor):
    # a closure of 0.3 s every 3.0 s is 10 % closed time; 0.8 s every 3 s is 27 %
    t = run(monitor, [(2.7, OPEN, CALM, PITCH0), (0.3, CLOSED, CALM, PITCH0)] * 15, t0_s=4.0)
    assert monitor.state in (NORMAL, ATTENTION)
    run(monitor, [(2.2, OPEN, CALM, PITCH0), (0.8, CLOSED, CALM, PITCH0)] * 25, t0_s=t)    # 27 % closed
    assert monitor.state == FATIGUED
    assert any("PERCLOS" in e.detail for e in monitor.events if e.kind == "state")


def test_sunglasses_mode_ignores_the_eyes_but_not_the_head():
    m = DrowsinessMonitor(sunglasses=True, alarm=Alarm(sound=False))
    run(m, [(4.0, 0.01, CALM, PITCH0)])                 # the "eyes" look closed all the time
    run(m, [(5.0, 0.01, CALM, PITCH0)], t0_s=4.0)
    assert m.state == NORMAL and m.eyes.long_closure_count == 0
    run(m, [(2.0, 0.01, CALM, PITCH0 + 30)], t0_s=9.0)
    assert m.state == FATIGUED


def test_no_decision_during_calibration():
    m = DrowsinessMonitor()
    run(m, [(2.0, CLOSED, CALM, PITCH0 + 40)])
    assert m.calibrating and m.state == NORMAL


def test_face_lost_does_not_trigger_anything():
    m = DrowsinessMonitor()
    run(m, [(4.0, OPEN, CALM, PITCH0), (10.0, None, None, None)])
    assert m.state == NORMAL and m.alarm_episodes == 0


def test_events_are_logged(tmp_path, monitor):
    log = SessionLog(tmp_path / "s.csv")
    monitor.log = log
    run(monitor, [(1.0, OPEN, CALM, PITCH0), (2.0, CLOSED, CALM, PITCH0), (1.0, OPEN, CALM, PITCH0)], t0_s=4.0)
    monitor.finish()
    log.close()
    rows = list(csv.DictReader(open(tmp_path / "s.csv", encoding="utf-8-sig")))
    kinds = [r["event"] for r in rows]
    assert "long_closure" in kinds and "state" in kinds and kinds[-1] == "end"


def test_reset_recalibrates(monitor):
    run(monitor, [(1.0, OPEN, CALM, PITCH0), (2.0, CLOSED, CALM, PITCH0)], t0_s=4.0)
    monitor.reset()
    assert monitor.calibrating and monitor.alarm_episodes == 0 and monitor.state == NORMAL
