"""Tests of the controlled head drop test flow with a simulated person (reaction delay, size of the nod)."""
import random

import pytest

from drowsiness.controlled import HeadTrials
from drowsiness.head import HEAD_DROP, HeadTracker

FPS = 30
STRAIGHT = 12.0     # pitch of the calibration pose


def run_session(person, trials=5, duration_s=3.5, seed=1, face_loss=None):
    """person(command_t, t) -> pitch at time t given the start time of the current command (None = no command)."""
    tracker = HeadTracker()
    flow = HeadTrials(trials=trials, duration_s=duration_s, wait_s=(2.0, 3.0), rnd=random.Random(seed))
    command_t, t = None, 0.0
    while not flow.done_for(t, 0.5) and t < 600:
        pitch = person(command_t, t)
        if face_loss and command_t is not None and face_loss(command_t, t):
            pitch = None
        events = tracker.update(t * 1000, pitch)
        drop = any(e.kind == HEAD_DROP for e in events)
        cue = flow.update(t, tracker.is_calibrated, tracker.calibration_remaining_s(t * 1000), tracker.deviation, drop,
                          tracker.down_duration_s(t * 1000), tracker.baseline)
        if cue == "start":
            command_t = t
        elif cue == "result":
            command_t = None
        t += 1 / FPS
    return flow


def nodding(angle, reaction_s=0.7, up_early_s=0.2, duration_s=3.5):
    def person(command_t, t):
        if command_t is None:
            return STRAIGHT
        elapsed = t - command_t
        return STRAIGHT + angle if reaction_s <= elapsed < duration_s - up_early_s else STRAIGHT
    return person


def test_all_trials_caught_with_a_clear_nod():
    flow = run_session(nodding(35))
    assert len(flow.results) == 5
    assert all(r.caught for r in flow.results)
    assert flow.false_alarms == 0
    assert all(r.peak_deviation_deg == pytest.approx(35, abs=1) for r in flow.results)


def test_a_slow_person_is_still_caught():
    flow = run_session(nodding(30, reaction_s=1.2, up_early_s=0.3))
    assert all(r.caught for r in flow.results)


def test_a_nod_of_only_15_degrees_is_missed_and_the_peak_shows_why():
    flow = run_session(nodding(15), trials=2)
    assert [r.caught for r in flow.results] == [False, False]
    assert all(r.peak_deviation_deg < 20 for r in flow.results)


def test_a_person_who_ignores_the_command_is_missed():
    flow = run_session(lambda command_t, t: STRAIGHT, trials=2)
    assert [r.caught for r in flow.results] == [False, False]


def test_face_loss_is_counted_in_the_diagnostics():
    def lost(command_t, t):
        return t - command_t > 0.5
    flow = run_session(nodding(35), trials=1, face_loss=lost)
    assert not flow.results[0].caught and flow.results[0].frames_without_face > 50


def test_a_real_nod_in_which_the_face_is_lost_is_caught():
    # in the live test the face disappeared a moment after the forward movement started
    def person(command_t, t):
        if command_t is None:
            return STRAIGHT
        elapsed = t - command_t
        if elapsed < 0.7:
            return STRAIGHT
        if elapsed < 0.7 + 0.6:                                 # the forward movement: 12 -> 28 degrees in 0.6 s
            return STRAIGHT + (elapsed - 0.7) / 0.6 * 16
        return STRAIGHT + 16
    flow = run_session(person, trials=3, face_loss=lambda command_t, t: t - command_t > 1.3 and t - command_t < 3.4)
    assert all(r.caught for r in flow.results)
    assert all(r.frames_without_face > 40 for r in flow.results)


def test_a_head_drop_before_any_command_is_a_false_alarm():
    def person(command_t, t):
        if command_t is None and 3.6 < t < 6.5:
            return STRAIGHT + 35
        return nodding(35)(command_t, t)
    flow = run_session(person, trials=1, seed=3)
    assert flow.false_alarms >= 1
