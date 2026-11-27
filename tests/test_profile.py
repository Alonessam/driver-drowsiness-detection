"""Tests of the driver profile and of the eye tracker / monitor that start from a saved normal EAR."""
import pytest

from drowsiness.alarm import Alarm
from drowsiness.decision import FATIGUED, NORMAL
from drowsiness.eye import EyeTracker
from drowsiness.monitor import DrowsinessMonitor
from drowsiness.profile import DriverProfile, safe_name

FPS = 30
CALM, PITCH0 = 0.05, 12.0


def test_profile_round_trip(tmp_path):
    profile = DriverProfile("Samet", folder=tmp_path)
    assert profile.load() is None
    path = profile.save(0.3141)
    assert path.exists() and path.parent == tmp_path
    assert profile.load() == pytest.approx(0.3141)


def test_profile_names_are_made_safe():
    assert safe_name("../../etc/passwd") == "______etc_passwd"
    assert safe_name("  ") == "driver"
    assert len(safe_name("x" * 100)) == 40
    assert DriverProfile("a b/c", folder=None).path.name == "a_b_c.json"


def test_unusable_profiles_are_ignored(tmp_path):
    profile = DriverProfile("bad", folder=tmp_path)
    profile.path.write_text("not json", encoding="utf-8")
    assert profile.load() is None
    profile.path.write_text('{"normal_ear": 3.0}', encoding="utf-8")
    assert profile.load() is None
    profile.path.write_text('{"other": 1}', encoding="utf-8")
    assert profile.load() is None
    with pytest.raises(ValueError):
        profile.save(0.01)


def test_eye_tracker_with_a_preset_normal_ear_needs_no_calibration():
    t = EyeTracker()
    t.preset_normal_ear(0.30)
    events = []
    now = 0.0
    for ear, frames in ((0.30, 30), (0.10, 6), (0.30, 30)):
        for _ in range(frames):
            events += t.update(now * 1000, ear)
            now += 1 / FPS
    assert t.is_calibrated and t.threshold == pytest.approx(0.30 * 0.72)
    assert t.blink_count == 1                                # counted although no 3 s calibration took place


def test_reset_calibration_forgets_the_preset():
    t = EyeTracker()
    t.preset_normal_ear(0.30)
    t.update(0.0, 0.30)
    assert t.is_calibrated
    t.reset_calibration()
    t.update(100.0, 0.30)
    assert not t.is_calibrated


def run(monitor, segments, t0_s=0.0):
    t = t0_s
    for duration, ear in segments:
        for _ in range(round(duration * FPS)):
            monitor.process_values(t * 1000, ear, CALM, PITCH0)
            t += 1 / FPS
    return t


def test_a_driver_who_is_already_tired_at_the_start_is_found_with_a_profile_but_not_without():
    tired = 0.19          # half closed eyes all the time; the rested normal EAR of this driver is 0.33
    without = DrowsinessMonitor(alarm=Alarm(sound=False))
    run(without, [(10.0, tired)])
    assert without.state == NORMAL and without.alarm_episodes == 0       # calibrated on the tired eyes: looks normal

    eyes = EyeTracker()
    eyes.preset_normal_ear(0.33)
    with_profile = DrowsinessMonitor(eyes=eyes, alarm=Alarm(sound=False))
    run(with_profile, [(10.0, tired)])
    assert with_profile.alarm_episodes >= 1                              # 0.19 is below 0.72 x 0.33 = 0.24: eyes are "closed"
    assert with_profile.state == FATIGUED


def test_the_perclos_closure_level_can_be_made_stricter():
    # an EAR of 0.20 is below 0.72 x 0.30 (closed for the blink threshold) but not below 0.40 x 0.30 (closed for a strict PERCLOS)
    normal = DrowsinessMonitor(perclos_ratio=0.72)
    strict = DrowsinessMonitor(perclos_ratio=0.40)
    for m in (normal, strict):
        run(m, [(4.0, 0.30)])
    assert normal.perclos_threshold() == pytest.approx(0.216)
    assert strict.perclos_threshold() == pytest.approx(0.12)
