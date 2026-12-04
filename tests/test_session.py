"""Tests of the drive session behind the desktop application, the CLAHE enhancement and the PERCLOS reason text."""
import csv

import numpy as np
import pytest

from drowsiness.decision import ATTENTION, FATIGUED, NORMAL, DecisionEngine
from drowsiness.enhance import apply_clahe, make_clahe
from drowsiness.session import DriveSession, Summary

FPS = 30


class FakeDetector:
    """Stands in for the MediaPipe detector: never finds a face, remembers what it was given."""

    def __init__(self):
        self.inputs = []

    def detect(self, frame, timestamp_ms):
        self.inputs.append(frame)
        return None


def frames(session, detector, seconds, frame=None, t0_s=0.0):
    frame = np.full((48, 64, 3), 120, np.uint8) if frame is None else frame
    result = None
    for i in range(round(seconds * FPS)):
        result = session.step(frame, (t0_s + i / FPS) * 1000, detector)
    return result


def quiet_session(**kwargs):
    kwargs.setdefault("log", False)
    return DriveSession(sound=False, **kwargs)


def test_frames_without_a_face():
    session = quiet_session()
    picture, snap = frames(session, FakeDetector(), 2.0)
    assert not snap.face_found
    assert snap.state == NORMAL and snap.calibration_text
    assert snap.ear is None and snap.mar is None
    summary = session.finish()
    assert summary.frames == 60 and summary.face_rate == 0.0
    assert summary.blinks == summary.yawns == summary.alarms == 0


def test_privacy_mode_shows_no_image():
    frame = np.full((48, 64, 3), 200, np.uint8)
    session = quiet_session(privacy=True)
    picture, snap = session.step(frame, 0.0, FakeDetector())
    assert snap.privacy and not picture.any()
    session.set_privacy(False)
    picture, snap = session.step(frame, 40.0, FakeDetector())
    assert not snap.privacy and np.array_equal(picture, frame)


def test_clahe_option_changes_what_the_detector_sees():
    rng = np.random.default_rng(1)
    dark = (rng.random((96, 128, 3)) * 30).astype(np.uint8)      # dark, low contrast
    detector = FakeDetector()
    session = quiet_session()
    session.step(dark, 0.0, detector)
    session.set_clahe(True)
    _, snap = session.step(dark, 40.0, detector)
    assert snap.clahe
    assert np.array_equal(detector.inputs[0], dark)
    assert detector.inputs[1].std() > dark.std()


def test_apply_clahe_keeps_shape_and_raises_contrast():
    rng = np.random.default_rng(2)
    dark = (rng.random((60, 80, 3)) * 25).astype(np.uint8)
    out = apply_clahe(dark, make_clahe())
    assert out.shape == dark.shape and out.dtype == np.uint8
    assert out.std() > dark.std()


def test_log_file_and_summary(tmp_path):
    path = tmp_path / "drive.csv"
    session = DriveSession(sound=False, log_path=path)
    frames(session, FakeDetector(), 1.0)
    summary = session.finish()
    assert session.finish() is summary                     # a second call changes nothing
    rows = list(csv.reader(open(path, encoding="utf-8-sig")))
    assert rows[0] == ["time_s", "event", "detail", "state"]
    assert rows[-1][1] == "end"
    assert summary.log_path == str(path)
    assert summary.duration_s == pytest.approx(29 / FPS)


def test_summary_counts_the_monitor_events():
    session = quiet_session()
    monitor = session.monitor
    t = 0.0

    def feed(ear, seconds):
        nonlocal t
        for _ in range(round(seconds * FPS)):
            monitor.process_values(t * 1000, ear, 0.05, 12.0)
            t += 1 / FPS

    feed(0.30, 4.0)                    # calibration and open eyes
    for _ in range(3):                 # three normal blinks
        feed(0.10, 0.15)
        feed(0.30, 1.0)
    feed(0.10, 2.0)                    # long closure -> FATIGUED
    feed(0.30, 3.0)
    summary = session.finish()
    assert summary.blinks == 3
    assert summary.long_closures == 1
    assert summary.alarms == 1
    assert any("Blinks: 3" in line for line in summary.lines())


def test_graph_history_keeps_only_the_window():
    session = quiet_session(graph_s=2.0)
    _, snap = frames(session, FakeDetector(), 5.0)
    times = [t for t, _ in snap.mar_history]
    assert times[-1] - times[0] <= 2.0 + 1e-6
    assert len(times) >= 2 * FPS - 1


def test_sunglasses_mode_turns_the_eye_measures_off():
    session = quiet_session()
    session.set_sunglasses(True)
    _, snap = frames(session, FakeDetector(), 1.0)
    assert snap.sunglasses and snap.ear_threshold is None
    assert snap.perclos is None and "sunglasses" in snap.perclos_text
    assert all(value is None for _, value in snap.ear_history)


def test_folders_given_as_text_work(tmp_path):
    """Bug found by the integration test (WP7): a profile folder or log path given as a str crashed the session."""
    session = DriveSession(sound=False, log_path=str(tmp_path / "log.csv"), profile_name="p", profile_folder=str(tmp_path))
    frames(session, FakeDetector(), 0.5)
    summary = session.finish()
    assert (tmp_path / "log.csv").exists() and summary.log_path == str(tmp_path / "log.csv")


def test_summary_lines_format():
    summary = Summary(duration_s=125.4, frames=3762, face_rate=0.987, blinks=40, slow_blinks=3, long_closures=1,
                      yawns=2, head_drops=0, alarms=1, attention_episodes=2, max_perclos=0.123, log_path="logs/x.csv")
    text = "\n".join(summary.lines())
    assert "2 min 5 s" in text and "98.7 %" in text and "12.3 %" in text and "logs/x.csv" in text


def test_perclos_reason_has_one_decimal():
    engine = DecisionEngine()
    d = engine.update(0.0, False, 0.153, 0, False)
    assert d.state == ATTENTION and d.reasons == ("PERCLOS 15.3% > 15%",)
    d = engine.update(40.0, False, 0.2049, 0, False)
    assert d.state == FATIGUED and d.reasons == ("PERCLOS 20.5% > 20%",)
