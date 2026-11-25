"""Tests of the dataset name parsing, the YawDD+ conversion and the offline evaluation functions (synthetic series)."""
import sys
from pathlib import Path

import numpy as np
import pytest

from drowsiness.dataset import parse_video
from drowsiness.evaluation import detect_yawns, evaluate_yawn_video, summarize, system_alarm_run

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from yawddplus import segments_from_frames  # noqa: E402

FPS = 30.0


def series(segments):
    """Cached-series-like dict from [(duration_s, ear, mar, pitch)]."""
    ear, mar, pitch = [], [], []
    for duration, e, m, p in segments:
        n = round(duration * FPS)
        ear += [e] * n
        mar += [m] * n
        pitch += [p] * n
    t = np.arange(len(ear)) * 1000.0 / FPS
    return {"t_ms": t, "ear": np.array(ear, float), "mar": np.array(mar, float), "pitch": np.array(pitch, float), "fps": FPS}


def test_parse_video_names():
    v = parse_video(Path("Mirror/Female_mirror/17-FemaleSunGlasses-Talking.avi"))
    assert (v.camera, v.glasses, v.kind, v.participant) == ("Mirror", "sunglasses", "talking", ("Female", 17))
    assert v.key == "Mirror/17-FemaleSunGlasses-Talking"
    v = parse_video(Path("Mirror/Male_mirror Avi Videos/3-MaleGlasses-Yawning.avi"))
    assert (v.glasses, v.kind, v.participant) == ("glasses", "yawning", ("Male", 3))
    v = parse_video(Path("Dash/Female/1-FemaleNoGlasses.avi"))
    assert (v.camera, v.kind, v.glasses) == ("Dash", "dash", "no_glasses")
    v = parse_video(Path("Mirror/Female_mirror/5-FemaleNoGlasses-Talking&Yawning.avi"))
    assert v.kind == "talking&yawning"
    v = parse_video(Path("Mirror/Male_mirror Avi Videos/8-MaleGlassesBeard-Normal.avi"))
    assert (v.glasses, v.kind, v.participant) == ("glasses", "normal", ("Male", 8))
    v = parse_video(Path("Mirror/Male_mirror Avi Videos/19-MaleGlassesmoustache-Talking.avi"))
    assert (v.glasses, v.kind) == ("glasses", "talking")
    v = parse_video(Path("Dash/Female/11-FemaleGlasses.avi.avi"))      # a few files have a doubled extension
    assert (v.stem, v.key, v.glasses) == ("11-FemaleGlasses", "Dash/11-FemaleGlasses", "glasses")
    assert parse_video(Path("Dash/Male/13-MaleNoGlasses .avi")).stem == "13-MaleNoGlasses"
    assert parse_video(Path("Mirror/readme.avi")) is None


def test_segments_from_frames_merges_small_gaps():
    # frames 10-19, a gap of 2 frames, 22-30 and a separate yawn at 100-129
    frames = list(range(10, 20)) + list(range(22, 31)) + list(range(100, 130))
    segments = segments_from_frames(frames, fps=30.0, gap=3)
    assert len(segments) == 2
    assert segments[0] == [pytest.approx(10 / 30, abs=1e-3), pytest.approx(31 / 30, abs=1e-3)]
    assert segments[1] == [pytest.approx(100 / 30, abs=1e-3), pytest.approx(130 / 30, abs=1e-3)]
    assert segments_from_frames([]) == []


def test_detect_yawns_finds_the_wide_openings():
    s = series([(2.0, 0.3, 0.05, 10), (3.0, 0.3, 0.9, 10), (2.0, 0.3, 0.05, 10), (0.8, 0.3, 0.9, 10), (2.0, 0.3, 0.05, 10)])
    found = detect_yawns(s)
    assert len(found) == 1                                  # the 0.8 s opening is too short
    assert found[0][0] == pytest.approx(2.0, abs=0.1) and found[0][1] == pytest.approx(5.0, abs=0.2)


LABEL = {"segments": [[2.0, 5.0], [20.0, 20.4]], "frames": 100, "yawn_frames": 100, "fps": 30.0}


def test_yawn_video_counts_true_missed_and_false():
    s = series([(2.0, 0.3, 0.05, 10), (3.0, 0.3, 0.9, 10), (4.0, 0.3, 0.05, 10), (3.0, 0.3, 0.9, 10), (2.0, 0.3, 0.05, 10)])
    info = parse_video(Path("Mirror/Female_mirror/1-FemaleNoGlasses-Yawning.avi"))
    row = evaluate_yawn_video(info, s, {"segments": [[2.0, 5.0]], "frames": 1, "yawn_frames": 1, "fps": 30.0}, {})
    assert (row.references, row.tp, row.fn, row.fp) == (1, 1, 0, 1)         # the second opening has no label: a false yawn
    row = evaluate_yawn_video(info, s, {"segments": [[40.0, 43.0]], "frames": 1, "yawn_frames": 1, "fps": 30.0}, {})
    assert (row.references, row.tp, row.fn, row.fp) == (1, 0, 1, 2)         # label elsewhere: missed, and two false yawns


def test_short_reference_segments_are_ignored_and_do_not_make_detections_false():
    s = series([(2.0, 0.3, 0.05, 10), (3.0, 0.3, 0.9, 10), (2.0, 0.3, 0.05, 10)])
    info = parse_video(Path("Mirror/Female_mirror/1-FemaleNoGlasses-Talking.avi"))
    row = evaluate_yawn_video(info, s, {"segments": [[3.0, 3.4]], "frames": 1, "yawn_frames": 1, "fps": 30.0}, {})
    assert (row.references, row.tp, row.fn, row.fp, row.ignored) == (0, 0, 0, 0, 1)


def test_summarize_totals():
    s = series([(2.0, 0.3, 0.05, 10), (3.0, 0.3, 0.9, 10), (2.0, 0.3, 0.05, 10)])
    info = parse_video(Path("Mirror/Female_mirror/1-FemaleNoGlasses-Yawning.avi"))
    row = evaluate_yawn_video(info, s, {"segments": [[2.0, 5.0]], "frames": 1, "yawn_frames": 1, "fps": 30.0}, {})
    total = summarize([row, row])
    assert total["tp"] == 2 and total["fp"] == 0 and total["f1"] == pytest.approx(1.0)
    assert total["minutes"] == pytest.approx(2 * 7 / 60, abs=0.01)


def test_system_alarm_run_counts_alarm_episodes():
    quiet = series([(10.0, 0.3, 0.05, 10)])
    monitor, minutes = system_alarm_run(quiet)
    assert monitor.alarm_episodes == 0 and minutes == pytest.approx(10 / 60, abs=0.01)
    closed = series([(5.0, 0.3, 0.05, 10), (4.0, 0.1, 0.05, 10), (3.0, 0.3, 0.05, 10)])
    monitor, _ = system_alarm_run(closed)
    assert monitor.alarm_episodes == 1
