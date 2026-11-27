"""Tests of the profile session (warning, age, first save), the participant result files and the head angle fit."""
import csv
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from drowsiness.monitor import DrowsinessMonitor
from drowsiness.profile import DriverProfile, ProfileSession, compare_with_profile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from head_angle_check import fit_scale  # noqa: E402
from tools_common import append_results, clean_participant  # noqa: E402

FPS = 30


def feed(session, monitor, ear, seconds, t0_s=0.0):
    t = t0_s
    for _ in range(round(seconds * FPS)):
        monitor.process_values(t * 1000, ear, 0.05, 12.0)
        session.update(monitor, t * 1000, ear)
        t += 1 / FPS
    return t


def test_compare_with_profile():
    assert compare_with_profile(0.33, 0.32) is None
    assert compare_with_profile(0.33, 0.30) is None            # 9 % lower is within the normal variation
    warning = compare_with_profile(0.33, 0.22)
    assert warning and "33%" in warning and "tired" in warning
    assert compare_with_profile(0.33, 0.45) is None            # higher than the profile: no warning


def test_a_loaded_profile_is_used_from_the_start_and_a_normal_day_gives_no_warning(tmp_path):
    DriverProfile("a", tmp_path).save(0.33)
    monitor = DrowsinessMonitor()
    session = ProfileSession("a", monitor, folder=tmp_path)
    feed(session, monitor, 0.33, 4.0)
    assert monitor.eyes.is_calibrated and monitor.eyes.threshold == pytest.approx(0.33 * 0.72)
    assert session.warning == "" and "loaded" in session.status
    assert "WARNING" not in session.line()


def test_tired_eyes_today_give_a_warning(tmp_path):
    DriverProfile("a", tmp_path).save(0.33)
    monitor = DrowsinessMonitor()
    session = ProfileSession("a", monitor, folder=tmp_path)
    feed(session, monitor, 0.22, 4.0)
    assert "more closed" in session.warning
    assert "WARNING" in session.line()


def test_an_old_profile_is_reported(tmp_path):
    profile = DriverProfile("a", tmp_path)
    profile.save(0.33)
    data = json.loads(profile.path.read_text(encoding="utf-8"))
    data["saved"] = (datetime.now() - timedelta(days=61)).isoformat(timespec="seconds")
    profile.path.write_text(json.dumps(data), encoding="utf-8")
    assert profile.age_days() == 61
    session = ProfileSession("a", DrowsinessMonitor(), folder=tmp_path)
    assert "61 days old" in session.status


def test_a_new_profile_is_saved_after_the_first_calibration(tmp_path):
    monitor = DrowsinessMonitor()
    session = ProfileSession("new", monitor, folder=tmp_path)
    assert "new" in session.status and not (tmp_path / "new.json").exists()
    feed(session, monitor, 0.30, 4.5)
    assert (tmp_path / "new.json").exists()
    assert DriverProfile("new", tmp_path).load() == pytest.approx(0.30)
    assert "saved" in session.status


def test_reset_drops_the_stored_value_and_p_saves_the_new_calibration(tmp_path):
    DriverProfile("a", tmp_path).save(0.33)
    monitor = DrowsinessMonitor()
    session = ProfileSession("a", monitor, folder=tmp_path)
    feed(session, monitor, 0.33, 1.0)
    monitor.reset()
    session.reset()
    assert not monitor.eyes.is_calibrated and "recalibrated" in session.status
    session.save(monitor)                                          # too early: not calibrated yet
    assert "not saved" in session.status
    feed(session, monitor, 0.28, 4.5, t0_s=1.0)
    session.save(monitor)
    assert DriverProfile("a", tmp_path).load() == pytest.approx(0.28)


def test_no_profile_name_means_no_profile_effects(tmp_path):
    monitor = DrowsinessMonitor()
    session = ProfileSession(None, monitor, folder=tmp_path)
    feed(session, monitor, 0.30, 4.0)
    assert session.line() is None and list(tmp_path.iterdir()) == []


def test_sunglasses_mode_never_uses_the_profile(tmp_path):
    DriverProfile("a", tmp_path).save(0.33)
    monitor = DrowsinessMonitor(sunglasses=True)
    session = ProfileSession("a", monitor, folder=tmp_path)
    assert not monitor.eyes.is_calibrated and session.status == ""


# ---------------------------------------------------------------- participant result files
def test_participant_codes_are_cleaned():
    assert clean_participant(" P2 ") == "P2"
    assert clean_participant("Ali Veli/..") == "Ali_Veli___"
    assert clean_participant("") == "developer"


def test_old_result_files_get_the_participant_column(tmp_path):
    path = tmp_path / "results.csv"
    path.write_text("date,trial,caught\n2026-11-26,1,yes\n2026-11-26,2,no\n", encoding="utf-8")
    append_results(path, ["date", "trial", "caught", "participant"], [["2026-11-28", 1, "yes", "P2"]])
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    assert [r["participant"] for r in rows] == ["developer", "developer", "P2"]
    assert rows[0]["date"] == "2026-11-26" and rows[2]["caught"] == "yes"


def test_new_result_file_gets_a_header(tmp_path):
    path = tmp_path / "new.csv"
    append_results(path, ["a", "participant"], [[1, "P1"]])
    append_results(path, ["a", "participant"], [[2, "P2"]])
    assert path.read_text(encoding="utf-8-sig").splitlines() == ["a,participant", "1,P1", "2,P2"]


# ---------------------------------------------------------------- head angle fit
def test_fit_scale_recovers_a_known_scale():
    true = [10, 20, 30, 40]
    a, rms = fit_scale(true, [0.6 * t for t in true])
    assert a == pytest.approx(0.6) and rms == pytest.approx(0.0, abs=1e-9)


def test_fit_scale_with_noise():
    true = [10, 20, 30, 40]
    measured = [6.5, 11.4, 19.0, 24.5]            # about 0.6 x with some error
    a, rms = fit_scale(true, measured)
    assert 0.55 < a < 0.65 and rms < 3
