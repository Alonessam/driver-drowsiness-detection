"""PERCLOS on UTA-RLDD: alert (0), low vigilant (5) and drowsy (10) videos of the same participants (work package 4).

The videos are about 10 minutes long, so only every 3rd frame is analysed (10 fps; PERCLOS is a share of time and does not
need every frame), and the measurements (EAR, MAR, head angles) are cached as numbers in data/cache/uta/ (no images). For
every video the PERCLOS of the last 60 s is computed with the eye threshold of two calibrations:
  A) the calibration of the application: the median EAR of the first 3 s of the SAME video x 0.72,
  B) the threshold of the participant's ALERT video, used for all three videos of that participant (what a calibration
     at the start of a drive, when the driver is fresh, would give).
The complete decision logic is also run over the cached measurements (calibrated on the video's first seconds, like the
application) to count alarms and head drops.

Usage:
    python tools/perclos_uta.py [--folder ..\\kaggle] [--workers 4] [--csv uta_perclos.csv]
Privacy: UTA-RLDD videos are only processed, never shown or saved.
"""
import argparse
import csv
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drowsiness.paths import ROOT  # noqa: E402

STRIDE = 3
STATES = {"0": "alert", "5": "low_vigilant", "10": "drowsy"}
CACHE = ROOT / "data" / "cache" / "uta"
MAX_SIDE = 960


def find_videos(folder):
    """{(participant, state): path} for folders named 01, 02, ... holding 0.*, 5.* and 10.* videos."""
    found = {}
    for participant_dir in sorted(p for p in Path(folder).iterdir() if p.is_dir() and p.name.isdigit()):
        for path in participant_dir.iterdir():
            if path.stem in STATES and path.suffix.lower() in (".mov", ".mp4", ".avi", ".mkv"):
                found[(participant_dir.name, STATES[path.stem])] = path
    return found


def cache_file(participant, state):
    return CACHE / f"{participant}_{state}.npz"


def extract(item):
    (participant, state), path = item
    out = cache_file(participant, state)
    if out.exists():
        return f"{participant}/{state}", "cached"
    import cv2
    from drowsiness.eye import mean_ear
    from drowsiness.head import head_pose
    from drowsiness.landmarks import FaceLandmarkDetector, to_pixels
    from drowsiness.mouth import mouth_mar

    start = time.time()
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 1 else 30.0
    rows = []
    frame_no = 0
    with FaceLandmarkDetector() as detector:
        while True:
            if frame_no % STRIDE:
                if not cap.grab():
                    break
                frame_no += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            scale = MAX_SIDE / max(height, width)
            if scale < 1:
                frame = cv2.resize(frame, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
                height, width = frame.shape[:2]
            timestamp_ms = frame_no * 1000.0 / fps
            landmarks = detector.detect(frame, timestamp_ms)
            if landmarks is None:
                rows.append((timestamp_ms, np.nan, np.nan, np.nan))
            else:
                points = to_pixels(landmarks, width, height)
                pose = head_pose(points, width, height)
                rows.append((timestamp_ms, mean_ear(points), mouth_mar(points), np.nan if pose is None else pose[0]))
            frame_no += 1
    cap.release()
    data = np.array(rows, dtype=np.float64)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, t_ms=data[:, 0], ear=data[:, 1], mar=data[:, 2], pitch=data[:, 3], fps=fps / STRIDE)
    return f"{participant}/{state}", f"{len(data)} analysed frames in {time.time() - start:.0f} s"


def load(participant, state):
    z = np.load(cache_file(participant, state))
    return {k: z[k] for k in z.files}


def perclos_values(series, threshold):
    """PERCLOS (60 s window) sampled once per second after the warm-up: array of fractions."""
    from drowsiness.perclos import PerclosTracker

    tracker = PerclosTracker(max_dt_s=0.5)       # frames are 0.1 s apart here
    values, next_sample = [], None
    for t, ear in zip(series["t_ms"], series["ear"]):
        tracker.update(float(t), None if np.isnan(ear) else bool(ear < threshold))
        if next_sample is None:
            next_sample = t
        if t >= next_sample:
            value = tracker.perclos
            if value is not None:
                values.append(value)
            next_sample = t + 1000.0
    return np.array(values)


def own_normal_ear(series, calibration_s=3.0):
    """Normal EAR as the application calibrates it: median EAR of the first calibration_s seconds with a face."""
    ears, t0 = [], None
    for t, ear in zip(series["t_ms"], series["ear"]):
        if np.isnan(ear):
            continue
        t0 = t if t0 is None else t0
        ears.append(ear)
        if (t - t0) / 1000.0 >= calibration_s and len(ears) >= 10:
            break
    return float(np.median(ears))


def own_threshold(series, calibration_s=3.0, ratio=0.72):
    """The application's calibration: normal EAR x ratio (limits as in the app)."""
    return float(np.clip(own_normal_ear(series, calibration_s) * ratio, 0.10, 0.28))


def system_run(series):
    from drowsiness.evaluation import nan_to_none
    from drowsiness.monitor import DrowsinessMonitor

    monitor = DrowsinessMonitor()
    for t, ear, mar, pitch in zip(series["t_ms"], series["ear"], series["mar"], series["pitch"]):
        monitor.process_values(float(t), nan_to_none(ear), nan_to_none(mar), nan_to_none(pitch))
    monitor.finish()
    return monitor


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--folder", type=Path, default=ROOT.parent / "kaggle")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--csv", type=Path, default=ROOT / "uta_perclos.csv")
    args = ap.parse_args()

    videos = find_videos(args.folder)
    if not videos:
        raise SystemExit(f"No UTA-RLDD videos found in {args.folder}")
    print(f"{len(videos)} videos", flush=True)
    with Pool(args.workers) as pool:
        for name, status in pool.imap_unordered(extract, sorted(videos.items())):
            print(f"  {name}: {status}", flush=True)

    participants = sorted({p for p, _ in videos})
    rows = []
    print(f"\n{'participant':<12}{'state':<14}{'min':>5}{'thr A':>7}{'thr B':>7}{'PERCLOS A mean':>16}{'PERCLOS B mean':>16}"
          f"{'time >15% (B)':>15}{'alarms':>8}{'long closures':>14}{'head drops':>11}{'yawns':>7}")
    for p in participants:
        alert_threshold = own_threshold(load(p, "alert")) if (p, "alert") in videos else None
        for state in ("alert", "low_vigilant", "drowsy"):
            if (p, state) not in videos:
                continue
            s = load(p, state)
            thr_a = own_threshold(s)
            a = perclos_values(s, thr_a)
            b = perclos_values(s, alert_threshold) if alert_threshold is not None else np.array([])
            m = system_run(s)
            minutes = (s["t_ms"][-1] - s["t_ms"][0]) / 60000.0
            row = dict(participant=p, state=state, minutes=minutes, threshold_own=thr_a, threshold_alert=alert_threshold,
                       perclos_own_mean=float(a.mean()) if len(a) else None,
                       perclos_alert_threshold_mean=float(b.mean()) if len(b) else None,
                       share_above_15_alert_threshold=float((b > 0.15).mean()) if len(b) else None,
                       alarms=m.alarm_episodes, long_closures=m.eyes.long_closure_count, head_drops=m.head.drop_count,
                       yawns=m.yawns.yawn_count)
            rows.append(row)
            fmt = lambda v: "-" if v is None else f"{100 * v:.1f} %"  # noqa: E731
            print(f"{p:<12}{state:<14}{minutes:>5.1f}{thr_a:>7.3f}{alert_threshold or 0:>7.3f}{fmt(row['perclos_own_mean']):>16}"
                  f"{fmt(row['perclos_alert_threshold_mean']):>16}{fmt(row['share_above_15_alert_threshold']):>15}"
                  f"{m.alarm_episodes:>8}{m.eyes.long_closure_count:>14}{m.head.drop_count:>11}{m.yawns.yawn_count:>7}")

    print("\nDrowsy higher than alert (PERCLOS mean):")
    for key, name in (("perclos_own_mean", "A (own calibration)"), ("perclos_alert_threshold_mean", "B (alert-video threshold)")):
        wins = total = 0
        for p in participants:
            a = next((r[key] for r in rows if r["participant"] == p and r["state"] == "alert"), None)
            d = next((r[key] for r in rows if r["participant"] == p and r["state"] == "drowsy"), None)
            if a is not None and d is not None:
                total += 1
                wins += d > a
        print(f"  {name}: {wins} of {total} participants")
    with open(args.csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"CSV: {args.csv}")


if __name__ == "__main__":
    main()
