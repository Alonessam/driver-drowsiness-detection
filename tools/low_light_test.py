"""Low light robustness test: blink detection on artificially darkened videos, with and without CLAHE.

Night driving was a risk in the project plan, with contrast enhancement (CLAHE) as the planned answer. This tool takes the
15 manually labeled blink videos, darkens every frame (brightness scaled down plus a little sensor noise, the way a dark
camera image looks) and runs the same face detection and blink detection on it, once as it is and once after CLAHE
on the lightness channel. It reports the face detection rate and the blink recall / precision for every condition.

Usage:
    python tools/low_light_test.py [--workers 8] [--output low_light_results.csv]

Frames are processed in memory only; nothing is saved except the numbers in the CSV file.
"""
import argparse
import csv
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drowsiness.paths import ROOT, resolve_video  # noqa: E402

# name: (brightness factor, noise standard deviation in grey levels, apply CLAHE)
CONDITIONS = {
    "original": (1.0, 0.0, False),
    "original + CLAHE": (1.0, 0.0, True),
    "dark (x0.25)": (0.25, 2.0, False),
    "dark (x0.25) + CLAHE": (0.25, 2.0, True),
    "very dark (x0.12)": (0.12, 2.0, False),
    "very dark (x0.12) + CLAHE": (0.12, 2.0, True),
}


def make_clahe():
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def apply_clahe(frame, clahe):
    """Contrast enhancement on the lightness channel only, so the colours stay the same."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def darken(frame, factor, noise_sd, rng):
    out = frame.astype(np.float32) * factor
    if noise_sd:
        out += rng.normal(0.0, noise_sd, frame.shape).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def run(task):
    """Processes one video under one condition; returns a result row."""
    label_file, condition = task
    from drowsiness.eye import EyeTracker, mean_ear
    from drowsiness.eye_evaluation import BLINK_KINDS, calibration_end_s, match_events, read_labels
    from drowsiness.landmarks import FaceLandmarkDetector, to_pixels
    from drowsiness.source import VideoSource

    factor, noise_sd, use_clahe = CONDITIONS[condition]
    video, labels = read_labels(label_file)
    rng = np.random.default_rng(0)
    clahe = make_clahe()
    tracker = EyeTracker()
    frames = found = 0
    clahe_s = 0.0
    with VideoSource(str(resolve_video(video))) as source, FaceLandmarkDetector() as detector:
        for _, timestamp_ms, frame in source.frames():
            if factor != 1.0 or noise_sd:
                frame = darken(frame, factor, noise_sd, rng)
            if use_clahe:
                t0 = time.perf_counter()
                frame = apply_clahe(frame, clahe)
                clahe_s += time.perf_counter() - t0
            landmarks = detector.detect(frame, timestamp_ms)
            ear = None
            frames += 1
            if landmarks is not None:
                found += 1
                height, width = frame.shape[:2]
                ear = mean_ear(to_pixels(landmarks, width, height))
            tracker.update(timestamp_ms, ear)
    blinks = [e for e in tracker.events if e.kind in BLINK_KINDS]
    valid = [t for t in labels if t >= calibration_end_s(tracker)]
    tp, fn, fp = match_events(valid, blinks, 0.25)
    return {"video": Path(video).name, "condition": condition, "frames": frames, "face_found": found,
            "labels": len(valid), "TP": tp, "FN": fn, "FP": fp,
            "clahe_ms_per_frame": round(1000 * clahe_s / frames, 2) if use_clahe and frames else 0.0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--output", type=Path, default=ROOT / "low_light_results.csv")
    args = ap.parse_args()

    files = sorted((ROOT / "labels").glob("*.json"))
    tasks = [(f, c) for c in CONDITIONS for f in files]
    print(f"{len(files)} labeled videos x {len(CONDITIONS)} conditions = {len(tasks)} runs", flush=True)
    rows = []
    start = time.time()
    with Pool(args.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(run, tasks), 1):
            rows.append(row)
            print(f"[{i}/{len(tasks)}] {time.time() - start:5.0f} s  {row['condition']:<26} {row['video']}", flush=True)

    with open(args.output, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (list(CONDITIONS).index(r["condition"]), r["video"])))

    print(f"\n{'condition':<28}{'face found':>11}{'recall':>9}{'precision':>11}{'F1':>7}{'CLAHE ms':>10}")
    for condition in CONDITIONS:
        part = [r for r in rows if r["condition"] == condition]
        frames = sum(r["frames"] for r in part)
        found = sum(r["face_found"] for r in part)
        tp = sum(r["TP"] for r in part)
        fn = sum(r["FN"] for r in part)
        fp = sum(r["FP"] for r in part)
        recall = 100 * tp / (tp + fn) if tp + fn else float("nan")
        precision = 100 * tp / (tp + fp) if tp + fp else float("nan")
        f1 = 2 * recall * precision / (recall + precision) if recall + precision else float("nan")
        ms = np.mean([r["clahe_ms_per_frame"] for r in part])
        print(f"{condition:<28}{100 * found / frames:>10.1f}%{recall:>8.1f}%{precision:>10.1f}%{f1:>6.1f}%{ms:>10.2f}"
              f"   ({tp}/{tp + fn}, FP {fp})")
    print(f"CSV: {args.output}")


if __name__ == "__main__":
    main()
