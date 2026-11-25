"""Evaluates the yawn detector against the YawDD+ frame-level labels on all YawDD videos (work package 5).

Needs the cache (tools/build_series_cache.py) and the labels (tools/yawddplus.py download, then convert).
A detected yawn is correct (TP) if it overlaps a YawDD+ yawn of at least 1 s (tolerance 0.5 s); a YawDD+ yawn without a
detection is a miss (FN); a detection that matches nothing is a false yawn (FP). YawDD+ segments shorter than 1 s (mostly
single annotated frames in talking videos) are not counted as yawns, and detections overlapping them are ignored.

Usage:
    python tools/evaluate_yawns_plus.py [--camera Mirror|Dash] [--csv yawn_plus_evaluation.csv]
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drowsiness.dataset import list_videos, load_series  # noqa: E402
from drowsiness.evaluation import evaluate_yawn_video, summarize  # noqa: E402
from drowsiness.metrics import percent, wilson_interval  # noqa: E402
from drowsiness.paths import ROOT  # noqa: E402
from tools_common import load_yawn_labels  # noqa: E402

PARAMS = {}      # empty = the defaults of YawnTracker (the settings used by the application)


def line(name, s):
    low, high = wilson_interval(s["tp"], s["references"])
    ci = "" if low is None else f"  (recall 95% CI {100 * low:.0f}-{100 * high:.0f} %)"
    print(f"{name:<28}{s['videos']:>6}{s['references']:>7}{s['tp']:>6}{s['fn']:>5}{s['fp']:>5}"
          f"{percent(s['precision']):>11}{percent(s['recall']):>10}{percent(s['f1']):>10}"
          f"{(s['fp_per_min'] if s['fp_per_min'] is not None else 0):>9.2f}{ci}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--camera", choices=["Mirror", "Dash"], default="Mirror")
    ap.add_argument("--csv", type=Path, default=ROOT / "yawn_plus_evaluation.csv")
    args = ap.parse_args()

    labels = load_yawn_labels()
    rows = []
    for info in list_videos((args.camera,)):
        label = labels.get(info.key.lower())
        if label is None:
            continue
        rows.append(evaluate_yawn_video(info, load_series(info.path), label, PARAMS))
    if not rows:
        raise SystemExit("No cached videos with labels. Build the cache and convert the YawDD+ labels first.")

    print(f"{'group':<28}{'videos':>6}{'yawns':>7}{'TP':>6}{'FN':>5}{'FP':>5}{'precision':>11}{'recall':>10}{'F1':>10}{'FP/min':>9}")
    line(f"ALL {args.camera} videos", summarize(rows))
    for title, key in (("class", lambda r: r.kind), ("glasses", lambda r: r.glasses)):
        groups = defaultdict(list)
        for r in rows:
            groups[key(r)].append(r)
        for name in sorted(groups):
            line(f"{title}: {name}", summarize(groups[name]))
    with open(args.csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["video", "class", "glasses", "yawns", "TP", "FN", "FP", "ignored", "minutes"])
        for r in rows:
            w.writerow([r.key, r.kind, r.glasses, r.references, r.tp, r.fn, r.fp, r.ignored, round(r.minutes, 3)])
    print(f"\nCSV: {args.csv}")


if __name__ == "__main__":
    main()
