"""Threshold search for the yawn rule with a participant-wise cross-validation (work package 5: "improve the thresholds").

For a grid of rules (open threshold, peak, minimum duration, gap tolerance) the F1 score against the YawDD+ labels is
computed on every Mirror video. To get an honest estimate the participants are split into folds: for every fold the
best rule is chosen on the other folds only and then measured on the held-out fold. The Dash camera videos (a different
camera position, never used for choosing) are an additional external test.

Usage:
    python tools/tune_yawn.py [--folds 5] [--workers 8] [--csv yawn_tuning.csv]
"""
import argparse
import csv
import itertools
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from drowsiness.dataset import list_videos, load_series  # noqa: E402
from drowsiness.evaluation import evaluate_yawn_video  # noqa: E402
from drowsiness.metrics import percent, prf  # noqa: E402
from drowsiness.mouth import YawnTracker  # noqa: E402
from drowsiness.paths import ROOT  # noqa: E402
from tools_common import load_yawn_labels  # noqa: E402

OPEN = (0.30, 0.35, 0.40, 0.45, 0.50)
PEAK = (0.50, 0.55, 0.60, 0.70)
DURATION = (0.8, 1.0, 1.2, 1.3, 1.5, 1.8, 2.0)
GAP = (0.2, 0.3, 0.5)
GRID = [(o, p, d, g) for o, p, d, g in itertools.product(OPEN, PEAK, DURATION, GAP) if p >= o]
PREVIOUS = (0.4, 0.5, 1.3, 0.2)      # the rule before this search (chosen by hand from video-level counts)
_TRACKER = YawnTracker()
DEFAULT = (_TRACKER.mar_threshold, _TRACKER.peak_threshold, _TRACKER.min_duration_s, _TRACKER.gap_tolerance_s)


def params_dict(rule):
    return dict(mar_threshold=rule[0], peak_threshold=rule[1], min_duration_s=rule[2], gap_tolerance_s=rule[3])


def work(item):
    """One video, all rules -> array (rules, 4) of tp, fn, fp, ignored."""
    info, label = item
    series = load_series(info.path)
    out = np.zeros((len(GRID), 4), dtype=np.int32)
    for i, rule in enumerate(GRID):
        r = evaluate_yawn_video(info, series, label, params_dict(rule))
        out[i] = (r.tp, r.fn, r.fp, r.ignored)
    return out


def f1_of(counts):
    return prf(*counts[[0, 2, 1]])[2] or 0.0       # counts = tp, fn, fp -> prf(tp, fp, fn)


def collect(camera, labels, workers):
    items = [(v, labels[v.key.lower()]) for v in list_videos((camera,)) if v.key.lower() in labels]
    with Pool(workers) as pool:
        results = pool.map(work, items, chunksize=4)
    return [v for v, _ in items], np.stack(results)        # (videos, rules, 3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-talking-fp", type=int, default=1,
                    help="work package 3 requirement: at most this many false yawns in any talking video (default 1)")
    ap.add_argument("--csv", type=Path, default=ROOT / "yawn_tuning.csv")
    args = ap.parse_args()

    labels = load_yawn_labels()
    videos, counts = collect("Mirror", labels, args.workers)
    print(f"{len(videos)} Mirror videos, {len(GRID)} rules")
    participants = sorted({v.participant for v in videos})
    fold_of = {p: i % args.folds for i, p in enumerate(participants)}
    fold = np.array([fold_of[v.participant] for v in videos])
    default_index = GRID.index(DEFAULT)

    is_talking = np.array([v.kind == "talking" for v in videos])
    talking_fp = counts[:, :, 0] + counts[:, :, 2] + counts[:, :, 3]     # (videos, rules) ALL detections per video (a talking video has no yawn)

    def talking_max(mask):
        """Per rule: the largest number of false yawns in one talking video among the videos of `mask`."""
        selected = talking_fp[mask & is_talking]
        return selected.max(axis=0) if len(selected) else np.zeros(len(GRID), dtype=int)

    def choose(mask, constrained):
        """Best rule by F1 on the videos of `mask`; if constrained, only rules with at most args.max_talking_fp false
        yawns in every talking video (the work package 3 requirement)."""
        total = counts[mask].sum(axis=0)
        limit = talking_max(mask)
        feasible = [i for i in range(len(GRID)) if not constrained or limit[i] <= args.max_talking_fp]
        if not feasible:
            feasible = [int(np.argmin(limit))]
        return max(feasible, key=lambda i: (f1_of(total[i]), -GRID[i][3], GRID[i][2]))

    results = {}
    for constrained in (False, True):
        total_chosen = np.zeros(4, dtype=np.int64)
        talking_violations = 0
        title = "with the talking constraint (at most %d false yawn per talking video)" % args.max_talking_fp if constrained \
            else "without constraint"
        print(f"\n--- rule search {title} ---")
        print(f"{'fold':>4} {'rule chosen on the other folds (open, peak, min s, gap s)':<58}{'held-out F1':>12}{'talking max FP':>16}")
        for k in range(args.folds):
            best = choose(fold != k, constrained)
            test = counts[fold == k].sum(axis=0)
            total_chosen += test[best]
            held_out_max = int(talking_max(fold == k)[best])
            talking_violations += held_out_max > args.max_talking_fp
            print(f"{k:>4} {str(GRID[best]):<58}{percent(f1_of(test[best])):>12}{held_out_max:>16}")
        p, r, f = prf(total_chosen[0], total_chosen[2], total_chosen[1])
        results[constrained] = (p, r, f, talking_violations)
        print(f"Cross-validated (held-out participants): precision {percent(p)}, recall {percent(r)}, F1 {percent(f)}; "
              f"folds with a talking video above the limit: {talking_violations}")
    total_default = np.zeros(4, dtype=np.int64)
    for k in range(args.folds):
        total_default += counts[fold == k].sum(axis=0)[default_index]
    pd_, rd, fd = prf(total_default[0], total_default[2], total_default[1])
    print(f"\nDefault rule {DEFAULT} (no fitting): precision {percent(pd_)}, recall {percent(rd)}, F1 {percent(fd)}")

    allc = counts.sum(axis=0)
    all_mask = np.ones(len(videos), dtype=bool)
    limit_all = talking_max(all_mask)
    ranking = sorted(range(len(GRID)), key=lambda i: -f1_of(allc[i]))
    print("\nBest 8 rules on ALL Mirror videos (in-sample, optimistic); last column = most false yawns in one talking video:")
    for i in ranking[:8]:
        tp, fn, fp, _ = allc[i]
        pr, rc, f1 = prf(tp, fp, fn)
        print(f"  {str(GRID[i]):<30} precision {percent(pr)} recall {percent(rc)} F1 {percent(f1)}   (TP {tp}, FN {fn}, FP {fp})  talking max {limit_all[i]}")
    print(f"\nBest 5 rules that satisfy the talking constraint (in-sample):")
    ok = [i for i in ranking if limit_all[i] <= args.max_talking_fp]
    for i in ok[:5]:
        tp, fn, fp, _ = allc[i]
        pr, rc, f1 = prf(tp, fp, fn)
        print(f"  {str(GRID[i]):<30} precision {percent(pr)} recall {percent(rc)} F1 {percent(f1)}   (TP {tp}, FN {fn}, FP {fp})  talking max {limit_all[i]}")
    tp, fn, fp, _ = allc[default_index]
    pr, rc, f1 = prf(tp, fp, fn)
    print(f"  default {DEFAULT}: precision {percent(pr)} recall {percent(rc)} F1 {percent(f1)}   (TP {tp}, FN {fn}, FP {fp}); "
          f"rank {ranking.index(default_index) + 1} of {len(GRID)}; talking max {limit_all[default_index]}")
    if PREVIOUS in GRID and PREVIOUS != DEFAULT:
        tp, fn, fp, _ = allc[GRID.index(PREVIOUS)]
        pr, rc, f1 = prf(tp, fp, fn)
        print(f"  previous {PREVIOUS}: precision {percent(pr)} recall {percent(rc)} F1 {percent(f1)}   (TP {tp}, FN {fn}, FP {fp}); "
              f"talking max {limit_all[GRID.index(PREVIOUS)]}")
    ranking = ok if ok else ranking

    # external test: the Dash camera (never used for choosing)
    dash_videos, dash_counts = collect("Dash", labels, args.workers)
    if dash_videos:
        dash_all = dash_counts.sum(axis=0)
        best_all = ranking[0]
        print(f"\nDash camera ({len(dash_videos)} videos, external test):")
        candidates = [("current rule", default_index), ("best on Mirror", best_all)]
        if PREVIOUS in GRID and PREVIOUS != DEFAULT:
            candidates.append(("previous rule", GRID.index(PREVIOUS)))
        for name, i in candidates:
            tp, fn, fp, _ = dash_all[i]
            pr, rc, f1 = prf(tp, fp, fn)
            print(f"  {name:<15}{str(GRID[i]):<28} precision {percent(pr)} recall {percent(rc)} F1 {percent(f1)} (TP {tp}, FN {fn}, FP {fp})")

    with open(args.csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["open", "peak", "min_duration_s", "gap_s", "TP", "FN", "FP", "precision", "recall", "F1", "talking_max_false_yawns"])
        for i, rule in enumerate(GRID):
            tp, fn, fp, _ = allc[i]
            pr, rc, f1 = prf(tp, fp, fn)
            w.writerow([*rule, tp, fn, fp, pr, rc, f1, int(limit_all[i])])
    print(f"\nCSV: {args.csv}")


if __name__ == "__main__":
    main()
