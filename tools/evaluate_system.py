"""False alarm rate of the complete system on the YawDD driving videos (work package 4 / 5).

The complete monitor (eye, mouth and head trackers, PERCLOS, decision) is run over the cached measurements of every video
exactly as the live application would run. An alarm is the start of a FATIGUED state (the audible alarm).
Requirement of work package 4: in normal driving videos of drivers without sunglasses fewer than 1 false alarm per minute.
(In the yawning videos the driver really yawns, which usually involves closed eyes, so alarms there are not false alarms.)

Usage:
    python tools/evaluate_system.py [--csv system_alarms.csv]
"""
import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drowsiness.dataset import list_videos, load_series  # noqa: E402
from drowsiness.decision import ATTENTION, FATIGUED  # noqa: E402
from drowsiness.evaluation import system_alarm_run  # noqa: E402
from drowsiness.paths import ROOT  # noqa: E402

TARGET_PER_MIN = 1.0


def run_video(info):
    """(alarms, attention episodes, minutes, reasons Counter) for one video; sunglasses mode for sunglasses videos."""
    monitor, minutes = system_alarm_run(load_series(info.path), sunglasses=info.glasses == "sunglasses")
    reasons = Counter()
    attention = 0
    for e in monitor.events:
        if e.kind != "state":
            continue
        if f"-> {FATIGUED}" in e.detail:
            for part in e.detail.split(": ", 1)[1].split(", "):
                reasons[re.sub(r"[\d.]+%", "N%", part)] += 1
        elif f"-> {ATTENTION}" in e.detail:
            attention += 1
    return monitor.alarm_episodes, attention, minutes, reasons


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--csv", type=Path, default=ROOT / "system_alarms.csv")
    args = ap.parse_args()

    videos = list_videos(("Mirror",))
    if not videos:
        raise SystemExit("No cached videos. Run tools/build_series_cache.py first.")
    rows = []
    for info in videos:
        alarms, attention, minutes, reasons = run_video(info)
        rows.append((info, alarms, attention, minutes, reasons))

    groups = defaultdict(list)
    for info, alarms, attention, minutes, reasons in rows:
        groups[(info.kind, info.glasses)].append((info, alarms, attention, minutes, reasons))

    print(f"{'class':<18}{'glasses':<12}{'videos':>7}{'minutes':>9}{'alarms':>8}{'per min':>9}{'videos with alarm':>19}{'attention/min':>15}")
    for key in sorted(groups):
        g = groups[key]
        minutes = sum(x[3] for x in g)
        alarms = sum(x[1] for x in g)
        print(f"{key[0]:<18}{key[1]:<12}{len(g):>7}{minutes:>9.1f}{alarms:>8}{alarms / minutes:>9.2f}"
              f"{sum(1 for x in g if x[1] > 0):>19}{sum(x[2] for x in g) / minutes:>15.2f}")

    normal = [x for x in rows if x[0].kind == "normal" and x[0].glasses != "sunglasses"]
    minutes = sum(x[3] for x in normal)
    alarms = sum(x[1] for x in normal)
    reasons = Counter()
    for x in normal:
        reasons.update(x[4])
    rate = alarms / minutes
    print(f"\nNormal driving, no sunglasses: {len(normal)} videos, {minutes:.1f} min, {alarms} alarms = {rate:.2f} per minute "
          f"(target < {TARGET_PER_MIN:g}: {'MET' if rate < TARGET_PER_MIN else 'NOT MET'}); "
          f"{sum(1 for x in normal if x[1] > 0)} videos with at least one alarm")
    if reasons:
        print("Reasons of these alarms:", dict(reasons))
    with open(args.csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["video", "class", "glasses", "minutes", "alarms", "attention_episodes"])
        for info, alarms, attention, minutes, _ in rows:
            w.writerow([info.key, info.kind, info.glasses, round(minutes, 3), alarms, attention])
    print(f"CSV: {args.csv}")


if __name__ == "__main__":
    main()
