"""Threshold search for the PERCLOS rules of the decision (work package 5: "improve the thresholds").

The complete monitor is replayed over the cached measurements with different PERCLOS thresholds for ATTENTION and
FATIGUED. For every setting it reports the false alarm rate (audible alarms and visual warnings per minute) in the YawDD
videos of drivers without sunglasses (normal driving, talking) and what the setting finds in the UTA-RLDD videos
(alarm minutes per hour in alert, low vigilant and drowsy videos). Needs the caches of tools/build_series_cache.py and
tools/perclos_uta.py.

Usage:
    python tools/tune_perclos.py [--csv perclos_tuning.csv]
"""
import argparse
import csv
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from drowsiness.dataset import list_videos, load_series  # noqa: E402
from drowsiness.decision import ATTENTION, FATIGUED, DecisionEngine  # noqa: E402
from drowsiness.evaluation import nan_to_none  # noqa: E402
from drowsiness.monitor import DrowsinessMonitor  # noqa: E402
from drowsiness.paths import ROOT  # noqa: E402
from perclos_uta import CACHE as UTA_CACHE  # noqa: E402

FATIGUE = (0.15, 0.20, 0.25, 0.30, 0.40)
ATTENTION_T = (0.10, 0.15, 0.20)


def replay(series, attention, fatigue, sunglasses=False):
    """(alarm episodes, attention episodes, seconds in FATIGUED because of PERCLOS only, minutes)."""
    monitor = DrowsinessMonitor(sunglasses=sunglasses, engine=DecisionEngine(perclos_attention=attention, perclos_fatigue=fatigue))
    perclos_fatigue_s = 0.0
    previous = None
    attention_episodes = 0
    last_state = None
    for t, ear, mar, pitch in zip(series["t_ms"], series["ear"], series["mar"], series["pitch"]):
        result = monitor.process_values(float(t), nan_to_none(ear), nan_to_none(mar), nan_to_none(pitch))
        if result.state == ATTENTION and last_state != ATTENTION:
            attention_episodes += 1
        last_state = result.state
        if result.state == FATIGUED and result.decision.reasons and all("PERCLOS" in r for r in result.decision.reasons) and previous is not None:
            perclos_fatigue_s += (t - previous) / 1000.0
        previous = t
    monitor.finish()
    minutes = (series["t_ms"][-1] - series["t_ms"][0]) / 60000.0
    return monitor.alarm_episodes, attention_episodes, perclos_fatigue_s, minutes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--csv", type=Path, default=ROOT / "perclos_tuning.csv")
    args = ap.parse_args()

    yawdd = [(v, load_series(v.path)) for v in list_videos(("Mirror",)) if v.glasses != "sunglasses"]
    uta = []
    for f in sorted(UTA_CACHE.glob("*.npz")):
        z = np.load(f)
        participant, state = f.stem.split("_", 1)
        uta.append((participant, state, {k: z[k] for k in z.files}))
    print(f"{len(yawdd)} YawDD videos (no sunglasses), {len(uta)} UTA videos")

    rows = []
    header = (f"{'attention':>9}{'fatigue':>8} | {'normal alarms/min':>18}{'attn/min':>9} | {'talking alarms/min':>19}{'attn/min':>9} | "
              f"{'UTA PERCLOS-alarm time: alert':>30}{'low':>7}{'drowsy':>8}")
    print(header)
    for attention, fatigue in itertools.product(ATTENTION_T, FATIGUE):
        if attention >= fatigue:
            continue
        agg = defaultdict(lambda: np.zeros(4))
        for v, s in yawdd:
            if v.kind in ("normal", "talking"):
                agg[v.kind] += replay(s, attention, fatigue)
        uta_share = defaultdict(lambda: [0.0, 0.0])
        for _, state, s in uta:
            _, _, sec, minutes = replay(s, attention, fatigue)
            uta_share[state][0] += sec
            uta_share[state][1] += minutes * 60
        n, k = agg["normal"], agg["talking"]
        share = {state: (100 * a / b if b else float("nan")) for state, (a, b) in uta_share.items()}
        rows.append([attention, fatigue, n[0] / n[3], n[1] / n[3], k[0] / k[3], k[1] / k[3],
                     share.get("alert"), share.get("low_vigilant"), share.get("drowsy")])
        print(f"{attention:>9.2f}{fatigue:>8.2f} | {n[0] / n[3]:>18.2f}{n[1] / n[3]:>9.2f} | {k[0] / k[3]:>19.2f}{k[1] / k[3]:>9.2f} | "
              f"{share.get('alert', float('nan')):>29.1f}%{share.get('low_vigilant', float('nan')):>6.1f}%{share.get('drowsy', float('nan')):>7.1f}%")
    with open(args.csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["attention", "fatigue", "normal_alarms_per_min", "normal_attention_per_min", "talking_alarms_per_min",
                    "talking_attention_per_min", "uta_alert_perclos_alarm_time_pct", "uta_low_pct", "uta_drowsy_pct"])
        w.writerows(rows)
    print(f"CSV: {args.csv}")


if __name__ == "__main__":
    main()
