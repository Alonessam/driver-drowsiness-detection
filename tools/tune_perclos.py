"""Search for the PERCLOS settings of the decision (work package 5: "improve the thresholds").

Three settings are searched: the closure level of PERCLOS (EAR below this fraction of the normal EAR counts as closed; the
blink threshold uses 0.72, the classical PERCLOS counts eyes that are 80 % closed, which is a much stricter level) and the
PERCLOS thresholds for ATTENTION and FATIGUED. The complete monitor is replayed over the cached measurements for every
setting. Reported: the false alarm rate (audible alarms and visual warnings per minute) in the YawDD videos of drivers without
sunglasses (normal driving, talking) and the time in which the PERCLOS rule alone sounds the alarm in the UTA-RLDD videos,
(A) with the calibration of the first 3 s of every video and (B) with the normal EAR of the participant's alert video, as a
saved driver profile would give it (the driver was rested when the profile was made). Needs the caches of
tools/build_series_cache.py and tools/perclos_uta.py.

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
from drowsiness.eye import EyeTracker  # noqa: E402
from drowsiness.monitor import DrowsinessMonitor  # noqa: E402
from drowsiness.paths import ROOT  # noqa: E402
from perclos_uta import CACHE as UTA_CACHE, own_normal_ear  # noqa: E402

RATIOS = (0.30, 0.40, 0.50, 0.72)
FATIGUE = {0.30: (0.02, 0.03, 0.04, 0.05, 0.07), 0.40: (0.03, 0.04, 0.05, 0.07, 0.10), 0.50: (0.05, 0.07, 0.10, 0.12, 0.15),
           0.72: (0.15, 0.20, 0.25)}
ATTENTION_FRACTION = (0.5, 0.75)        # the ATTENTION threshold as a fraction of the FATIGUED threshold


def replay(series, ratio, attention, fatigue, preset=None):
    """(alarm episodes, attention episodes, seconds in FATIGUED because of PERCLOS only, minutes)."""
    eyes = EyeTracker()
    if preset is not None:
        eyes.preset_normal_ear(preset)
    monitor = DrowsinessMonitor(eyes=eyes, perclos_ratio=ratio,
                                engine=DecisionEngine(perclos_attention=attention, perclos_fatigue=fatigue))
    perclos_fatigue_s = 0.0
    previous = None
    attention_episodes = 0
    last_state = None
    for t, ear, mar, pitch in zip(series["t_ms"], series["ear"], series["mar"], series["pitch"]):
        result = monitor.process_values(float(t), nan_to_none(ear), nan_to_none(mar), nan_to_none(pitch))
        if result.state == ATTENTION and last_state != ATTENTION:
            attention_episodes += 1
        last_state = result.state
        if result.state == FATIGUED and result.decision.reasons and all("PERCLOS" in r for r in result.decision.reasons) \
                and previous is not None:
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
    profile = {p: own_normal_ear(s) for p, state, s in uta if state == "alert"}
    print(f"{len(yawdd)} YawDD videos (no sunglasses), {len(uta)} UTA videos")

    rows = []
    print(f"{'closure':>7}{'attention':>10}{'fatigue':>8} | {'normal alarms/min':>18}{'attn/min':>9} | {'talking alarms/min':>19}{'attn/min':>9} | "
          f"{'UTA PERCLOS-alarm time (A) alert low drowsy':>46} | {'(B) alert low drowsy':>22}")
    for ratio in RATIOS:
        for fatigue in FATIGUE[ratio]:
            for fraction in ATTENTION_FRACTION:
                attention = round(fatigue * fraction, 3)
                agg = defaultdict(lambda: np.zeros(4))
                for v, s in yawdd:
                    if v.kind in ("normal", "talking"):
                        agg[v.kind] += replay(s, ratio, attention, fatigue)
                share = {"A": defaultdict(lambda: [0.0, 0.0]), "B": defaultdict(lambda: [0.0, 0.0])}
                for participant, state, s in uta:
                    for scenario, preset in (("A", None), ("B", profile.get(participant))):
                        _, _, sec, minutes = replay(s, ratio, attention, fatigue, preset)
                        share[scenario][state][0] += sec
                        share[scenario][state][1] += minutes * 60
                pct = {sc: {st: 100 * a / b for st, (a, b) in d.items()} for sc, d in share.items()}
                n, k = agg["normal"], agg["talking"]
                rows.append([ratio, attention, fatigue, n[0] / n[3], n[1] / n[3], k[0] / k[3], k[1] / k[3],
                             pct["A"].get("alert"), pct["A"].get("low_vigilant"), pct["A"].get("drowsy"),
                             pct["B"].get("alert"), pct["B"].get("low_vigilant"), pct["B"].get("drowsy")])
                r = rows[-1]
                print(f"{ratio:>7.2f}{attention:>10.3f}{fatigue:>8.3f} | {r[3]:>18.2f}{r[4]:>9.2f} | {r[5]:>19.2f}{r[6]:>9.2f} | "
                      f"{r[7]:>27.1f}%{r[8]:>5.1f}%{r[9]:>6.1f}% | {r[10]:>10.1f}%{r[11]:>5.1f}%{r[12]:>6.1f}%", flush=True)
    with open(args.csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["closure_ratio", "attention", "fatigue", "normal_alarms_per_min", "normal_attention_per_min",
                    "talking_alarms_per_min", "talking_attention_per_min", "uta_A_alert_pct", "uta_A_low_pct", "uta_A_drowsy_pct",
                    "uta_B_alert_pct", "uta_B_low_pct", "uta_B_drowsy_pct"])
        w.writerows(rows)
    print(f"CSV: {args.csv}")


if __name__ == "__main__":
    main()
