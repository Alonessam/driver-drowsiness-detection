"""Performance report (work package 5): precision, recall, F1, false alarm rate and speed in tables and charts.

Collects everything the evaluation tools measure and writes docs/performance_report.md and the figures in
docs/figures/. Needs the series cache (tools/build_series_cache.py), the YawDD+ labels (tools/yawddplus.py) and, for
the PERCLOS part, the result of tools/perclos_uta.py. Parts whose input is missing are skipped.

Usage:
    python tools/performance_report.py [--skip-fps]
"""
import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from drowsiness.dataset import list_videos, load_series, parse_video  # noqa: E402
from drowsiness.eye import BLINK, LONG_BLINK, EyeTracker  # noqa: E402
from drowsiness.eye_evaluation import match_events, read_labels  # noqa: E402
from drowsiness.evaluation import evaluate_yawn_video, nan_to_none, summarize  # noqa: E402
from drowsiness.metrics import percent, prf, wilson_interval  # noqa: E402
from drowsiness.mouth import YawnTracker  # noqa: E402
from drowsiness.paths import ROOT, resolve_video  # noqa: E402

DOCS = ROOT / "docs"
FIGURES = DOCS / "figures"
GROUP_NAMES = {"no_glasses": "No glasses", "glasses": "Glasses", "sunglasses": "Sunglasses"}
COLORS = {"precision": "#2a6fb0", "recall": "#d98a1c", "f1": "#3a8f4f"}


# ---------------------------------------------------------------- measurements
def blink_rows():
    """Per labeled blink video: (video info, labels, TP, FN, FP)."""
    rows = []
    for path in sorted((ROOT / "labels").glob("*.json")):
        video, labels = read_labels(path)
        info = parse_video(resolve_video(video))
        series = load_series(resolve_video(video))
        tracker = EyeTracker()
        for t, ear in zip(series["t_ms"], series["ear"]):
            tracker.update(float(t), nan_to_none(ear))
        events = [e for e in tracker.events if e.kind in (BLINK, LONG_BLINK)]
        valid = [t for t in labels if t >= (tracker.monitoring_start_ms or 0) / 1000.0]
        tp, fn, fp = match_events(valid, events, 0.25)
        rows.append((info, len(valid), tp, fn, fp))
    return rows


def own_yawn_rows():
    rows = []
    for path in sorted((ROOT / "labels" / "yawn").glob("*.json")):
        video, labels = read_labels(path, "yawn_times_s")
        info = parse_video(resolve_video(video))
        series = load_series(resolve_video(video))
        tracker = YawnTracker()
        for t, mar in zip(series["t_ms"], series["mar"]):
            tracker.update(float(t), nan_to_none(mar))
        tracker.finish()
        tp, fn, fp = match_events(labels, tracker.events, 0.5)
        rows.append((info, len(labels), tp, fn, fp))
    return rows


def totals(rows):
    tp, fn, fp = sum(r[2] for r in rows), sum(r[3] for r in rows), sum(r[4] for r in rows)
    return tp, fn, fp


def group_rows(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r[0].glasses].append(r)
    return groups


def yawn_plus_rows(camera, labels):
    out = []
    for info in list_videos((camera,)):
        label = labels.get(info.key.lower())
        if label is not None:
            out.append(evaluate_yawn_video(info, load_series(info.path), label, {}))
    return out


def alarm_stats():
    from evaluate_system import run_video

    stats = defaultdict(lambda: [0, 0.0, 0, 0])      # alarms, minutes, videos, videos with alarm
    for info in list_videos(("Mirror",)):
        alarms, _, minutes, _ = run_video(info)
        for key in ((info.kind, info.glasses),):
            s = stats[key]
            s[0] += alarms; s[1] += minutes; s[2] += 1; s[3] += alarms > 0
    return stats


def read_csv(path):
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def fps_benchmark():
    """Speed on one video: landmark detection only, and the complete pipeline (trackers, decision) without drawing."""
    from drowsiness.landmarks import FaceLandmarkDetector
    from drowsiness.monitor import DrowsinessMonitor
    from drowsiness.source import VideoSource

    video = next(v for v in list_videos(("Mirror",)) if v.kind == "normal" and v.glasses == "no_glasses")
    result = {}
    for name in ("detection only", "complete monitor"):
        monitor = DrowsinessMonitor() if name == "complete monitor" else None
        n = 0
        with VideoSource(str(video.path)) as source, FaceLandmarkDetector() as detector:
            start = time.perf_counter()
            for _, ts, frame in source.frames():
                landmarks = detector.detect(frame, ts)
                if monitor:
                    monitor.process(ts, landmarks, frame.shape[1], frame.shape[0])
                n += 1
                if n >= 400:
                    break
            result[name] = n / (time.perf_counter() - start)
    return result


# ---------------------------------------------------------------- charts
def bars(ax, labels, values_by_metric, title):
    x = np.arange(len(labels))
    width = 0.26
    for i, metric in enumerate(("precision", "recall", "f1")):
        vals = [100 * (v if v is not None else 0) for v in values_by_metric[metric]]
        ax.bar(x + (i - 1) * width, vals, width, label=metric.upper() if metric == "f1" else metric.capitalize(),
               color=COLORS[metric])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 105)
    ax.set_ylabel("%")
    ax.set_title(title, fontsize=10)
    ax.axhline(85, color="gray", linestyle="--", linewidth=0.8)
    ax.legend(fontsize=8, loc="lower right")


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=130)
    plt.close(fig)
    return f"figures/{name}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--skip-fps", action="store_true")
    args = ap.parse_args()

    from tools_common import load_yawn_labels

    md = ["# Performance report", "",
          "Generated by `tools/performance_report.py` from the cached measurements; the same tracker classes as the live "
          "application were used. Dashed lines in the charts mark the 85 % targets.", ""]

    # ---- blinks (own labels)
    blink = blink_rows()
    summary_for_chart = {"labels": [], "precision": [], "recall": [], "f1": []}
    if blink:
        tp, fn, fp = totals(blink)
        p, r, f = prf(tp, fp, fn)
        low, high = wilson_interval(tp, tp + fn)
        md += ["## Blinks (manual labels)", "",
               f"{len(blink)} videos, {tp + fn} labeled blinks. Detected {tp}, missed {fn}, false alarms {fp}.", "",
               f"| Group | Videos | Labels | TP | FN | FP | Precision | Recall | F1 |", "|---|---|---|---|---|---|---|---|---|"]
        for name, rows in sorted(group_rows(blink).items()):
            t = totals(rows)
            pp, rr, ff = prf(t[0], t[2], t[1])
            md.append(f"| {GROUP_NAMES[name]} | {len(rows)} | {sum(x[1] for x in rows)} | {t[0]} | {t[1]} | {t[2]} | "
                      f"{percent(pp)} | {percent(rr)} | {percent(ff)} |")
        md.append(f"| **All** | {len(blink)} | {tp + fn} | {tp} | {fn} | {fp} | {percent(p)} | {percent(r)} | {percent(f)} |")
        md += ["", f"Recall 95 % confidence interval (Wilson): {100 * low:.0f}-{100 * high:.0f} %. "
               "Sunglasses videos are not evaluated for blinks: the eyes are hidden and eye tracking is switched off.", ""]
        summary_for_chart["labels"].append("Blinks\n(manual labels)")
        for k, v in zip(("precision", "recall", "f1"), (p, r, f)):
            summary_for_chart[k].append(v)

    # ---- yawns (own labels)
    own = own_yawn_rows()
    if own:
        tp, fn, fp = totals(own)
        p, r, f = prf(tp, fp, fn)
        md += ["## Yawns (manual labels)", "",
               f"{len(own)} videos, {tp + fn} labeled yawns: detected {tp}, missed {fn}, extra detections {fp}; precision "
               f"{percent(p)}, recall {percent(r)}, F1 {percent(f)}. Very small sample.", ""]
        summary_for_chart["labels"].append("Yawns\n(manual labels)")
        for k, v in zip(("precision", "recall", "f1"), (p, r, f)):
            summary_for_chart[k].append(v)

    # ---- yawns against YawDD+
    try:
        yawn_labels = load_yawn_labels()
    except SystemExit:
        yawn_labels = {}
    if yawn_labels:
        md += ["## Yawns against the YawDD+ labels", "",
               "Reference: YawDD+ yawn segments of at least 1 s (tolerance 0.5 s); see `tools/evaluate_yawns_plus.py`.", "",
               "| Camera / group | Videos | Yawns | TP | FN | FP | Precision | Recall | F1 | False yawns per min |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        glasses_values = {}
        mirror_rows = []
        for camera in ("Mirror", "Dash"):
            rows = yawn_plus_rows(camera, yawn_labels)
            if not rows:
                continue
            s = summarize(rows)
            md.append(f"| **{camera} (all)** | {s['videos']} | {s['references']} | {s['tp']} | {s['fn']} | {s['fp']} | "
                      f"{percent(s['precision'])} | {percent(s['recall'])} | {percent(s['f1'])} | {s['fp_per_min']:.2f} |")
            summary_for_chart["labels"].append(f"Yawns {camera}\n(YawDD+)")
            for k in ("precision", "recall", "f1"):
                summary_for_chart[k].append(s[k])
            groups = defaultdict(list)
            for r in rows:
                groups[r.glasses].append(r)
            for name in ("no_glasses", "glasses", "sunglasses"):
                if name in groups:
                    g = summarize(groups[name])
                    md.append(f"| {camera}: {GROUP_NAMES[name]} | {g['videos']} | {g['references']} | {g['tp']} | {g['fn']} | "
                              f"{g['fp']} | {percent(g['precision'])} | {percent(g['recall'])} | {percent(g['f1'])} | "
                              f"{g['fp_per_min']:.2f} |")
                    if camera == "Mirror":
                        glasses_values[name] = g
            if camera == "Mirror":
                mirror_rows = rows
        if mirror_rows:
            kinds = defaultdict(list)
            for r in mirror_rows:
                kinds[r.kind].append(r)
            md += ["", "Mirror camera by class (in the talking and normal videos every detection is a false yawn):", "",
                   "| Class | Videos | Yawns | TP | FN | FP | False yawns per min |", "|---|---|---|---|---|---|---|"]
            for name in ("yawning", "talking&yawning", "talking", "normal"):
                if name in kinds:
                    g = summarize(kinds[name])
                    md.append(f"| {name} | {g['videos']} | {g['references']} | {g['tp']} | {g['fn']} | {g['fp']} | "
                              f"{g['fp_per_min']:.2f} |")
        md.append("")
        if glasses_values:
            fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
            names = [n for n in ("no_glasses", "glasses", "sunglasses") if n in glasses_values]
            bars(axes[0], [GROUP_NAMES[n] for n in names],
                 {k: [glasses_values[n][k] for n in names] for k in ("precision", "recall", "f1")},
                 "Yawn detection by glasses type (Mirror, YawDD+)")
            axes[1].bar([GROUP_NAMES[n] for n in names], [glasses_values[n]["fp_per_min"] for n in names], color="#b3453a")
            axes[1].set_title("False yawns per minute", fontsize=10)
            axes[1].set_ylabel("per minute")
            md += [f"![Yawn detection by glasses type]({save(fig, 'yawn_by_glasses.png')})", ""]

    if summary_for_chart["labels"]:
        fig, ax = plt.subplots(figsize=(8, 3.6))
        bars(ax, summary_for_chart["labels"], summary_for_chart, "Detection quality")
        md += [f"![Precision, recall and F1]({save(fig, 'precision_recall_f1.png')})", ""]

    # ---- false alarms of the complete system
    stats = alarm_stats()
    if stats:
        md += ["## False alarms of the complete system (audible alarm episodes per minute)", "",
               "| Class | Glasses | Videos | Minutes | Alarms | Per minute | Videos with an alarm |", "|---|---|---|---|---|---|---|"]
        for (kind, glasses), (alarms, minutes, n, with_alarm) in sorted(stats.items()):
            md.append(f"| {kind} | {GROUP_NAMES[glasses]} | {n} | {minutes:.1f} | {alarms} | {alarms / minutes:.2f} | {with_alarm} |")
        normal = [(a, m) for (k, g), (a, m, _, _) in stats.items() if k == "normal" and g != "sunglasses"]
        if normal:
            a, m = sum(x[0] for x in normal), sum(x[1] for x in normal)
            md += ["", f"Normal driving without sunglasses: {a} alarms in {m:.1f} min = **{a / m:.2f} per minute** (target: below 1)."]
        md.append("(In the yawning videos the drivers really yawn and often close their eyes, so alarms there are not false alarms.)")
        md.append("")
        fig, ax = plt.subplots(figsize=(8, 3.4))
        keys = sorted(stats)
        ax.bar([f"{k}\n{GROUP_NAMES[g]}" for k, g in keys], [stats[key][0] / stats[key][1] for key in keys], color="#7a5aa8")
        ax.axhline(1.0, color="red", linestyle="--", linewidth=0.8)
        ax.set_ylabel("alarms per minute")
        ax.set_title("Alarm episodes per minute (red line: target of 1 for normal driving)", fontsize=10)
        ax.tick_params(axis="x", labelsize=7)
        md += [f"![Alarms per minute]({save(fig, 'alarms_per_minute.png')})", ""]

    # ---- controlled tests (by participant)
    cr = read_csv(ROOT / "controlled_test_results.csv")
    hr = read_csv(ROOT / "head_test_results.csv")
    if cr or hr:
        md += ["## Controlled tests (live camera, no images stored)", "",
               "For every participant the latest run of each test is counted; earlier runs of the same participant are mentioned.", "",
               "| Test | Participant | Runs | Latest run: caught / trials | Rate |", "|---|---|---|---|---|"]
        totals_by_test = {}
        for title, rows in (("Long eye closure (3.5 s commands)", cr), ("Head drop over 20 degrees (3.5 s commands)", hr)):
            by_person = {}
            for r in rows:
                by_person.setdefault(r.get("participant") or "developer", {}).setdefault(r["date"], []).append(r)
            caught_all = trials_all = 0
            for person, runs in sorted(by_person.items()):
                latest = runs[max(runs)]
                caught = sum(x["caught"] == "yes" for x in latest)
                caught_all += caught
                trials_all += len(latest)
                md.append(f"| {title} | {person} | {len(runs)} | {caught} / {len(latest)} | {100 * caught / len(latest):.0f} % |")
            if trials_all:
                totals_by_test[title] = (caught_all, trials_all, len(by_person))
        md.append("")
        for title, (caught, trials, people) in totals_by_test.items():
            md.append(f"- {title}: {caught} of {trials} trials caught ({100 * caught / trials:.0f} %) over {people} participant(s).")
        if any(len(set(r.get("participant") or "developer" for r in rows)) < 2 for rows in (cr, hr) if rows):
            md.append("- Only one participant so far for at least one of the tests; results of other people can be added with the "
                      "`--participant` option (see README).")
        first_head = [r for r in hr if r["date"] == min(x["date"] for x in hr)] if hr else []
        if first_head and sum(r["caught"] == "yes" for r in first_head) / len(first_head) < 0.9 and len({r["date"] for r in hr}) > 1:
            md.append(f"- The first head drop run caught {sum(r['caught'] == 'yes' for r in first_head)} of {len(first_head)}: during a real forward nod the face "
                      "detector lost the face, so the angle rule alone saw nothing. The rule for a face that disappears right after a forward "
                      "movement was added and the test repeated.")
        md.append("")

    # ---- head angle check against a phone inclinometer
    ha = read_csv(ROOT / "head_angle_check.csv")
    if ha:
        md += ["## Head angle against a phone inclinometer", ""]
        for person in sorted({r["participant"] for r in ha}):
            rows = [r for r in ha if r["participant"] == person]
            latest = [r for r in rows if r["date"] == max(x["date"] for x in rows)]
            pts = [r for r in latest if abs(float(r["true_deg"])) > 1e-9]
            if len(pts) >= 3:
                t = np.array([float(r["true_deg"]) for r in pts])
                ours_a = float(np.sum(t * np.array([float(r["ours_deg"]) for r in pts])) / np.sum(t * t))
                mp_a = float(np.sum(t * np.array([float(r["mediapipe_deg"]) for r in pts])) / np.sum(t * t))
                md.append(f"- {person}: {len(pts)} points up to {t.max():.0f} degrees: our angle = {ours_a:.2f} x the true angle, "
                          f"MediaPipe's = {mp_a:.2f} x.")
        md.append("")

    # ---- PERCLOS on UTA-RLDD
    uta = read_csv(ROOT / "uta_perclos.csv")
    if uta:
        md += ["## PERCLOS on UTA-RLDD", "",
               "Mean PERCLOS (60 s window) per video. A = calibrated on the first 3 s of the same video, "
               "B = threshold taken from the participant's alert video.", "",
               "| Participant | State | PERCLOS A | PERCLOS B | Alarms | Long closures | Head drops | Yawns |", "|---|---|---|---|---|---|---|---|"]
        for r in uta:
            def pc(v):
                return "-" if v in ("", None) else f"{100 * float(v):.1f} %"
            md.append(f"| {r['participant']} | {r['state']} | {pc(r['perclos_own_mean'])} | {pc(r['perclos_alert_threshold_mean'])} | "
                      f"{r['alarms']} | {r['long_closures']} | {r['head_drops']} | {r['yawns']} |")
        md.append("")
        participants = sorted({r["participant"] for r in uta})
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
        for ax, key, title in ((axes[0], "perclos_own_mean", "A: calibrated on the video's first 3 s"),
                               (axes[1], "perclos_alert_threshold_mean", "B: threshold of the alert video")):
            for i, (state, color) in enumerate((("alert", "#3a8f4f"), ("low_vigilant", "#d98a1c"), ("drowsy", "#b3453a"))):
                vals = []
                for p in participants:
                    row = next((r for r in uta if r["participant"] == p and r["state"] == state), None)
                    vals.append(100 * float(row[key]) if row and row[key] not in ("", None) else 0)
                ax.bar(np.arange(len(participants)) + (i - 1) * 0.27, vals, 0.27, label=state.replace("_", " "), color=color)
            ax.set_xticks(range(len(participants)))
            ax.set_xticklabels(participants)
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("participant")
            ax.axhline(15, color="gray", linestyle="--", linewidth=0.8)
        axes[0].set_ylabel("mean PERCLOS (%)")
        axes[0].legend(fontsize=8)
        md += [f"![PERCLOS on UTA-RLDD]({save(fig, 'perclos_uta.png')})", ""]

    # ---- head pose validation
    hv = read_csv(ROOT / "head_pose_validation.csv")
    if hv:
        moving = [r for r in hv if float(r["pitch_range_deg"]) >= 8.0]
        if moving:
            md += ["## Head pose validation", "",
                   f"solvePnP pitch against MediaPipe's own head pose on {len(hv)} videos (`tools/validate_head_pose.py`); in the "
                   f"{len(moving)} videos with at least 8 degrees of head movement: median correlation "
                   f"{float(np.median([float(r['correlation']) for r in moving])):.2f}, median slope "
                   f"{float(np.median([abs(float(r['slope'])) for r in moving])):.2f} (our pitch changes about that fraction of MediaPipe's), "
                   f"median RMS difference {float(np.median([float(r['rms_difference_deg']) for r in moving])):.1f} degrees.", ""]

    # ---- threshold searches
    yt = read_csv(ROOT / "yawn_tuning.csv")
    if yt:
        def f(row):
            return float(row["F1"] or 0)
        ok = sorted((r for r in yt if int(r["talking_max_false_yawns"]) <= 1), key=f, reverse=True)[:5]
        md += ["## Threshold search for the yawn rule", "",
               "420 rules scored by F1 against YawDD+ on the 320 mirror videos (`tools/tune_yawn.py`). The five best rules that "
               "allow at most 1 false yawn in every talking video (the last column is the most false yawns in one talking video "
               "for the rule):", "",
               "| Open | Peak | Minimum duration (s) | Gap (s) | Precision | Recall | F1 | Talking max |", "|---|---|---|---|---|---|---|---|"]
        for r in ok:
            md.append(f"| {r['open']} | {r['peak']} | {r['min_duration_s']} | {r['gap_s']} | {percent(float(r['precision']))} | "
                      f"{percent(float(r['recall']))} | {percent(f(r))} | {r['talking_max_false_yawns']} |")
        md += ["", "The first row is the rule used by the application. The cross-validated F1 over participants is printed by the tool "
               "(about 90 %).", ""]
    pt = read_csv(ROOT / "perclos_tuning.csv")
    if pt:
        md += ["## Search for the PERCLOS settings", "",
               "The complete system replayed with other PERCLOS settings (`tools/tune_perclos.py`): the closure level (EAR below this "
               "fraction of the normal EAR counts as closed; the blink threshold uses 0.72, the classical PERCLOS P80 is much stricter), "
               "and the PERCLOS thresholds. Columns: alarms per minute in the YawDD videos of drivers without sunglasses, and the share of "
               "the time in which the PERCLOS rule alone sounds the alarm in the UTA-RLDD videos, (A) calibrated on the first 3 s of each "
               "video, (B) with the normal EAR of the participant's alert video, as a saved driver profile would give it. "
               "Only the rows in which ATTENTION is 75 % of FATIGUED are listed.", "",
               "| Closure level | ATTENTION above | FATIGUED above | Normal: alarms/min | Talking: alarms/min | UTA alert (A) | UTA drowsy (A) | UTA drowsy (B) |",
               "|---|---|---|---|---|---|---|---|"]
        for r in pt:
            if abs(float(r["attention"]) / float(r["fatigue"]) - 0.75) > 0.02:
                continue
            md.append(f"| {r['closure_ratio']} | {float(r['attention']) * 100:.1f} % | {float(r['fatigue']) * 100:.0f} % | "
                      f"{float(r['normal_alarms_per_min']):.2f} | {float(r['talking_alarms_per_min']):.2f} | {float(r['uta_A_alert_pct']):.1f} % | "
                      f"{float(r['uta_A_drowsy_pct']):.1f} % | {float(r['uta_B_drowsy_pct']):.1f} % |")
        md += ["", "A stricter closure level raises the ratio of drowsy to alert PERCLOS, but the false alarms of talking drivers rise in the "
               "same proportion: at the same talking false alarm rate (about 0.65 per minute) the blink level 0.72 with the thresholds 15 % / 20 % "
               "keeps the alarm sounding for the longest time in the drowsy videos, so it stayed. The saved profile (B) raises that time "
               "from 9.1 % to 14.1 % at the same thresholds, with no alarm time in the alert videos.", ""]

    # ---- speed
    if not args.skip_fps:
        fps = fps_benchmark()
        md += ["## Speed (CPU only)", "", "| Pipeline | Frames per second |", "|---|---|"]
        md += [f"| {name} | {value:.0f} |" for name, value in fps.items()]
        md += ["", "Target: at least 15 frames per second. These numbers come from the first 400 frames of one video including the "
               "start-up of the model; `measure_detection.py` over all 349 YawDD videos gave about 84 frames per second for the "
               "detection alone.", ""]

    DOCS.mkdir(exist_ok=True)
    (DOCS / "performance_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Written: {DOCS / 'performance_report.md'} and {len(list(FIGURES.glob('*.png')))} figures in {FIGURES}")


if __name__ == "__main__":
    main()
