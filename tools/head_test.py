"""Controlled head drop test (work package 4: at least 90% of planned forward head drops over 20 degrees are caught).

The camera runs live; the program gives "NOD FORWARD" commands at random intervals. Sit with your head straight
for the 3 s calibration. At the HIGH beep nod your head forward (chin towards the chest) clearly more than 20 degrees
(the screen shows the current angle; aim for 30 or more) and HOLD it until the LOW beep (default 3.5 s), then sit up
straight again. For every trial it records whether the system reported the head drop. NO IMAGE IS SAVED; only numbers
(angles and the result table) are written.

When the head really falls forward the face detector usually loses the face for a few seconds. That is expected: a face that
disappears right after a quick forward movement counts as the head being down (see README). The result table therefore also
lists the frames without a face of every trial.

Usage:
    python tools/head_test.py [--trials 10] [--duration 3.5] [--show-video]

It runs in privacy mode by default (your face is not shown on screen, only the face mesh).
Keys: q or ESC = finish early

Other people can take the test too (ask for their permission first; only numbers are stored, use a code such as P2 instead of a
real name when asked for the participant). The results of all participants go to the same file.
"""
import argparse
import csv
import random
import sys
import threading
from datetime import datetime
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drowsiness.controlled import HeadTrials  # noqa: E402
from drowsiness.drawing import draw, draw_graph, fit_to_screen, put_info, put_warning  # noqa: E402
from drowsiness.head import HEAD_DROP, HeadTracker, head_pose  # noqa: E402
from drowsiness.landmarks import FaceLandmarkDetector, to_pixels  # noqa: E402
from drowsiness.paths import ROOT  # noqa: E402
from tools_common import append_results, ask, clean_participant  # noqa: E402
from drowsiness.source import VideoSource  # noqa: E402

WINDOW = "Controlled head drop test"
TARGET = 90.0


def beep(frequency, duration_ms=300):
    try:
        import winsound
        threading.Thread(target=winsound.Beep, args=(frequency, duration_ms), daemon=True).start()
    except ImportError:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--duration", type=float, default=3.5, help="length of the command, s (default 3.5)")
    ap.add_argument("--wait", type=float, nargs=2, default=(4.0, 7.0), metavar=("MIN", "MAX"))
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--participant", default=None,
                    help="name or code of the person (stored in the result file; use a code, e.g. P2, not a real name)")
    ap.add_argument("--show-video", action="store_true", help="show the real image instead of privacy mode")
    ap.add_argument("--output", type=Path, default=ROOT / "head_test_results.csv")
    ap.add_argument("--trace", type=Path, default=ROOT / "head_test_trace.csv",
                    help="numeric angle trace of the last run (no images)")
    args = ap.parse_args()
    participant = clean_participant(args.participant or ask("Participant name or code (Enter = developer): ", "developer"))

    head = HeadTracker()
    flow = HeadTrials(args.trials, args.duration, tuple(args.wait), drop_deg=head.drop_deg, rnd=random.Random())
    history, trace = [], []

    with VideoSource(args.camera) as source, FaceLandmarkDetector() as detector:
        for _, timestamp_ms, frame in source.frames():
            t = timestamp_ms / 1000.0
            landmarks = detector.detect(frame, timestamp_ms)
            pitch = None
            if landmarks is not None:
                height, width = frame.shape[:2]
                pose = head_pose(to_pixels(landmarks, width, height), width, height)
                pitch = None if pose is None else pose[0]
            events = head.update(timestamp_ms, pitch)
            drop_event = any(e.kind == HEAD_DROP for e in events)
            down_s = head.down_duration_s(timestamp_ms)
            history.append((t, head.deviation))
            cue = flow.update(t, head.is_calibrated, head.calibration_remaining_s(timestamp_ms), head.deviation,
                              drop_event, down_s, head.baseline)
            trace.append((round(t, 3), "" if pitch is None else round(pitch, 2),
                          "" if head.deviation is None else round(head.deviation, 2), flow.state, round(down_s, 2)))
            if cue == "start":
                beep(1320)       # HIGH beep: nod forward
            elif cue == "end":
                beep(660)        # LOW beep: head up
            elif cue == "result":
                r = flow.results[-1]
                peak = "-" if r.peak_deviation_deg is None else f"{r.peak_deviation_deg:.0f}"
                note = "" if r.caught or (r.peak_deviation_deg or 0) > head.drop_deg else "  (nod too small: under 20 deg)"
                print(f"Trial {r.trial}: {'caught' if r.caught else 'MISSED'} | largest forward angle {peak} deg | "
                      f"frames without face {r.frames_without_face} | longest down {r.longest_down_s:.1f} s{note}", flush=True)
            if flow.done_for(t):
                break

            output = fit_to_screen(draw(frame, landmarks, privacy=not args.show_video))
            caught_now = sum(1 for r in flow.results if r.caught)
            deviation = "-" if head.deviation is None else f"{head.deviation:+.0f}"
            put_info(output, [flow.message, f"Head forward angle: {deviation} deg (drop above {head.drop_deg:.0f} for 1 s)",
                              f"Caught: {caught_now}/{len(flow.results)}"])
            draw_graph(output, history[-400:], head.drop_deg, "Forward angle (deg, last 10 s)", 60.0, 10)
            if flow.state == "nod":
                put_warning(output, "NOD FORWARD AND HOLD")
            cv2.imshow(WINDOW, output)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    cv2.destroyAllWindows()

    with open(args.trace, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "pitch_deg", "forward_deviation_deg", "state", "down_s"])
        w.writerows(trace)

    results = flow.results
    if not results:
        print("No trial was completed.")
        return
    caught = sum(1 for r in results if r.caught)
    too_small = sum(1 for r in results if not r.caught and (r.peak_deviation_deg or 0) <= head.drop_deg)
    rate = 100.0 * caught / len(results)
    print(f"\nControlled head test: {caught}/{len(results)} head drops caught = {rate:.0f}% "
          f"(target >= {TARGET:.0f}%: {'MET' if rate >= TARGET else 'NOT MET'})")
    if too_small:
        print(f"{too_small} missed trial(s) had a nod of 20 degrees or less; they do not count as planned drops over 20 degrees.")
        valid = len(results) - too_small
        print(f"Caught among the valid trials: {caught}/{valid} = {100.0 * caught / valid:.0f}%" if valid else "")
    print(f"False head drop alarms outside commands: {flow.false_alarms}")
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    append_results(args.output,
                   ["date", "trial", "command_duration_s", "caught", "peak_forward_deg", "baseline_deg", "frames_without_face",
                    "longest_down_s", "participant"],
                   [[stamp, r.trial, args.duration, "yes" if r.caught else "no",
                     "" if r.peak_deviation_deg is None else round(r.peak_deviation_deg, 1), round(r.baseline_deg, 1),
                     r.frames_without_face, r.longest_down_s, participant] for r in results])
    print(f"Results appended: {args.output}\nAngle trace (numbers only): {args.trace}\nNo image was saved.")


if __name__ == "__main__":
    main()
