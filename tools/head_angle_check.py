"""Checks the head angle against a real angle read from a phone's inclinometer (work package 4 validation).

Our solvePnP pitch changes only about 0.6 times as much as the pitch MediaPipe estimates itself (tools/validate_head_pose.py), and
neither is known to be right: a reference that is not derived from the image is needed. This tool gives it with a phone.

How to do it (about 5 minutes, nothing is saved but numbers):
  1. Open the inclinometer / level / measure app of your phone (iPhone: Measure, level tab; Android: any "inclinometer" app).
  2. Hold the phone flat against the side of your head (screen outwards, long edge along the line of the face) so that the angle
     it shows follows the angle of your head. Read it as the angle from the upright position, forward nod positive.
  3. Sit in front of the camera with the head straight and press SPACE: this is the zero point (true angle 0).
  4. Nod forward to about 10, 20, 30 and 40 degrees. Hold still at each one, read the phone, press SPACE, and type the angle
     you read into the console window. Press Q when you have at least 4 points.
The tool then fits our angle and MediaPipe's angle against the true angle and prints the scale factor that would make
our angle correct.

Usage:
    python tools/head_angle_check.py [--participant NAME] [--camera 0] [--source video.avi]
(--source is only for testing the tool with a video file.)
"""
import argparse
import csv
import sys
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from drowsiness.drawing import draw, draw_text, fit_to_screen  # noqa: E402
from drowsiness.head import head_pose, matrix_pitch  # noqa: E402
from drowsiness.landmarks import FaceLandmarkDetector, to_pixels  # noqa: E402
from drowsiness.paths import ROOT  # noqa: E402
from drowsiness.source import VideoSource  # noqa: E402
from tools_common import ask  # noqa: E402

WINDOW = "Head angle check"
WINDOW_S = 1.0
MIN_SAMPLES = 10


def fit_scale(true_angles, measured):
    """Least-squares scale a in measured = a * true (through the zero point) and the RMS error of measured / a against the truth."""
    t = np.asarray(true_angles, dtype=float)
    m = np.asarray(measured, dtype=float)
    a = float(np.sum(t * m) / np.sum(t * t))
    rms = float(np.sqrt(np.mean((m / a - t) ** 2)))
    return a, rms


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--participant", default=None, help="name or code of the person (stored in the result file)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--source", default=None, help="video file instead of the camera (for testing the tool)")
    ap.add_argument("--output", type=Path, default=ROOT / "head_angle_check.csv")
    args = ap.parse_args()
    participant = args.participant or ask("Participant name or code (Enter = developer): ", "developer")

    ours, theirs = deque(), deque()          # (time_s, pitch) of the last second
    captures = []                            # (true, ours, mediapipe), relative to the zero capture
    zero = None
    with VideoSource(args.source if args.source else args.camera) as source, FaceLandmarkDetector(output_pose_matrix=True) as detector:
        for _, timestamp_ms, frame in source.frames():
            t = timestamp_ms / 1000.0
            landmarks = detector.detect(frame, timestamp_ms)
            if landmarks is not None and detector.last_pose_matrix is not None:
                h, w = frame.shape[:2]
                pose = head_pose(to_pixels(landmarks, w, h), w, h)
                if pose is not None:
                    ours.append((t, pose[0]))
                    theirs.append((t, matrix_pitch(detector.last_pose_matrix)))
            for series in (ours, theirs):
                while series and t - series[0][0] > WINDOW_S:
                    series.popleft()
            current = (None, None) if len(ours) < MIN_SAMPLES else (float(np.median([v for _, v in ours])), float(np.median([v for _, v in theirs])))

            output = fit_to_screen(draw(frame, landmarks, privacy=True))
            lines = ["SPACE = capture, Q = finish (zero point first: head straight)"]
            if zero is None:
                lines.append("Step 1: head straight, press SPACE (true angle 0)")
            else:
                lines.append(f"Captured points: {len(captures)} (the zero point included); nod to the next angle and press SPACE")
            if current[0] is not None:
                base = zero or (0.0, 0.0)
                lines.append(f"our pitch: {current[0] - base[0]:+.1f} deg    MediaPipe pitch: {current[1] - base[1]:+.1f} deg")
            for i, line in enumerate(lines):
                draw_text(output, line, (10, 24 + 24 * i))
            cv2.imshow(WINDOW, output)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                if current[0] is None:
                    print("No face / not enough frames yet, try again.")
                elif zero is None:
                    zero = current
                    captures.append((0.0, 0.0, 0.0))
                    print("Zero point captured.")
                else:
                    answer = ask("True angle from the phone (degrees, forward positive; Enter = cancel): ")
                    try:
                        true = float(answer.replace(",", "."))
                    except ValueError:
                        print("Cancelled.")
                        continue
                    captures.append((true, current[0] - zero[0], current[1] - zero[1]))
                    print(f"Point {len(captures) - 1}: true {true:+.0f}, ours {captures[-1][1]:+.1f}, MediaPipe {captures[-1][2]:+.1f}")
    cv2.destroyAllWindows()

    points = [c for c in captures if abs(c[0]) > 1e-9]
    if len(points) < 3:
        print("Fewer than 3 points besides the zero point: nothing to fit.")
        return
    true = [c[0] for c in points]
    a_ours, rms_ours = fit_scale(true, [c[1] for c in points])
    a_mp, rms_mp = fit_scale(true, [c[2] for c in points])
    print(f"\n{len(points)} points besides the zero point")
    print(f"{'true':>6}{'ours':>8}{'MediaPipe':>11}")
    for c in points:
        print(f"{c[0]:>+6.0f}{c[1]:>+8.1f}{c[2]:>+11.1f}")
    print(f"\nOur angle     = {a_ours:.2f} x the true angle (RMS error after correcting the scale: {rms_ours:.1f} deg)")
    print(f"MediaPipe     = {a_mp:.2f} x the true angle (RMS error after correcting the scale: {rms_mp:.1f} deg)")
    if a_ours > 0:
        print(f"Factor that would make our angle correct: x {1 / a_ours:.2f}   (our 20 degree threshold would be {20 * 1 / a_ours:.0f} true degrees)")
    if len(points) < 4 or max(abs(t) for t in true) < 25 or rms_ours > 5:
        print("Note: fewer than 4 points, no point above 25 degrees or a large RMS error makes this factor unreliable; repeat with more points.")
    is_new = not args.output.exists()
    with open(args.output, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if is_new:
            w.writerow(["date", "participant", "true_deg", "ours_deg", "mediapipe_deg"])
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for c in captures:
            w.writerow([stamp, participant, c[0], round(c[1], 2), round(c[2], 2)])
    print(f"Points saved: {args.output} (numbers only; no image was saved)")


if __name__ == "__main__":
    main()
