"""Compares the solvePnP head pitch of this project with the head pose that MediaPipe itself estimates (WP4 validation).

The Face Landmarker can output a facial transformation matrix (the pose of its canonical face model). It is a different
estimate than our solvePnP on six landmarks, so agreement on real videos is a useful check of the angle estimation
(there is no ground truth in YawDD; this is agreement between two estimators, not an absolute accuracy). For every video
the two pitch series are compared after removing their constant offsets (the generic 3D face model of solvePnP and the
canonical face of MediaPipe differ in the pose of a person who looks straight ahead): correlation, slope and the RMS
difference in degrees.

Usage:
    python tools/validate_head_pose.py [--videos 14] [--csv head_pose_validation.csv]
"""
import argparse
import csv
import random
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drowsiness.dataset import list_videos  # noqa: E402
from drowsiness.head import head_pose  # noqa: E402
from drowsiness.landmarks import to_pixels  # noqa: E402
from drowsiness.paths import MODEL_PATH, ROOT  # noqa: E402
from drowsiness.source import VideoSource  # noqa: E402


def matrix_pitch(matrix):
    """Pitch (degrees) of the rotation part of MediaPipe's 4x4 pose matrix (rotation about the x axis)."""
    r = np.asarray(matrix, dtype=np.float64)[:3, :3]
    r = r / np.linalg.norm(r[:, 0])           # the matrix contains a uniform scale
    return float(np.degrees(np.arctan2(r[2, 1], r[2, 2])))


def analyze(video, max_frames=900):
    vision = mp.tasks.vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=Path(MODEL_PATH).read_bytes()),
        running_mode=vision.RunningMode.VIDEO, num_faces=1, output_facial_transformation_matrixes=True)
    ours, theirs = [], []
    with vision.FaceLandmarker.create_from_options(options) as landmarker, VideoSource(str(video)) as source:
        last = -1
        for n, (_, ts, frame) in enumerate(source.frames()):
            if n >= max_frames:
                break
            ts_i = max(int(ts), last + 1)
            last = ts_i
            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_i)
            if not result.face_landmarks or not result.facial_transformation_matrixes:
                continue
            h, w = frame.shape[:2]
            landmarks = np.array([(p.x, p.y, p.z) for p in result.face_landmarks[0]], dtype=np.float32)
            pose = head_pose(to_pixels(landmarks, w, h), w, h)
            if pose is None:
                continue
            ours.append(pose[0])
            theirs.append(matrix_pitch(result.facial_transformation_matrixes[0]))
    return np.array(ours), np.array(theirs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--videos", type=int, default=14)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--csv", type=Path, default=ROOT / "head_pose_validation.csv")
    args = ap.parse_args()

    candidates = [v for v in list_videos(("Mirror", "Dash"), cached_only=False) if v.glasses != "sunglasses"]
    random.Random(args.seed).shuffle(candidates)
    chosen = candidates[:args.videos]
    rows = []
    print(f"{'video':<40}{'frames':>7}{'pitch range':>13}{'corr':>7}{'slope':>7}{'RMS diff':>10}")
    for v in chosen:
        a, b = analyze(v.path)
        if len(a) < 100:
            continue
        a0, b0 = a - np.median(a), b - np.median(b)
        corr = float(np.corrcoef(a0, b0)[0, 1])
        slope = float(np.polyfit(b0, a0, 1)[0])
        sign = 1.0 if corr >= 0 else -1.0                      # the sign convention of the two angles may differ
        rms = float(np.sqrt(np.mean((a0 - sign * b0) ** 2)))
        rng = float(np.percentile(a, 95) - np.percentile(a, 5))
        rows.append((v.key, len(a), rng, corr, slope, rms))
        print(f"{v.key[:39]:<40}{len(a):>7}{rng:>12.1f}°{corr:>7.2f}{slope:>7.2f}{rms:>9.1f}°", flush=True)
    moving = [r for r in rows if r[2] >= 8.0]
    print(f"\n{len(rows)} videos; {len(moving)} with a pitch range of at least 8 degrees (a still head gives no information):")
    if moving:
        print(f"  median correlation {np.median([r[3] for r in moving]):.2f}, median |slope| {np.median([abs(r[4]) for r in moving]):.2f}, "
              f"median RMS difference {np.median([r[5] for r in moving]):.1f} degrees")
    with open(args.csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["video", "frames", "pitch_range_deg", "correlation", "slope", "rms_difference_deg"])
        w.writerows(rows)
    print(f"CSV: {args.csv}")


if __name__ == "__main__":
    main()
