"""Extracts the per-frame measurements (EAR, MAR, head angles) of the YawDD videos into a local cache.

The landmark detection is by far the slowest part. The detectors and the decision logic work on these measurements
only, so with the cache every evaluation (threshold search, hold-out tests, false alarm rates) runs in seconds and
uses exactly the same code as the live application. The cache holds numbers only, no images.

Usage:
    python tools/build_series_cache.py [--workers 8] [--cameras Mirror Dash] [--limit N]

The cache is written to data/cache/series/ (ignored by git) and can be deleted at any time; delete it after changing the
landmark model or the EAR / MAR / head pose formulas.
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drowsiness.paths import ROOT, YAWDD_DIR  # noqa: E402

CACHE_DIR = ROOT / "data" / "cache" / "series"


def cache_path(video):
    relative = Path(video).resolve().relative_to(Path(YAWDD_DIR).resolve()).as_posix().replace("/", "__")
    return CACHE_DIR / (relative + ".npz")


def extract(video):
    """Returns the cache file of one video, creating it if necessary."""
    out = cache_path(video)
    if out.exists():
        return str(out), "cached"
    from drowsiness.eye import mean_ear
    from drowsiness.head import head_pose
    from drowsiness.landmarks import FaceLandmarkDetector, to_pixels
    from drowsiness.mouth import mouth_mar
    from drowsiness.source import VideoSource

    rows = []
    with VideoSource(str(video)) as source, FaceLandmarkDetector() as detector:
        fps = source.fps
        for _, timestamp_ms, frame in source.frames():
            landmarks = detector.detect(frame, timestamp_ms)
            if landmarks is None:
                rows.append((timestamp_ms, np.nan, np.nan, np.nan, np.nan, np.nan))
                continue
            height, width = frame.shape[:2]
            points = to_pixels(landmarks, width, height)
            pose = head_pose(points, width, height) or (np.nan, np.nan, np.nan)
            rows.append((timestamp_ms, mean_ear(points), mouth_mar(points), *pose))
    data = np.array(rows, dtype=np.float32)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, t_ms=data[:, 0].astype(np.float64), ear=data[:, 1], mar=data[:, 2], pitch=data[:, 3],
                        yaw=data[:, 4], roll=data[:, 5], fps=np.float64(fps))
    tmp.replace(out)
    return str(out), f"{len(data)} frames"


def load_series(video):
    """Loads the cached measurements of a video: dict with t_ms, ear, mar, pitch, yaw, roll (NaN = no face), fps."""
    z = np.load(cache_path(video))
    return {k: (float(z[k]) if k == "fps" else z[k]) for k in z.files}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cameras", nargs="+", default=["Mirror", "Dash"], choices=["Mirror", "Dash"])
    ap.add_argument("--limit", type=int, default=0, help="only the first N videos (0 = all)")
    args = ap.parse_args()

    videos = sorted(p for camera in args.cameras for p in (YAWDD_DIR / camera).rglob("*.avi"))
    if args.limit:
        videos = videos[:args.limit]
    print(f"{len(videos)} videos, cache folder {CACHE_DIR}", flush=True)
    start = time.time()
    with Pool(args.workers) as pool:
        for i, (out, status) in enumerate(pool.imap_unordered(extract, videos), 1):
            print(f"[{i}/{len(videos)}] {Path(out).name}: {status}  ({time.time() - start:.0f} s)", flush=True)
    print("done")


if __name__ == "__main__":
    main()
