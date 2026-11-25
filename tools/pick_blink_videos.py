"""Picks additional blink test videos with a fixed, documented rule (so the choice cannot be cherry-picked).

Rule: YawDD Mirror "Normal" videos with image sharing permission "yes", no sunglasses, a face found in at least 95 % of the
frames and a length of at least 20 s, that are not in the list yet. Candidates are shuffled with a fixed seed (default 2026)
and taken in that order until there are the wanted numbers without glasses and with glasses. The videos are appended to
labels/test_videos.txt (the blink labeling list). They are NOT used for choosing any threshold: label them, then evaluate
(`eye_tests.bat` option 3) to test the blink detector on videos it has never been tuned on.

Usage: python tools/pick_blink_videos.py [--no-glasses 5] [--glasses 5] [--seed 2026]
Needs the series cache (tools/build_series_cache.py) and yawdd_sharing_permission.csv (tools/yawdd_permission_list.py).
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drowsiness.consent import image_sharing_permission  # noqa: E402
from drowsiness.dataset import list_videos, load_series  # noqa: E402
from drowsiness.paths import ROOT, YAWDD_DIR  # noqa: E402

MIN_FACE_RATE = 0.95
MIN_SECONDS = 20.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--no-glasses", type=int, default=5)
    ap.add_argument("--glasses", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--list", type=Path, default=ROOT / "labels" / "test_videos.txt")
    args = ap.parse_args()

    existing = [line.strip() for line in args.list.read_text(encoding="utf-8").splitlines() if line.strip()]
    candidates = [v for v in list_videos(("Mirror",))
                  if v.kind == "normal" and v.glasses in ("no_glasses", "glasses")
                  and image_sharing_permission(v.path) == "yes"
                  and v.path.relative_to(YAWDD_DIR).as_posix() not in existing]
    random.Random(args.seed).shuffle(candidates)
    wanted = {"no_glasses": args.no_glasses, "glasses": args.glasses}
    chosen = []
    for v in candidates:
        if wanted[v.glasses] <= 0:
            continue
        s = load_series(v.path)
        face_rate = float(np.mean(~np.isnan(s["ear"])))
        seconds = float(s["t_ms"][-1]) / 1000.0
        ok = face_rate >= MIN_FACE_RATE and seconds >= MIN_SECONDS
        print(f"{v.path.name}: face in {100 * face_rate:.1f}% of frames, {seconds:.0f} s -> {'accepted' if ok else 'rejected'}")
        if ok:
            chosen.append(v.path.relative_to(YAWDD_DIR).as_posix())
            wanted[v.glasses] -= 1
        if all(n <= 0 for n in wanted.values()):
            break
    with open(args.list, "a", encoding="utf-8") as f:
        f.write("\n".join(chosen) + "\n")
    print(f"\n{len(chosen)} videos appended to {args.list}")


if __name__ == "__main__":
    main()
