"""YawDD+ reference labels: download, convert to yawn segments, summary.

YawDD+ (Mujtaba, Radchenko, Masana, Prodan, "YawDD+: Frame-level Annotations for Accurate Yawn Prediction",
arXiv:2512.11446, 2025) gives a per-frame yawn / no-yawn label for the YawDD videos. The authors publish it at
https://opensource.silicon-austria.com/mujtabaa/yawdd under the same non-commercial, research-only terms as YawDD.
The data is therefore NOT part of this repository: download it yourself with this tool.

Usage:
    python tools/yawddplus.py download      # fetches dataset.zip (about 76 MB) into data/yawddplus/
    python tools/yawddplus.py convert       # reads the zip, writes data/yawddplus/segments.json
    python tools/yawddplus.py summary       # number of videos / yawn segments per class

The zip holds one folder per video (Mirror/<video name>/labels/) with one text file per frame. The first number
in a file is the class (1 = yawn, 0 = no yawn; talking, singing and normal driving are all 0). The class in the
FILE NAME is not reliable, so only the content is used. Frame i is at time i / fps (30 fps in YawDD).
"""
import argparse
import json
import re
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drowsiness.paths import ROOT  # noqa: E402

URL = "https://opensource.silicon-austria.com/mujtabaa/yawdd/-/raw/main/dataset.zip"
FOLDER = ROOT / "data" / "yawddplus"
ZIP_PATH = FOLDER / "dataset.zip"
SEGMENTS_PATH = FOLDER / "segments.json"
FPS = 30.0
MERGE_GAP_FRAMES = 3      # annotation gaps of up to this many frames inside one yawn are bridged


def download():
    FOLDER.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL}\n-> {ZIP_PATH}", flush=True)
    urllib.request.urlretrieve(URL, ZIP_PATH)
    print(f"done ({ZIP_PATH.stat().st_size / 1e6:.1f} MB)")


def segments_from_frames(yawn_frames, fps=FPS, gap=MERGE_GAP_FRAMES):
    """Sorted frame indices of yawn frames -> [[start_s, end_s], ...] (end = the end of the last frame)."""
    segments = []
    for frame in sorted(yawn_frames):
        if segments and frame - segments[-1][1] <= gap + 1:
            segments[-1][1] = frame
        else:
            segments.append([frame, frame])
    return [[round(a / fps, 3), round((b + 1) / fps, 3)] for a, b in segments]


def convert():
    if not ZIP_PATH.exists():
        raise SystemExit(f"{ZIP_PATH} not found. Run: python tools/yawddplus.py download")
    pattern = re.compile(r"^(Mirror|Dash)/([^/]+)/labels/(\d+)_[01]\.txt$")
    frames = defaultdict(int)
    yawn = defaultdict(list)
    with zipfile.ZipFile(ZIP_PATH) as z:
        for name in z.namelist():
            m = pattern.match(name)
            if not m:
                continue
            key = (m.group(1), m.group(2))
            frame = int(m.group(3))
            frames[key] += 1
            if z.read(name).split()[:1] == [b"1"]:
                yawn[key].append(frame)
    out = {}
    for key in sorted(frames):
        camera, video = key
        out[f"{camera}/{video}"] = {"frames": frames[key], "yawn_frames": len(yawn[key]), "fps": FPS,
                                    "segments": segments_from_frames(yawn[key])}
    SEGMENTS_PATH.write_text(json.dumps(out, indent=0), encoding="utf-8")
    print(f"{len(out)} videos written to {SEGMENTS_PATH}")


def load_segments():
    """{ 'Mirror/<video name>': {'frames', 'yawn_frames', 'fps', 'segments': [[start_s, end_s], ...]} }"""
    if not SEGMENTS_PATH.exists():
        raise SystemExit(f"{SEGMENTS_PATH} not found. Run: python tools/yawddplus.py download, then convert")
    return json.loads(SEGMENTS_PATH.read_text(encoding="utf-8"))


def summary():
    data = load_segments()
    by_class = defaultdict(lambda: [0, 0, 0])
    for key, v in data.items():
        camera = key.split("/")[0]
        kind = key.rsplit("-", 1)[-1].lower() if camera == "Mirror" else "dash"
        by_class[(camera, kind)][0] += 1
        by_class[(camera, kind)][1] += len(v["segments"])
        by_class[(camera, kind)][2] += v["yawn_frames"]
    print(f"{'camera':<8}{'class':<18}{'videos':>7}{'yawn segments':>15}{'yawn frames':>13}")
    for (camera, kind), (n, s, f) in sorted(by_class.items()):
        print(f"{camera:<8}{kind:<18}{n:>7}{s:>15}{f:>13}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("command", choices=["download", "convert", "summary"])
    args = ap.parse_args()
    {"download": download, "convert": convert, "summary": summary}[args.command]()


if __name__ == "__main__":
    main()
