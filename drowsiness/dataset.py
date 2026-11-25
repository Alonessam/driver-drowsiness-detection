"""The YawDD videos: file name parsing and access to the cached per-frame measurements (see tools/build_series_cache.py)."""
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .paths import ROOT, YAWDD_DIR

CACHE_DIR = ROOT / "data" / "cache" / "series"
KINDS = ("normal", "talking", "yawning", "talking&yawning", "dash")
# a few participants have extra words after the glasses type, e.g. "8-MaleGlassesBeard-Normal"
_NAME = re.compile(r"^(\d+)-(Male|Female)(NoGlasses|SunGlasses|Glasses)[A-Za-z]*(?:-(.+))?$", re.IGNORECASE)


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    camera: str          # Mirror (rear-view mirror camera) or Dash (dashboard camera)
    stem: str
    participant: tuple   # (gender, number); the number is only unique within the gender
    glasses: str         # no_glasses, glasses or sunglasses
    kind: str            # normal, talking, yawning, talking&yawning (Mirror) or dash (all behaviours in one video)

    @property
    def key(self):
        """Key used by the YawDD+ labels: 'Mirror/<video name without extension>'."""
        return f"{self.camera}/{self.stem}"


def cache_path(video):
    relative = Path(video).resolve().relative_to(Path(YAWDD_DIR).resolve()).as_posix().replace("/", "__")
    return CACHE_DIR / (relative + ".npz")


def load_series(video):
    """Cached measurements of a video: dict with t_ms, ear, mar, pitch, yaw, roll (NaN = no face) and fps."""
    z = np.load(cache_path(video))
    return {k: (float(z[k]) if k == "fps" else z[k]) for k in z.files}


def parse_video(path):
    """VideoInfo from a YawDD video path, or None if the name does not follow the YawDD pattern."""
    path = Path(path)
    stem = path.name
    while stem.lower().endswith(".avi"):          # a few files are named "x.avi.avi" or "x .avi"
        stem = stem[:-4]
    stem = stem.strip()
    m = _NAME.match(stem)
    if not m:
        return None
    parts = [p.lower() for p in path.parts]
    camera = "Dash" if "dash" in parts else "Mirror"
    number, gender, glasses, action = int(m[1]), m[2].capitalize(), m[3].lower(), m[4]
    glasses = {"noglasses": "no_glasses", "sunglasses": "sunglasses", "glasses": "glasses"}[glasses]
    kind = "dash" if camera == "Dash" else (action or "normal").lower()
    return VideoInfo(path, camera, stem, (gender, number), glasses, kind)


def list_videos(cameras=("Mirror", "Dash"), cached_only=True):
    """All YawDD videos of the given cameras (only those with a cache file by default), sorted by key."""
    videos = []
    for camera in cameras:
        for path in sorted((YAWDD_DIR / camera).rglob("*.avi")):
            info = parse_video(path)
            if info and (not cached_only or cache_path(path).exists()):
                videos.append(info)
    return sorted(videos, key=lambda v: v.key)
