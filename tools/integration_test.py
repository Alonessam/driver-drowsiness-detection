"""Integration test of the complete application (work package 7).

Success criterion of the project plan: the application runs from start to end without errors on at least 10 videos of
different driver groups and on the camera input.

Two levels are tested on the same videos (12 YawDD videos that cover female / male drivers, no glasses / glasses /
sunglasses / beard or moustache, normal / talking / yawning, mirror and dashboard camera, and odd file names such as
"x.avi.avi" or "x .avi", plus 2 UTA-RLDD phone videos that have no image sharing permission):

1. core: the drive session behind the window (drowsiness/session.py) with the real face detector, every frame, while
   the options are switched during the drive (privacy, CLAHE, sunglasses on and off, recalibration, saving a driver
   profile). Checked: no exception, every frame processed, the picture has the frame size and is black around the face
   in privacy mode, the event log ends with the "end" row and holds every event, and the summary agrees with the monitor.
2. gui: the desktop application itself (gui.py) is started for each video, processes it without real-time pacing and
   closes; checked: exit code 0, no error, frames shown in the window, event log complete, privacy mode switched on by
   itself for videos without sharing permission.

With --camera N the desktop application is also started on the camera for --camera-seconds seconds, in privacy mode
(somebody should sit in front of it; without a person the test only shows that the camera input runs without errors).

Usage:
    python tools/integration_test.py [--skip-gui] [--camera 0 --camera-seconds 30]

Results: docs/integration_test.md and integration_test_results.csv. Logs and profiles of the test go to a temporary
folder; no image is saved.
"""
import argparse
import csv
import json
import random
import subprocess
import sys
import tempfile
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drowsiness.consent import image_sharing_permission  # noqa: E402
from drowsiness.dataset import list_videos  # noqa: E402
from drowsiness.paths import ROOT  # noqa: E402

UTA_DIR = ROOT.parent / "kaggle"
GROUPS = [  # (camera, gender, glasses, kind, extra condition on the file name)
    ("Mirror", "Female", "no_glasses", "normal", None),
    ("Mirror", "Female", "glasses", "talking", None),
    ("Mirror", "Female", "sunglasses", "yawning", None),
    ("Mirror", "Female", "no_glasses", "talking&yawning", None),
    ("Mirror", "Male", "no_glasses", "yawning", None),
    ("Mirror", "Male", "glasses", "normal", "plain"),
    ("Mirror", "Male", "sunglasses", "talking", None),
    ("Mirror", "Male", "glasses", "talking&yawning", None),
    ("Mirror", "Male", "glasses", "yawning", "moustache"),
    ("Dash", "Female", "glasses", "dash", ".avi.avi"),
    ("Dash", "Male", "no_glasses", "dash", " .avi"),
    ("Dash", "Male", "glasses", "dash", None),
]
UTA_VIDEOS = [("01", "10"), ("03", "0")]       # (participant, state): drowsy and alert


def pick_videos(seed=7):
    rng = random.Random(seed)
    videos = list_videos(cached_only=False)
    picked = []
    for camera, gender, glasses, kind, extra in GROUPS:
        group = [v for v in videos if v.camera == camera and v.participant[0] == gender and v.glasses == glasses
                 and v.kind == kind]
        if extra == "plain":
            group = [v for v in group if v.stem.split("-")[1].lower() == f"{gender}glasses".lower()]
        elif extra == "moustache":
            group = [v for v in group if "moustache" in v.stem.lower() or "beard" in v.stem.lower()]
        elif extra:
            group = [v for v in group if v.path.name.lower().endswith(extra)]
        if group:
            v = rng.choice(group)
            picked.append((str(v.path), f"YawDD {camera}, {gender.lower()}, {glasses.replace('_', ' ')}, {kind}"
                           + (f", file name '{v.path.name}'" if extra in (".avi.avi", " .avi") else "")
                           + (", moustache" if extra == "moustache" else "")))
    for participant, state in UTA_VIDEOS:
        found = sorted((UTA_DIR / participant).glob(f"{state}.*"))
        if found:
            label = "drowsy" if state == "10" else "alert"
            picked.append((str(found[0]), f"UTA-RLDD phone video, participant {participant}, {label} (no sharing permission)"))
    return picked


def short(path):
    p = Path(path)
    return f"{p.parent.name}/{p.name}" if p.parent.name.isdigit() else p.name


# ---------------------------------------------------------------------------------------------------- core level
def run_core(task):
    video, workdir = task
    import cv2
    import numpy as np

    from drowsiness.landmarks import FaceLandmarkDetector
    from drowsiness.session import DriveSession, border_width
    from drowsiness.source import VideoSource

    name = Path(video).stem.strip().replace(" ", "_").replace(".", "_")
    log_path = Path(workdir) / f"core_{name}.csv"
    row = {"video": short(video), "level": "core", "error": "", "checks_failed": ""}
    failed = []
    try:
        permission = image_sharing_permission(video)
        session = DriveSession(sound=False, log_path=log_path, profile_name="integration", profile_folder=workdir,
                               privacy=permission != "yes", sunglasses="sunglasses" in Path(video).name.lower())
        cap = cv2.VideoCapture(video)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        actions = {0.20: [("set_privacy", True)], 0.30: [("set_clahe", True)], 0.45: [("set_sunglasses", True)],
                   0.55: [("set_sunglasses", False)], 0.60: [("recalibrate",)], 0.80: [("save_profile",)],
                   0.85: [("set_clahe", False), ("set_privacy", permission != "yes")]}
        due = sorted((int(f * total), a) for f, acts in actions.items() for a in acts)
        start = time.perf_counter()
        processed = 0
        with VideoSource(video) as source, FaceLandmarkDetector() as detector:
            for i, timestamp_ms, frame in source.frames():
                while due and i >= due[0][0]:
                    name_, *args = due.pop(0)[1]
                    getattr(session, name_)(*args)
                picture, snap = session.step(frame, timestamp_ms, detector)
                processed += 1
                if picture.shape != frame.shape:
                    failed.append("picture size")
                b = border_width(frame.shape[1]) + 1          # the coloured state frame is allowed
                if snap.privacy and not snap.face_found and picture[b:-b, b:-b].any():
                    failed.append("privacy picture not black")
                if snap.state not in ("NORMAL", "ATTENTION", "FATIGUED"):
                    failed.append("unknown state")
        seconds = time.perf_counter() - start
        summary = session.finish()
        m = session.monitor
        rows = list(csv.reader(open(log_path, encoding="utf-8-sig")))
        if rows[0] != ["time_s", "event", "detail", "state"] or rows[-1][1] != "end":
            failed.append("log incomplete")
        if len(rows) - 2 != session.event_count:
            failed.append("log rows != events")
        if (summary.blinks, summary.yawns, summary.head_drops, summary.alarms) != (
                m.eyes.blink_count, m.yawns.yawn_count, m.head.drop_count, m.alarm_episodes):
            failed.append("summary != monitor")
        if processed == 0 or (total > 0 and abs(processed - total) > max(3, 0.02 * total)):
            failed.append(f"frames {processed} of {total}")
        row.update(frames=processed, frame_count=total, duration_s=round(summary.duration_s, 1),
                   face_percent=round(100 * (summary.face_rate or 0), 1), blinks=summary.blinks, yawns=summary.yawns,
                   head_drops=summary.head_drops, alarms=summary.alarms, attention=summary.attention_episodes,
                   fps=round(processed / seconds, 1), profile=session.profile.status)
    except Exception:  # recorded as a failure of this video
        row["error"] = traceback.format_exc(limit=3).strip().splitlines()[-1]
    row["checks_failed"] = "; ".join(sorted(set(failed)))
    row["ok"] = not row["error"] and not failed
    return row


# ---------------------------------------------------------------------------------------------------- gui level
def run_gui(video, workdir, extra_args=(), timeout_s=1800):
    name = Path(video).stem.strip().replace(" ", "_").replace(".", "_") if video else "camera"
    result_file = Path(workdir) / f"gui_{name}.json"
    log_dir = Path(workdir) / f"gui_{name}"
    log_dir.mkdir(exist_ok=True)
    cmd = [sys.executable, str(ROOT / "gui.py"), "--start", "--log-dir", str(log_dir), "--result-file", str(result_file),
           "--options", "mute", *extra_args]
    if video:
        cmd += ["--source", video, "--no-pacing"]
    row = {"video": short(video) if video else f"camera {extra_args[1]}", "level": "gui",
           "error": "", "checks_failed": ""}
    start = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, cwd=ROOT)
        row["exit_code"] = proc.returncode
        if proc.returncode != 0:
            row["error"] = (proc.stderr.strip().splitlines() or ["?"])[-1]
    except subprocess.TimeoutExpired:
        row["error"] = f"timeout after {timeout_s} s"
    failed = []
    if result_file.exists():
        result = json.loads(result_file.read_text(encoding="utf-8"))
        if result["error"]:
            row["error"] = result["error"]
        if result["shown_frames"] == 0:
            failed.append("nothing shown")
        logs = list(log_dir.glob("*.csv"))
        if len(logs) != 1 or list(csv.reader(open(logs[0], encoding="utf-8-sig")))[-1][1] != "end":
            failed.append("log incomplete")
        if video and image_sharing_permission(video) != "yes" and not result["privacy"]:
            failed.append("privacy not switched on")
        row.update(frames=result["frames"], shown_frames=result["shown_frames"],
                   face_percent=round(100 * (result["face_rate"] or 0), 1), blinks=result["blinks"],
                   yawns=result["yawns"], alarms=result["alarms"], privacy=result["privacy"],
                   sunglasses=result["sunglasses"])
    elif not row["error"]:
        row["error"] = "no result file"
    row["seconds"] = round(time.perf_counter() - start, 1)
    row["checks_failed"] = "; ".join(failed)
    row["ok"] = not row["error"] and not failed
    return row


# ---------------------------------------------------------------------------------------------------- report
def table(rows, columns):
    lines = ["| " + " | ".join(c for c, _ in columns) + " |", "|" + "---|" * len(columns)]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(k, "")) for _, k in columns) + " |")
    return "\n".join(lines)


def write_report(videos, core, gui, camera, path):
    described = {short(v): d for v, d in videos}
    for r in core + gui + camera:
        r["group"] = described.get(r["video"], "camera")
        r["result"] = "OK" if r["ok"] else f"FAIL: {r['error'] or r['checks_failed']}"
    parts = [
        "# Integration test (WP7)",
        "",
        f"Generated by `tools/integration_test.py` on {time.strftime('%Y-%m-%d %H:%M')}. Criterion of the project plan: the",
        "application runs from start to end without errors on at least 10 videos of different driver groups and on the",
        "camera input.",
        "",
        f"**Result:** core level {sum(r['ok'] for r in core)} of {len(core)} videos OK"
        + (f", desktop application {sum(r['ok'] for r in gui)} of {len(gui)} videos OK" if gui else "")
        + (f", camera: {'OK' if camera and camera[0]['ok'] else 'FAIL'}" if camera else ", camera: not run here")
        + ".",
        "",
        "## Videos",
        "",
        table([{"video": short(v), "group": d} for v, d in videos], [("Video", "video"), ("Driver group", "group")]),
        "",
        "## Core level: drive session with option changes",
        "",
        "Every frame goes through the real face detector and the complete monitor. During the drive privacy mode is",
        "switched on (20 %), CLAHE on (30 %), sunglasses mode on and off (45 % / 55 %), the driver recalibrates (60 %) and",
        "saves a profile (80 %), then CLAHE and privacy go back (85 %).",
        "",
        table(core, [("Video", "video"), ("Frames", "frames"), ("Face %", "face_percent"), ("Blinks", "blinks"),
                     ("Yawns", "yawns"), ("Head drops", "head_drops"), ("Alarms", "alarms"), ("fps", "fps"),
                     ("Profile", "profile"), ("Result", "result")]),
    ]
    if gui:
        parts += ["", "## Desktop application (gui.py)", "",
                  "The window is started for every video (alarm sound off, no real-time pacing) and closes at the end.",
                  "Without pacing the frames are processed faster than the window is redrawn, and the window always shows",
                  "the newest picture, so fewer frames are shown than processed (at real speed practically every frame is shown).",
                  "The face rates differ slightly from the core level because there CLAHE is switched on for part of the",
                  "drive, which changes the image the detector sees.", "",
                  table(gui, [("Video", "video"), ("Frames", "frames"), ("Shown in window", "shown_frames"),
                              ("Face %", "face_percent"), ("Privacy", "privacy"), ("Sunglasses", "sunglasses"),
                              ("Seconds", "seconds"), ("Result", "result")])]
    if camera:
        parts += ["", "## Camera", "", table(camera, [("Source", "video"), ("Frames", "frames"),
                                                      ("Shown in window", "shown_frames"), ("Face %", "face_percent"),
                                                      ("Blinks", "blinks"), ("Result", "result")])]
        parts += ["", "The camera ran in privacy mode; no image was saved."
                  + (" Nobody sat in front of the camera, so this run only shows that the camera input works without"
                     " errors; live face tracking was covered by the controlled tests." if not camera[0].get("face_percent")
                     else "")]
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-gui", action="store_true", help="only the core level")
    ap.add_argument("--camera", type=int, help="also run the desktop application on this camera")
    ap.add_argument("--camera-seconds", type=float, default=30.0)
    ap.add_argument("--report", type=Path, default=ROOT / "docs" / "integration_test.md")
    ap.add_argument("--csv", type=Path, default=ROOT / "integration_test_results.csv")
    args = ap.parse_args()

    videos = pick_videos()
    print(f"{len(videos)} videos", flush=True)
    for v, d in videos:
        print(f"  {short(v):<45} {d}")
    workdir = tempfile.mkdtemp(prefix="drowsiness_integration_")
    with Pool(args.workers) as pool:
        core = []
        for r in pool.imap_unordered(run_core, [(v, workdir) for v, _ in videos]):
            core.append(r)
            print(f"[core] {r['video']:<45} {'OK' if r['ok'] else 'FAIL ' + (r['error'] or r['checks_failed'])}", flush=True)
    order = [short(v) for v, _ in videos]
    core.sort(key=lambda r: order.index(r["video"]))
    gui = []
    if not args.skip_gui:
        for v, _ in videos:
            r = run_gui(v, workdir)
            gui.append(r)
            print(f"[gui]  {r['video']:<45} {'OK' if r['ok'] else 'FAIL ' + (r['error'] or r['checks_failed'])}"
                  f"  ({r['seconds']} s)", flush=True)
    camera = []
    if args.camera is not None:
        print(f"Camera {args.camera} for {args.camera_seconds:.0f} s: sit in front of it ...", flush=True)
        camera.append(run_gui(None, workdir, ("--camera", str(args.camera), "--stop-after", str(args.camera_seconds),
                                               "--options", "mute,privacy")))
        print(f"[camera] {'OK' if camera[0]['ok'] else 'FAIL ' + (camera[0]['error'] or camera[0]['checks_failed'])}")
    write_report(videos, core, gui, camera, args.report)
    with open(args.csv, "w", newline="", encoding="utf-8-sig") as f:
        rows = core + gui + camera
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    ok = all(r["ok"] for r in core + gui + camera)
    print(f"\n{'ALL OK' if ok else 'FAILURES'} | report {args.report} | csv {args.csv} | temp folder {workdir}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
