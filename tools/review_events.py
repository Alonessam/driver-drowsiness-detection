"""Reviews the test videos: your manual labels and the detections of the system on one timeline.

Usage:
    python tools/review_events.py                      # pick a video (blink and yawn test videos)
    python tools/review_events.py --kind blink         # only the blink test videos
    python tools/review_events.py --kind yawn --all    # all yawn test videos one after another
    python tools/review_events.py <video> --kind blink # one specific video

Below the video you see, for the whole video:
    - the EAR (blink) or MAR (yawn) curve with the thresholds (red dashed lines),
    - "Your labels": green tick = the system found it, red tick = the system missed it, gray = made during calibration
      (not counted),
    - "Detected": blue bar = matches one of your labels, orange bar = detection without a label (false alarm).

Keys:  space = pause / play     a / d = (paused) one frame back / forward     + / - = speed
       n / p = jump to the next / previous mismatch (red tick or orange bar)   g = privacy mode (face mesh only)
       left mouse button on the timeline = jump there     q = next video     ESC = quit
The video starts in privacy mode if its image sharing permission is not "yes". Nothing is saved.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from drowsiness.consent import image_sharing_permission  # noqa: E402
from drowsiness.drawing import draw, draw_text  # noqa: E402
from drowsiness.eye import BLINK, LONG_BLINK, EyeTracker, mean_ear  # noqa: E402
from drowsiness.eye_evaluation import match_details, read_labels  # noqa: E402
from drowsiness.landmarks import FaceLandmarkDetector, to_pixels  # noqa: E402
from drowsiness.mouth import YawnTracker, mouth_mar  # noqa: E402
from drowsiness.paths import resolve_video  # noqa: E402
from drowsiness.source import VideoSource  # noqa: E402
from test_videos import KINDS, ask, label_path, videos  # noqa: E402

TOLERANCE = {"blink": 0.25, "yawn": 0.5}
CURVE = {"blink": {"name": "EAR", "max": 0.45}, "yawn": {"name": "MAR", "max": 1.2}}
HIT, MISS, IGNORED = (80, 200, 80), (60, 60, 230), (140, 140, 140)     # BGR
DETECTED_OK, DETECTED_EXTRA = (235, 170, 60), (40, 150, 250)
PANEL_HEIGHT = 170
WINDOW = "Review: your labels and detections"


def analyze(video, kind):
    """Runs the detector over the whole video. Returns a dict with the curve, events and landmarks."""
    tracker = EyeTracker() if kind == "blink" else YawnTracker()
    values, landmarks = [], []
    with VideoSource(str(video)) as source, FaceLandmarkDetector() as detector:
        fps = source.fps
        for _, timestamp_ms, frame in source.frames():
            found = detector.detect(frame, timestamp_ms)
            value = None
            if found is not None:
                height, width = frame.shape[:2]
                points = to_pixels(found, width, height)
                value = mean_ear(points) if kind == "blink" else mouth_mar(points)
            tracker.update(timestamp_ms, value)
            values.append(np.nan if value is None else value)
            landmarks.append(found)
    if kind == "yawn":
        tracker.finish()
        events = list(tracker.events)
        thresholds = (tracker.mar_threshold, tracker.peak_threshold)
        ignore_before = 0.0
    else:
        events = [e for e in tracker.events if e.kind in (BLINK, LONG_BLINK)]
        thresholds = (tracker.threshold,) if tracker.threshold is not None else ()
        ignore_before = (tracker.monitoring_start_ms or 0) / 1000.0
    return {"fps": fps, "values": np.array(values), "landmarks": landmarks, "events": events,
            "thresholds": thresholds, "ignore_before": ignore_before}


def build_panel(width, info, labels, kind, duration):
    """Static part of the timeline panel (everything except the playhead). Returns (image, summary)."""
    panel = np.full((PANEL_HEIGHT, width, 3), 30, np.uint8)

    def x_of(t):
        return int(min(max(t / duration, 0.0), 1.0) * (width - 1))

    # curve of the whole video
    curve = CURVE[kind]
    graph_h = 70
    cv2.putText(panel, f"{curve['name']} (whole video)", (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
    for level in info["thresholds"]:
        y = graph_h - int(min(level / curve["max"], 1.0) * (graph_h - 18))
        for x in range(0, width, 8):
            cv2.line(panel, (x, y), (min(x + 4, width), y), (60, 60, 240), 1)
    fps = info["fps"]
    points = []
    for i, v in enumerate(info["values"]):
        if np.isnan(v):
            if len(points) > 1:
                cv2.polylines(panel, [np.array(points, np.int32)], False, (80, 220, 80), 1, cv2.LINE_AA)
            points = []
        else:
            points.append((x_of(i / fps), graph_h - int(min(max(v, 0.0), curve["max"]) / curve["max"] * (graph_h - 18))))
    if len(points) > 1:
        cv2.polylines(panel, [np.array(points, np.int32)], False, (80, 220, 80), 1, cv2.LINE_AA)

    # matching
    ignore = info["ignore_before"]
    counted = [t for t in labels if t >= ignore]
    events = info["events"]
    label_hits, event_hits = match_details(counted, events, TOLERANCE[kind])
    hit_of = dict(zip(counted, label_hits))

    y1, y2 = graph_h + 8, graph_h + 52
    cv2.putText(panel, "Your labels", (6, y1 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(panel, "Detected", (6, y2 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.line(panel, (0, y1 + 16), (width, y1 + 16), (70, 70, 70), 1)
    cv2.line(panel, (0, y2 + 16), (width, y2 + 16), (70, 70, 70), 1)
    for t in labels:
        color = IGNORED if t < ignore else (HIT if hit_of[t] else MISS)
        cv2.line(panel, (x_of(t), y1 + 2), (x_of(t), y1 + 30), color, 3)
    mismatches = [t for t in counted if not hit_of[t]]
    for event, ok in zip(events, event_hits):
        start, end = event.start_ms / 1000.0, (event.start_ms + event.duration_ms) / 1000.0
        x0, x1 = x_of(start), max(x_of(end), x_of(start) + 3)
        cv2.rectangle(panel, (x0, y2 + 2), (x1, y2 + 30), DETECTED_OK if ok else DETECTED_EXTRA, -1)
        if not ok:
            mismatches.append(start)

    # legend
    ly = PANEL_HEIGHT - 8
    x = 6
    for color, text in ((HIT, "label found"), (MISS, "label missed"), (IGNORED, "label in calibration (not counted)"),
                        (DETECTED_OK, "detection = label"), (DETECTED_EXTRA, "detection without label")):
        cv2.rectangle(panel, (x, ly - 9), (x + 10, ly + 1), color, -1)
        cv2.putText(panel, text, (x + 14, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (210, 210, 210), 1, cv2.LINE_AA)
        x += 14 + 7 * len(text) + 14
    tp = sum(label_hits)
    summary = {"labels": len(counted), "found": tp, "missed": len(counted) - tp, "detections": len(events),
               "extra": len(events) - tp, "mismatches": sorted(mismatches)}
    return panel, summary


def banner(view, text, color, row):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    top = view.shape[0] - 60 - row * (h + 20)
    cv2.rectangle(view, (8, top), (8 + w + 16, top + h + 12), color, -1)
    cv2.putText(view, text, (16, top + h + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)


def put_text(img, text, y, color=(255, 255, 255)):
    draw_text(img, text, (10, y), 0.55, color)


def review(video, kind, labels):
    """Shows one video. Returns 'next' or 'quit'."""
    print(f"Analyzing {video.name} ({kind}) ... ", end="", flush=True)
    info = analyze(video, kind)
    print("done")

    cap = cv2.VideoCapture(str(video))
    fps = info["fps"]
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or len(info["values"])
    duration = max(total / fps, 1e-6)
    ok, first = cap.read()
    if not ok:
        print(f"Could not read the video: {video}")
        return "next"
    zoom = 1.5 if first.shape[1] < 900 else 1.0
    view_h, view_w = int(first.shape[0] * zoom), int(first.shape[1] * zoom)
    panel, summary = build_panel(view_w, info, labels, kind, duration)
    print(f"  your labels {summary['labels']} | found {summary['found']} | missed {summary['missed']} | "
          f"detections {summary['detections']} | without label {summary['extra']}")

    permission = image_sharing_permission(video)
    privacy = permission != "yes"
    speed = 0.5
    paused = False
    frame, frame_no = first, 0
    state = {"seek": None}

    def on_mouse(event, x, y, flags, _):
        if y >= view_h and (event == cv2.EVENT_LBUTTONDOWN or (event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON)):
            state["seek"] = min(max(x / max(view_w - 1, 1), 0.0), 1.0)

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)

    def read_frame(no):
        cap.set(cv2.CAP_PROP_POS_FRAMES, no)
        ok_, f = cap.read()
        return f if ok_ else None

    result = "next"
    while True:
        t = frame_no / fps
        found = info["landmarks"][frame_no] if frame_no < len(info["landmarks"]) else None
        shown = draw(frame, found, privacy)
        if zoom != 1.0:
            shown = cv2.resize(shown, (view_w, view_h), interpolation=cv2.INTER_LINEAR)
        put_text(shown, f"{video.name}   {t:5.2f} / {duration:5.2f} s   speed {speed:.2f}x   "
                        f"{'PAUSED' if paused else 'playing'}   privacy {'ON' if privacy else 'off'} (g)", 20)
        put_text(shown, f"labels {summary['labels']}  found {summary['found']}  missed {summary['missed']}  "
                        f"detections {summary['detections']}  without label {summary['extra']}", 42,
                 (80, 220, 80) if summary["missed"] == 0 and summary["extra"] == 0 else (60, 160, 255))
        row = 0
        if any(abs(t - lab) <= 0.15 for lab in labels):
            banner(shown, "YOUR LABEL", (60, 140, 60), row)
            row += 1
        for event in info["events"]:
            if event.start_ms / 1000.0 <= t <= (event.start_ms + event.duration_ms) / 1000.0:
                banner(shown, f"DETECTED: {kind}", (170, 110, 30), row)
                break
        canvas = np.vstack([shown, panel.copy()])
        x = int(t / duration * (view_w - 1))
        cv2.line(canvas, (x, view_h), (x, view_h + PANEL_HEIGHT), (255, 255, 255), 2)
        cv2.imshow(WINDOW, canvas)

        key = cv2.waitKey(30 if paused else max(1, int(1000 / (fps * speed)))) & 0xFF
        if key == 27:
            result = "quit"
            break
        if key == ord("q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord(" "):
            paused = not paused
        elif key == ord("g"):
            privacy = not privacy
        elif key in (ord("+"), ord("=")):
            speed = min(2.0, speed * 1.5)
        elif key in (ord("-"), ord("_")):
            speed = max(0.05, speed / 1.5)
        elif key == ord("a") and paused:
            frame_no = max(0, frame_no - 1)
            previous = read_frame(frame_no)
            frame = previous if previous is not None else frame
        elif key == ord("d") and paused:
            new = read_frame(frame_no + 1)
            if new is not None:
                frame, frame_no = new, frame_no + 1
        elif key in (ord("n"), ord("p")) and summary["mismatches"]:
            marks = summary["mismatches"]
            looking_at = t + 1.0       # a jump lands 1 s before the mismatch
            target = next((m for m in marks if m > looking_at + 0.3), None) if key == ord("n") else \
                next((m for m in reversed(marks) if m < looking_at - 0.3), None)
            if target is not None:
                state["seek"] = max(0.0, target - 1.0) / duration
        if state["seek"] is not None:
            frame_no = min(max(int(state["seek"] * (total - 1)), 0), total - 1)
            new = read_frame(frame_no)
            frame = new if new is not None else frame
            state["seek"] = None
            continue
        if not paused:
            ok, new = cap.read()
            if ok:
                frame, frame_no = new, frame_no + 1
            else:
                paused = True      # end of the video: stays on the last frame until a key is pressed
    cap.release()
    cv2.destroyAllWindows()
    return result


def entries_for(kind_choice):
    kinds = ["blink", "yawn"] if kind_choice == "both" else [kind_choice]
    return [(k, v) for k in kinds for v in videos(KINDS[k])]


def labels_of(kind, video):
    path = label_path(KINDS[kind], video)
    return read_labels(path, KINDS[kind]["key"])[1] if path.exists() else []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("video", nargs="?", type=Path, help="one specific video (needs --kind blink or yawn)")
    ap.add_argument("--kind", choices=["blink", "yawn", "both"], default="both")
    ap.add_argument("--all", action="store_true", help="review all test videos one after another")
    args = ap.parse_args()

    if args.video:
        if args.kind == "both":
            raise SystemExit("Give --kind blink or --kind yawn together with a video file.")
        queue = [(args.kind, resolve_video(args.video))]
    else:
        entries = entries_for(args.kind)
        if not entries:
            raise SystemExit("No test videos listed in labels/test_videos.txt or labels/yawn_test_videos.txt.")
        if args.all:
            queue = entries
        else:
            for i, (k, v) in enumerate(entries, 1):
                n = len(labels_of(k, v))
                print(f"  {i}. [{k}] {v.name}  ({n} labels)")
            choice = ask(f"\nVideo number (1-{len(entries)}, Enter = all in order, 0 = cancel): ").strip()
            if choice == "0":
                return
            if choice.isdigit() and 1 <= int(choice) <= len(entries):
                queue = [entries[int(choice) - 1]]
            else:
                queue = entries
    for kind, video in queue:
        if review(video, kind, labels_of(kind, video)) == "quit":
            break


if __name__ == "__main__":
    main()
