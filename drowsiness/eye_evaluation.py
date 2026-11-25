"""Comparing blink detection with manual labels (success criterion of work package 2)."""
import json
import shutil
from datetime import datetime
from pathlib import Path

from .eye import BLINK, LONG_BLINK, EyeTracker, mean_ear
from .landmarks import FaceLandmarkDetector, to_pixels
from .source import VideoSource

BLINK_KINDS = (BLINK, LONG_BLINK)  # a slow blink is also a blink


def match_events(label_times_s, events, tolerance_s=0.25):
    """Matches manually marked blink times one-to-one with detected events.

    A label matches if its time falls in the event's [start - tolerance, end + tolerance] range;
    every label and every event is used at most once.
    Returns: (true positives TP, missed FN, false alarms FP)
    """
    label_hits, event_hits = match_details(label_times_s, events, tolerance_s)
    tp = sum(label_hits)
    return tp, len(label_hits) - tp, len(event_hits) - tp


def match_details(label_times_s, events, tolerance_s=0.25):
    """Same matching as match_events, but tells which items were matched.

    Returns (label_hits, event_hits): label_hits[i] is True if the i-th label in sorted order was matched,
    event_hits[j] is True if the j-th event, in the order the events were given, was matched.
    """
    order = sorted(range(len(events)), key=lambda j: events[j].start_ms)
    used = set()
    label_hits = []
    for t in sorted(label_times_s):
        hit = False
        for j in order:
            if j in used:
                continue
            event = events[j]
            low = event.start_ms / 1000.0 - tolerance_s
            high = (event.start_ms + event.duration_ms) / 1000.0 + tolerance_s
            if low <= t <= high:
                used.add(j)
                hit = True
                break
        label_hits.append(hit)
    return label_hits, [j in used for j in range(len(events))]


def read_labels(json_path, key="blink_times_s"):
    """Reads (video path, event times in s) from a label file (blinks by default, "yawn_times_s" for yawns)."""
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    return data["video"], sorted(float(t) for t in data[key])


def write_labels(json_path, video_path, times_s, key="blink_times_s"):
    """Saves manually marked event times together with the video they belong to."""
    Path(json_path).parent.mkdir(parents=True, exist_ok=True)
    data = {"video": str(video_path).replace("\\", "/"), key: [round(t, 3) for t in sorted(times_s)]}
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)


def archive_labels(json_path):
    """Moves an existing label file to a `previous` folder next to it (nothing is deleted); returns the new path.

    Used to label a video again from scratch while keeping the first labeling, e.g. to compare two rounds.
    """
    json_path = Path(json_path)
    if not json_path.exists():
        return None
    target_dir = json_path.parent / "previous"
    target_dir.mkdir(exist_ok=True)
    target = target_dir / f"{json_path.stem}-{datetime.now():%Y%m%d-%H%M%S}.json"
    shutil.move(str(json_path), str(target))
    return target


def video_eye_events(video_path, max_s=None, tracker=None):
    """Processes a video from start to end; returns (tracker, events)."""
    tracker = tracker or EyeTracker()
    with VideoSource(str(video_path)) as source, FaceLandmarkDetector() as detector:
        for _, timestamp_ms, frame in source.frames():
            if max_s and timestamp_ms / 1000.0 > max_s:
                break
            landmarks = detector.detect(frame, timestamp_ms)
            ear = None
            if landmarks is not None:
                height, width = frame.shape[:2]
                ear = mean_ear(to_pixels(landmarks, width, height))
            tracker.update(timestamp_ms, ear)
    return tracker, tracker.events


def calibration_end_s(tracker):
    """Time (s) at which calibration ended; blinks before it cannot be counted."""
    return (tracker.monitoring_start_ms or 0) / 1000.0
