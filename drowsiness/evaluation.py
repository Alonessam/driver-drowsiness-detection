"""Offline evaluation on the cached measurements (work package 5): yawns against the YawDD+ labels, false alarms of the
complete system, PERCLOS. Everything here uses the same tracker classes as the live application."""
from dataclasses import dataclass

import numpy as np

from .metrics import match_intervals, prf
from .monitor import DrowsinessMonitor
from .mouth import YawnTracker

MIN_REFERENCE_S = 1.0       # YawDD+ yawn segments shorter than this are annotation noise / cannot be told from speech
TOLERANCE_S = 0.5


def nan_to_none(value):
    return None if value is None or np.isnan(value) else float(value)


def detect_yawns(series, **params):
    """Yawn intervals [(start_s, end_s)] found by the YawnTracker in a cached series."""
    tracker = YawnTracker(**params)
    for t, mar in zip(series["t_ms"], series["mar"]):
        tracker.update(float(t), nan_to_none(mar))
    tracker.finish()
    return [(e.start_ms / 1000.0, (e.start_ms + e.duration_ms) / 1000.0) for e in tracker.events]


@dataclass
class YawnRow:
    key: str
    kind: str
    glasses: str
    camera: str
    participant: tuple
    references: int      # YawDD+ yawns (at least MIN_REFERENCE_S long)
    tp: int
    fn: int
    fp: int
    ignored: int         # detections that overlap a short (ignored) YawDD+ segment: neither TP nor FP
    minutes: float


def evaluate_yawn_video(info, series, label, params, min_reference_s=MIN_REFERENCE_S, tolerance_s=TOLERANCE_S):
    refs = [tuple(s) for s in label["segments"] if s[1] - s[0] >= min_reference_s]
    short = [tuple(s) for s in label["segments"] if s[1] - s[0] < min_reference_s]
    dets = detect_yawns(series, **params)
    ref_hits, det_hits = match_intervals(refs, dets, tolerance_s)
    ignored = sum(1 for d, hit in zip(dets, det_hits)
                  if not hit and any(s[0] <= d[1] + tolerance_s and s[1] >= d[0] - tolerance_s for s in short))
    tp = sum(ref_hits)
    fp = len(dets) - sum(det_hits) - ignored
    minutes = len(series["t_ms"]) / series["fps"] / 60.0
    return YawnRow(info.key, info.kind, info.glasses, info.camera, info.participant, len(refs), tp, len(refs) - tp,
                   fp, ignored, minutes)


def summarize(rows):
    """Totals of a list of YawnRow: tp, fn, fp, precision, recall, F1, minutes, false alarms per minute."""
    tp, fn, fp = sum(r.tp for r in rows), sum(r.fn for r in rows), sum(r.fp for r in rows)
    minutes = sum(r.minutes for r in rows)
    precision, recall, f1 = prf(tp, fp, fn)
    return {"videos": len(rows), "references": tp + fn, "tp": tp, "fn": fn, "fp": fp, "precision": precision,
            "recall": recall, "f1": f1, "minutes": minutes, "fp_per_min": fp / minutes if minutes else None}


def system_alarm_run(series, **monitor_kwargs):
    """Runs the complete monitor over a cached series. Returns (monitor, minutes)."""
    monitor = DrowsinessMonitor(**monitor_kwargs)
    for t, ear, mar, pitch in zip(series["t_ms"], series["ear"], series["mar"], series["pitch"]):
        monitor.process_values(float(t), nan_to_none(ear), nan_to_none(mar), nan_to_none(pitch))
    monitor.finish()
    minutes = len(series["t_ms"]) / series["fps"] / 60.0
    return monitor, minutes
