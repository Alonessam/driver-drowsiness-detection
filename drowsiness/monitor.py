"""The complete drowsiness monitor: eye, mouth and head trackers, PERCLOS, decision, alarm and session log.

The live application, the offline evaluations and the tests all use this one class, so what is measured offline is
exactly what runs live. Feed it one frame at a time with `process` (landmarks) or `process_values` (the measurements
EAR, MAR and head pitch, which is what the cached evaluations use).
"""
from dataclasses import dataclass, field

import numpy as np

from .decision import FATIGUED, NORMAL, DecisionEngine
from .eye import EyeTracker, mean_ear
from .head import HeadTracker, head_pose
from .landmarks import to_pixels
from .mouth import YawnTracker, mouth_mar
from .perclos import PerclosTracker


PERCLOS_RATIO = 0.72      # eyes count as closed for PERCLOS below this fraction of the normal EAR (see README)


@dataclass
class MonitorEvent:
    time_s: float
    kind: str          # blink, long_blink, long_closure, yawn, head_drop, state
    detail: str = ""


@dataclass
class FrameResult:
    timestamp_ms: float
    ear: float | None
    mar: float | None
    pitch: float | None
    decision: object
    events: list = field(default_factory=list)

    @property
    def state(self):
        return self.decision.state


class DrowsinessMonitor:
    """sunglasses: eye based measures (EAR, PERCLOS, eye closure) are switched off, the decision uses the mouth and the
    head only (the eyes are hidden by the sunglasses).
    alarm: an Alarm object (started while the state is FATIGUED) or None. log: a SessionLog or None."""

    def __init__(self, sunglasses=False, alarm=None, log=None, eyes=None, yawns=None, head=None, perclos=None,
                 engine=None, perclos_ratio=PERCLOS_RATIO):
        self.sunglasses = sunglasses
        self.perclos_ratio = perclos_ratio
        self.alarm = alarm
        self.log = log
        self.eyes = eyes or EyeTracker()
        self.yawns = yawns or YawnTracker()
        self.head = head or HeadTracker()
        self.perclos = perclos or PerclosTracker()
        self.engine = engine or DecisionEngine()
        self.events = []
        self.alarm_episodes = 0
        self.state = NORMAL
        self.decision = None
        self.alarm_started_ms = None      # timestamp (video time) at which the alarm last started
        self.last_timestamp_ms = 0.0

    # ------------------------------------------------------------------ control
    def reset(self):
        """Recalibrates and clears all counters (e.g. another driver)."""
        self.eyes.reset_calibration()
        for tracker in (self.yawns, self.head, self.perclos, self.engine):
            tracker.reset()
        self.events = []
        self.alarm_episodes = 0
        self.state = NORMAL
        self.decision = None
        if self.alarm:
            self.alarm.stop()

    def set_sunglasses(self, value):
        if value != self.sunglasses:
            self.sunglasses = value
            self.eyes.reset_calibration()
            self.perclos.reset()

    def perclos_threshold(self):
        """EAR below which the eyes count as closed for PERCLOS (stricter than the blink threshold when perclos_ratio is
        smaller than the blink ratio; same limits as the blink threshold)."""
        return float(np.clip(self.eyes.normal_ear * self.perclos_ratio, self.eyes.threshold_min, self.eyes.threshold_max))

    @property
    def calibrating(self):
        eyes_ready = self.sunglasses or self.eyes.is_calibrated
        return not (eyes_ready and self.head.is_calibrated)

    # ------------------------------------------------------------------ per frame
    def process(self, timestamp_ms, landmarks, width, height):
        """One frame from the landmark detector (landmarks: (478, 3) normalized, or None if no face)."""
        ear = mar = pitch = None
        if landmarks is not None:
            points = to_pixels(landmarks, width, height)
            ear, mar = mean_ear(points), mouth_mar(points)
            pose = head_pose(points, width, height)
            pitch = None if pose is None else pose[0]
        return self.process_values(timestamp_ms, ear, mar, pitch)

    def process_values(self, timestamp_ms, ear, mar, pitch):
        """One frame from the measurements (None = no face / no pose)."""
        self.last_timestamp_ms = timestamp_ms
        new = []
        if not self.sunglasses:
            for e in self.eyes.update(timestamp_ms, ear):
                new.append(MonitorEvent(timestamp_ms / 1000.0, e.kind, f"{e.duration_ms / 1000:.2f} s"))
            closed = None
            if ear is not None and self.eyes.is_calibrated:
                closed = ear < self.perclos_threshold()
            self.perclos.update(timestamp_ms, closed)
        for e in self.yawns.update(timestamp_ms, mar):
            new.append(MonitorEvent(timestamp_ms / 1000.0, "yawn", f"open since {e.start_ms / 1000:.2f} s"))
        for e in self.head.update(timestamp_ms, pitch):
            new.append(MonitorEvent(timestamp_ms / 1000.0, e.kind, f"forward > {self.head.drop_deg:.0f} deg"))

        eyes_long = (not self.sunglasses and self.eyes.is_closed
                     and self.eyes.closed_duration_s(timestamp_ms) + 0.001 >= self.eyes.long_closure_s)
        head_down = self.head.is_down and self.head.down_duration_s(timestamp_ms) + 0.001 >= self.head.hold_s
        perclos = None if self.sunglasses else self.perclos.perclos
        decision = self.engine.update(timestamp_ms, eyes_long, perclos, self.yawns.recent_yawns(timestamp_ms),
                                      head_down, calibrating=self.calibrating)
        self.decision = decision
        if decision.state != self.state:
            new.append(MonitorEvent(timestamp_ms / 1000.0, "state",
                                    f"{self.state} -> {decision.state}: {', '.join(decision.reasons) or '-'}"))
            if decision.state == FATIGUED:
                self.alarm_episodes += 1
                self.alarm_started_ms = timestamp_ms
            self.state = decision.state
        if self.alarm:
            self.alarm.start() if decision.alarm else self.alarm.stop()
        for event in new:
            self.events.append(event)
            if self.log:
                self.log.write(event.time_s, event.kind, event.detail, self.state)
        return FrameResult(timestamp_ms, ear, mar, pitch, decision, new)

    def finish(self):
        """End of the video: gives events still in progress their final duration and stops the alarm."""
        self.yawns.finish()
        self.head.finish()
        if self.alarm:
            self.alarm.stop()
        if self.log:
            self.log.write(self.last_timestamp_ms / 1000.0, "end",
                           f"blinks {self.eyes.blink_count}, slow {self.eyes.long_blink_count}, "
                           f"long closures {self.eyes.long_closure_count}, yawns {self.yawns.yawn_count}, "
                           f"head drops {self.head.drop_count}, alarms {self.alarm_episodes}", self.state)
