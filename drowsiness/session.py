"""One drive (session) of the desktop application, independent of the user interface.

DriveSession takes video frames one by one: optional low light enhancement (CLAHE), face landmarks, the complete
drowsiness monitor (eyes, mouth, head, PERCLOS, decision, alarm, CSV log), the driver profile and the picture shown on
screen (normal or privacy mode). After every frame it returns a Snapshot, a plain record of everything the interface
shows, and at the end a Summary of the drive. The Tkinter interface (gui.py) only displays these records, so the
processing can be tested without a window.
"""
from collections import deque
from dataclasses import dataclass, field

import cv2

from .alarm import Alarm
from .decision import ATTENTION, FATIGUED, NORMAL
from .drawing import draw
from .enhance import apply_clahe, make_clahe
from .monitor import DrowsinessMonitor
from .profile import ProfileSession
from .session_log import SessionLog

STATE_COLORS_BGR = {NORMAL: (80, 170, 60), ATTENTION: (0, 150, 230), FATIGUED: (40, 40, 220)}


def border_width(width):
    """Width of the coloured state frame drawn around the picture (pixels)."""
    return max(4, width // 80)


@dataclass
class Snapshot:
    """Everything the interface shows for one frame."""
    time_s: float
    face_found: bool
    state: str
    reasons: tuple
    calibration_text: str        # empty once calibrated
    ear: float | None
    ear_threshold: float | None  # None in sunglasses mode
    eyes_closed_s: float         # 0 while the eyes are open
    mar: float | None
    mar_threshold: float
    mouth_open_s: float          # 0 while the mouth is closed
    head_deviation: float | None  # degrees forward compared with the calibration
    blinks: int
    slow_blinks: int
    long_closures: int
    yawns: int
    recent_yawns: int
    head_drops: int
    alarms: int
    perclos: float | None        # fraction 0-1, None while it is still being collected
    perclos_text: str
    sunglasses: bool
    privacy: bool
    clahe: bool
    sound: bool
    profile_lines: list = field(default_factory=list)
    ear_history: list = field(default_factory=list)   # (time_s, value or None) of the last graph_s seconds
    mar_history: list = field(default_factory=list)
    yawn_now: bool = False


@dataclass
class Summary:
    """The result of a drive, shown when it ends."""
    duration_s: float
    frames: int
    face_rate: float | None      # share of frames with a face
    blinks: int
    slow_blinks: int
    long_closures: int
    yawns: int
    head_drops: int
    alarms: int
    attention_episodes: int
    max_perclos: float | None
    log_path: str | None

    def lines(self):
        minutes, seconds = divmod(int(round(self.duration_s)), 60)
        face = "-" if self.face_rate is None else f"{100 * self.face_rate:.1f} %"
        perclos = "-" if self.max_perclos is None else f"{100 * self.max_perclos:.1f} %"
        lines = [
            f"Duration: {minutes} min {seconds} s ({self.frames} frames, face found in {face})",
            f"Blinks: {self.blinks}   slow blinks: {self.slow_blinks}   long eye closures: {self.long_closures}",
            f"Yawns: {self.yawns}   head drops: {self.head_drops}",
            f"Alarms (FATIGUED): {self.alarms}   attention warnings: {self.attention_episodes}",
            f"Highest PERCLOS: {perclos}",
        ]
        if self.log_path:
            lines.append(f"Event log: {self.log_path}")
        return lines


class DriveSession:
    """sunglasses / privacy / clahe / sound: starting values of the options (they can be changed while driving).
    log: write the CSV event log (log_path chooses the file, default logs/session_<time>.csv).
    profile_name: driver profile (see drowsiness/profile.py), None for none.
    graph_s: length of the EAR / MAR history given to the interface."""

    def __init__(self, sunglasses=False, privacy=False, clahe=False, sound=True, log=True, log_path=None,
                 profile_name=None, profile_folder=None, graph_s=10.0):
        self.log = SessionLog(log_path) if log else None
        self.alarm = Alarm(sound=sound)
        self.monitor = DrowsinessMonitor(sunglasses=sunglasses, alarm=self.alarm, log=self.log)
        self.profile = ProfileSession(profile_name, self.monitor, folder=profile_folder)
        self.privacy = privacy
        self.clahe = clahe
        self.graph_s = graph_s
        self._clahe = make_clahe()
        self._ear_history = deque()
        self._mar_history = deque()
        self.frames = 0
        self.face_frames = 0
        self.event_count = 0          # all events of the drive (the monitor's own list restarts at a recalibration)
        self.max_perclos = None
        self.first_ms = None
        self.last_ms = None
        self.finished = None

    # ------------------------------------------------------------------ options (called between frames)
    def set_privacy(self, value):
        self.privacy = bool(value)

    def set_clahe(self, value):
        self.clahe = bool(value)

    def set_sound(self, value):
        self.alarm.set_sound(value)

    def set_sunglasses(self, value):
        self.monitor.set_sunglasses(bool(value))
        self._ear_history.clear()

    def recalibrate(self):
        """New calibration and counters (e.g. another driver or a new sitting position)."""
        self.monitor.reset()
        self.profile.reset()
        self._ear_history.clear()
        self._mar_history.clear()

    def save_profile(self):
        self.profile.save(self.monitor)

    # ------------------------------------------------------------------ per frame
    def prepare(self, frame):
        """The frame the detector sees (enhanced in low light mode)."""
        return apply_clahe(frame, self._clahe) if self.clahe else frame

    def step(self, frame, timestamp_ms, detector):
        """Processes one BGR frame; returns (picture to show, Snapshot)."""
        frame = self.prepare(frame)
        landmarks = detector.detect(frame, timestamp_ms)
        height, width = frame.shape[:2]
        result = self.monitor.process(timestamp_ms, landmarks, width, height)
        self.profile.update(self.monitor, timestamp_ms, result.ear)
        self.frames += 1
        self.face_frames += landmarks is not None
        self.event_count += len(result.events)
        self.first_ms = timestamp_ms if self.first_ms is None else self.first_ms
        self.last_ms = timestamp_ms
        perclos = None if self.monitor.sunglasses else self.monitor.perclos.perclos
        if perclos is not None:
            self.max_perclos = perclos if self.max_perclos is None else max(self.max_perclos, perclos)

        t = timestamp_ms / 1000.0
        self._add(self._ear_history, t, None if self.monitor.sunglasses else result.ear)
        self._add(self._mar_history, t, result.mar)
        picture = draw(frame, landmarks, self.privacy)
        if result.state != NORMAL:      # coloured frame around the picture while the driver needs attention
            cv2.rectangle(picture, (0, 0), (width - 1, height - 1), STATE_COLORS_BGR[result.state], border_width(width))
        return picture, self.snapshot(result, landmarks is not None)

    def _add(self, history, t, value):
        history.append((t, value))
        while history and history[0][0] < t - self.graph_s:
            history.popleft()

    def snapshot(self, result, face_found):
        m = self.monitor
        ts = result.timestamp_ms
        eyes, yawns, head = m.eyes, m.yawns, m.head
        if m.calibrating:
            remaining = max(head.calibration_remaining_s(ts), 0.0 if m.sunglasses else eyes.remaining_s)
            calibration = f"Calibration: look at the camera, head straight, eyes open ({remaining:.0f} s)"
        else:
            calibration = ""
        perclos = None if m.sunglasses else m.perclos.perclos
        if m.sunglasses:
            perclos_text = "off (sunglasses)"
        elif perclos is None:
            perclos_text = f"collecting {m.perclos.observed_s:.0f}/{m.perclos.min_window_s:.0f} s"
        else:
            perclos_text = f"{100 * perclos:.1f} %"
        return Snapshot(
            time_s=ts / 1000.0,
            face_found=face_found,
            state=result.state,
            reasons=tuple(r for r in result.decision.reasons if r != "calibrating"),
            calibration_text=calibration,
            ear=result.ear,
            ear_threshold=None if m.sunglasses or not eyes.is_calibrated else eyes.threshold,
            eyes_closed_s=eyes.closed_duration_s(ts) if (eyes.is_closed and not m.sunglasses) else 0.0,
            mar=result.mar,
            mar_threshold=yawns.mar_threshold,
            mouth_open_s=yawns.open_duration_s(ts) if yawns.is_open else 0.0,
            head_deviation=head.deviation if head.is_calibrated else None,
            blinks=eyes.blink_count,
            slow_blinks=eyes.long_blink_count,
            long_closures=eyes.long_closure_count,
            yawns=yawns.yawn_count,
            recent_yawns=yawns.recent_yawns(ts),
            head_drops=head.drop_count,
            alarms=m.alarm_episodes,
            perclos=perclos,
            perclos_text=perclos_text,
            sunglasses=m.sunglasses,
            privacy=self.privacy,
            clahe=self.clahe,
            sound=self.alarm.sound,
            profile_lines=self.profile.lines(),
            ear_history=list(self._ear_history),
            mar_history=list(self._mar_history),
            yawn_now=yawns.is_open and yawns.open_duration_s(ts) >= yawns.min_duration_s,
        )

    # ------------------------------------------------------------------ end
    def finish(self):
        """Ends the drive (closes the log, stops the alarm); returns the Summary. Calling it again returns the same."""
        if self.finished is not None:
            return self.finished
        self.monitor.finish()
        if self.log:
            self.log.close()
        m = self.monitor
        attention = sum(1 for e in m.events if e.kind == "state" and f"-> {ATTENTION}" in e.detail)
        duration = 0.0 if self.first_ms is None else (self.last_ms - self.first_ms) / 1000.0
        self.finished = Summary(
            duration_s=duration,
            frames=self.frames,
            face_rate=self.face_frames / self.frames if self.frames else None,
            blinks=m.eyes.blink_count,
            slow_blinks=m.eyes.long_blink_count,
            long_closures=m.eyes.long_closure_count,
            yawns=m.yawns.yawn_count,
            head_drops=m.head.drop_count,
            alarms=m.alarm_episodes,
            attention_episodes=attention,
            max_perclos=self.max_perclos,
            log_path=str(self.log.path) if self.log else None,
        )
        return self.finished
