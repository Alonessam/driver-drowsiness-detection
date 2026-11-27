"""Head pose estimation (solvePnP) and head drop detection (work package 4).

Six landmarks (nose tip 1, chin 152, outer eye corners 33 and 263, mouth corners 61 and 291) are matched with a
generic 3D face model and OpenCV's solvePnP gives the rotation of the head relative to the camera. The generic
model does not fit any person exactly, so the angles of a person who looks straight into the camera are not zero.
That is why the head drop is measured relative to the person's own calibration pose (the median of the first
seconds), as planned in the project proposal.

Conventions (OpenCV camera: x to the right, y down, z away from the camera):
  pitch  > 0: the head nods forward (forehead towards the camera, chin down); a head drop is a pitch increase.
  yaw, roll: turning left/right and tilting sideways; they are reported but only the pitch is used for decisions.
The estimation was checked with synthetic projections of the model at known angles (tests/test_head.py).
"""
from collections import deque
from dataclasses import dataclass
from statistics import median

import cv2
import numpy as np

HEAD_POINTS = [1, 152, 33, 263, 61, 291]
# Generic face model in mm, in the camera axes above (nose tip at the origin). Landmark 33 is on the image's left
# side of a non-mirrored frame, 263 on the right; 61 left and 291 right.
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),          # nose tip
    (0.0, 330.0, 65.0),       # chin
    (-225.0, -170.0, 135.0),  # outer corner of the eye on the image's left (landmark 33)
    (225.0, -170.0, 135.0),   # outer corner of the eye on the image's right (landmark 263)
    (-150.0, 150.0, 125.0),   # mouth corner on the image's left (landmark 61)
    (150.0, 150.0, 125.0),    # mouth corner on the image's right (landmark 291)
], dtype=np.float64)

HEAD_DROP = "head_drop"


def rotation_to_angles(rotation):
    """(pitch, yaw, roll) in degrees from a 3x3 rotation matrix, for R = Rz(roll) @ Ry(yaw) @ Rx(pitch)."""
    pitch = np.degrees(np.arctan2(rotation[2, 1], rotation[2, 2]))
    yaw = np.degrees(-np.arcsin(np.clip(rotation[2, 0], -1.0, 1.0)))
    roll = np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))
    return float(pitch), float(yaw), float(roll)


def camera_matrix(width, height):
    """Approximate camera intrinsics: focal length equal to the image width, centre in the middle."""
    return np.array([[width, 0, width / 2.0], [0, width, height / 2.0], [0, 0, 1]], dtype=np.float64)


def head_pose(points_px, width, height):
    """(pitch, yaw, roll) in degrees from the (478, 2) pixel landmarks, or None if solvePnP fails."""
    image_points = np.asarray(points_px, dtype=np.float64)[HEAD_POINTS]
    eye_distance = np.linalg.norm(image_points[3] - image_points[2])
    if eye_distance < 1e-6:
        return None
    # starting guess: frontal face at the distance that gives the observed eye distance (avoids flipped solutions)
    distance = width * 450.0 / eye_distance
    rvec0 = np.zeros((3, 1))
    tvec0 = np.array([[0.0], [0.0], [distance]])
    ok, rvec, _ = cv2.solvePnP(MODEL_POINTS, image_points, camera_matrix(width, height), None,
                               rvec0, tvec0, True, cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    rotation, _ = cv2.Rodrigues(rvec)
    return rotation_to_angles(rotation)


def matrix_pitch(matrix):
    """Pitch (degrees) of the rotation part of MediaPipe's 4x4 facial transformation matrix (rotation about the x axis).

    MediaPipe estimates the head pose itself (the pose of its canonical face model); it is a second, independent estimate next
    to the solvePnP angle above (tools/validate_head_pose.py, tools/head_angle_check.py).
    """
    r = np.asarray(matrix, dtype=np.float64)[:3, :3]
    r = r / np.linalg.norm(r[:, 0])           # the matrix contains a uniform scale
    return float(np.degrees(np.arctan2(r[2, 1], r[2, 2])))


@dataclass
class HeadEvent:
    kind: str
    start_ms: float
    duration_ms: float
    peak_deg: float      # largest forward deviation from the calibration pose during the event


class HeadTracker:
    """Takes the pitch frame by frame, calibrates the normal pose and reports head drops.

    A head drop is a forward pitch deviation of more than `drop_deg` degrees from the calibration pose that lasts at
    least `hold_s` seconds (the event is reported while the head is still down, like long eye closures).

    calibration_s: time at the start in which the normal pose is measured (median).
    gap_tolerance_s: short returns below the angle (noise) shorter than this do not end the drop.
    smooth_frames: the pitch is the median of the last frames (removes single-frame solvePnP jumps).

    When the head really falls forward (chin towards the chest) the face detector usually loses the face: in the live
    test of this project the face was missing for about 3.5 s in 9 of 10 trials, after a quick forward movement of 10 to
    20 degrees, so the angle never reached 20 degrees. A face that disappears right after a forward movement therefore
    counts as the head being down: if the last tracked forward deviation was at least `lost_min_deg` and it had risen by at
    least `lost_rise_deg` in the last `history_s` seconds, the head is treated as down for as long as the face is missing
    (at most `max_lost_s`), and a head drop is reported once that lasts `hold_s`. A face lost without such a movement
    (a hand, turning away) is not a head drop.
    """

    def __init__(self, calibration_s=3.0, drop_deg=20.0, hold_s=1.0, gap_tolerance_s=0.2, smooth_frames=3,
                 min_samples=10, lost_min_deg=5.0, lost_rise_deg=3.0, history_s=0.6, max_lost_s=15.0):
        self.calibration_s = calibration_s
        self.drop_deg = drop_deg
        self.hold_s = hold_s
        self.gap_tolerance_s = gap_tolerance_s
        self.smooth_frames = smooth_frames
        self.min_samples = min_samples
        self.lost_min_deg = lost_min_deg
        self.lost_rise_deg = lost_rise_deg
        self.history_s = history_s
        self.max_lost_s = max_lost_s
        self.reset()

    def reset(self):
        self.baseline = None
        self.deviation = None          # current forward deviation from the calibration pose (degrees)
        self.events = []
        self.drop_count = 0
        self._samples = []
        self._recent = deque(maxlen=self.smooth_frames)
        self._calibration_start_ms = None
        self._drop_start_ms = None
        self._last_down_ms = None
        self._last_seen_ms = None
        self._reported = False
        self._peak = 0.0
        self._history = deque()        # (timestamp_ms, deviation) of the last history_s seconds
        self._lost_drop = False        # the head is treated as down because the face disappeared after a forward movement
        self._lost_start_ms = None

    @property
    def is_calibrated(self):
        return self.baseline is not None

    @property
    def is_down(self):
        return self._drop_start_ms is not None

    def down_duration_s(self, timestamp_ms):
        return 0.0 if self._drop_start_ms is None else (timestamp_ms - self._drop_start_ms) / 1000.0

    def calibration_remaining_s(self, timestamp_ms):
        """Seconds of calibration still to go (0 once calibrated)."""
        if self.is_calibrated:
            return 0.0
        if self._calibration_start_ms is None:
            return self.calibration_s
        return max(0.0, self.calibration_s - (timestamp_ms - self._calibration_start_ms) / 1000.0)

    def update(self, timestamp_ms, pitch):
        """Processes one frame. pitch: head pitch in degrees, or None if there is no face. Returns the new events."""
        if pitch is None:
            self.deviation = None
            return self._face_lost(timestamp_ms)
        self._last_seen_ms = timestamp_ms
        self._recent.append(pitch)
        smooth = float(median(self._recent))
        if not self.is_calibrated:
            self._calibration_step(timestamp_ms, smooth)
            return []

        self.deviation = smooth - self.baseline
        self._lost_drop = False
        self._history.append((timestamp_ms, self.deviation))
        while self._history and timestamp_ms - self._history[0][0] > self.history_s * 1000:
            self._history.popleft()
        if self.deviation > self.drop_deg:
            if self._drop_start_ms is None:
                self._drop_start_ms = timestamp_ms
                self._reported = False
                self._peak = 0.0
            self._peak = max(self._peak, self.deviation)
            self._last_down_ms = timestamp_ms
            return self._maybe_report(timestamp_ms)
        if self._drop_start_ms is not None \
                and (timestamp_ms - self._last_down_ms) / 1000.0 > self.gap_tolerance_s:
            self._close()
        return []

    def _face_lost(self, timestamp_ms):
        """One frame without a face (see the class docstring for the rule)."""
        if self._lost_drop:                                   # already treated as down: still down
            if (timestamp_ms - self._lost_start_ms) / 1000.0 > self.max_lost_s:
                self._close()
                return []
            self._last_down_ms = timestamp_ms
            return self._maybe_report(timestamp_ms)
        if self._drop_start_ms is not None:                   # a tracked drop was in progress and the face disappeared
            self._lost_drop, self._lost_start_ms = True, timestamp_ms
            self._last_down_ms = timestamp_ms
            return self._maybe_report(timestamp_ms)
        if self._forward_movement_before_loss(timestamp_ms):  # nodded forward and the face disappeared
            self._drop_start_ms = timestamp_ms
            self._reported = False
            self._peak = self._history[-1][1]
            self._last_down_ms = timestamp_ms
            self._lost_drop, self._lost_start_ms = True, timestamp_ms
            return self._maybe_report(timestamp_ms)
        return []

    def _forward_movement_before_loss(self, timestamp_ms):
        if not self.is_calibrated or self._last_seen_ms is None or len(self._history) < 2:
            return False
        if (timestamp_ms - self._last_seen_ms) / 1000.0 > 0.3:      # only judged at the moment the face disappears
            return False
        last = self._history[-1][1]
        return last >= self.lost_min_deg and last - self._history[0][1] >= self.lost_rise_deg

    def finish(self):
        """Call when the video ends so that a head drop still in progress gets its final duration."""
        if self._drop_start_ms is not None:
            self._close()

    def _calibration_step(self, timestamp_ms, pitch):
        if self._calibration_start_ms is None:
            self._calibration_start_ms = timestamp_ms
        self._samples.append(pitch)
        if (timestamp_ms - self._calibration_start_ms) / 1000.0 >= self.calibration_s \
                and len(self._samples) >= self.min_samples:
            self.baseline = float(median(self._samples))

    def _maybe_report(self, timestamp_ms):
        if self._reported or (timestamp_ms - self._drop_start_ms) / 1000.0 + 0.001 < self.hold_s:
            return []
        self._reported = True
        self.drop_count += 1
        event = HeadEvent(HEAD_DROP, self._drop_start_ms, self.hold_s * 1000, self._peak)
        self.events.append(event)
        return [event]

    def _close(self):
        if self._reported and self.events:
            event = self.events[-1]
            event.duration_ms = max(event.duration_ms, self._last_down_ms - self._drop_start_ms)
            event.peak_deg = max(event.peak_deg, self._peak)
        self._drop_start_ms = None
        self._last_down_ms = None
        self._reported = False
        self._lost_drop = False
