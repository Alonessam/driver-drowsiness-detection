"""PERCLOS: the percentage of time the eyes are closed within a sliding window (work package 4).

PERCLOS (PERcentage of eyelid CLOSure) is a long-established measure of drowsiness. Here the eyes count as closed in
a frame when the EAR is below the person's calibrated threshold (the same threshold as for blinks), and the window
is the last 60 seconds, as planned in the project proposal. Blinks are part of the closed time, so a person who blinks
slowly and often reaches a higher PERCLOS than one who blinks quickly.
"""
from collections import deque


class PerclosTracker:
    """Time-weighted closed-eye fraction over the last `window_s` seconds.

    window_s: length of the sliding window.
    min_window_s: the value is only given (not None) once at least this much observed time is in the window, so that
                  the first few seconds (one long blink = 100 %) cannot produce an alarm.
    max_dt_s: the time between two frames is counted at most this long, so a lost face does not count as open or
              closed time (frames without a face are skipped, not counted).
    """

    def __init__(self, window_s=60.0, min_window_s=20.0, max_dt_s=0.2):
        self.window_s = window_s
        self.min_window_s = min_window_s
        self.max_dt_s = max_dt_s
        self.reset()

    def reset(self):
        self._frames = deque()       # (timestamp_ms, dt_s, closed)
        self._closed_s = 0.0
        self._total_s = 0.0
        self._previous_ms = None

    def update(self, timestamp_ms, closed):
        """closed: True / False for a frame with a face (and a calibrated eye threshold), None otherwise."""
        dt = 0.0 if self._previous_ms is None else min((timestamp_ms - self._previous_ms) / 1000.0, self.max_dt_s)
        self._previous_ms = timestamp_ms
        if closed is not None and dt > 0:
            self._frames.append((timestamp_ms, dt, bool(closed)))
            self._total_s += dt
            if closed:
                self._closed_s += dt
        limit = timestamp_ms - self.window_s * 1000.0
        while self._frames and self._frames[0][0] < limit:
            _, old_dt, old_closed = self._frames.popleft()
            self._total_s -= old_dt
            if old_closed:
                self._closed_s -= old_dt

    @property
    def observed_s(self):
        return max(self._total_s, 0.0)

    @property
    def perclos(self):
        """Closed fraction (0-1) of the observed time in the window, or None while there is too little data."""
        if self._total_s < self.min_window_s:
            return None
        return min(max(self._closed_s / self._total_s, 0.0), 1.0)
