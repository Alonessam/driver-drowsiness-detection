"""Rule-based fatigue decision (work package 4): Normal / Attention / Fatigued.

The rules are the ones of the project proposal; the PERCLOS thresholds were adjusted in work package 5 (tools/tune_perclos.py):
  FATIGUED (audible alarm): eyes closed longer than 1.5 s, or PERCLOS above 20 %, or a head drop.
  ATTENTION (visual warning): 3 or more yawns in the last 5 minutes, or PERCLOS above 15 %.
  NORMAL: none of the above.
Combining several indicators in one rule set avoids that a single noisy measurement decides alone.
"""
from dataclasses import dataclass

NORMAL = "NORMAL"
ATTENTION = "ATTENTION"
FATIGUED = "FATIGUED"


@dataclass(frozen=True)
class Decision:
    state: str
    reasons: tuple = ()

    @property
    def alarm(self):
        """True if the audible alarm must sound."""
        return self.state == FATIGUED


class DecisionEngine:
    """Turns the indicators of one frame into a state.

    perclos_attention / perclos_fatigue: PERCLOS thresholds (fractions, 0.15 and 0.20; the proposal started with 0.10 and
                    0.15, see README: with them talking drivers caused more than 1 alarm per minute).
    yawns_attention: number of yawns in the last 5 minutes for ATTENTION.
    hold_s: FATIGUED is kept this long after the last cause ended, so the alarm does not stutter when the eyes
            open for a moment.
    """

    def __init__(self, perclos_attention=0.15, perclos_fatigue=0.20, yawns_attention=3, hold_s=1.5):
        self.perclos_attention = perclos_attention
        self.perclos_fatigue = perclos_fatigue
        self.yawns_attention = yawns_attention
        self.hold_s = hold_s
        self.reset()

    def reset(self):
        self._last_fatigue_ms = None

    def update(self, timestamp_ms, eyes_closed_long, perclos, recent_yawns, head_down, calibrating=False):
        """Indicators of one frame -> Decision.

        eyes_closed_long: the eyes have been closed for longer than the long-closure limit and are still closed.
        perclos: PERCLOS fraction (0-1) or None if not available.
        recent_yawns: yawns in the last 5 minutes.
        head_down: a head drop is in progress (forward more than 20 degrees for at least 1 s).
        """
        if calibrating:
            return Decision(NORMAL, ("calibrating",))
        fatigue = []
        if eyes_closed_long:
            fatigue.append("eyes closed > 1.5 s")
        if perclos is not None and perclos > self.perclos_fatigue:
            fatigue.append(f"PERCLOS {perclos * 100:.1f}% > {self.perclos_fatigue * 100:.0f}%")
        if head_down:
            fatigue.append("head drop")
        if fatigue:
            self._last_fatigue_ms = timestamp_ms
            return Decision(FATIGUED, tuple(fatigue))
        if self._last_fatigue_ms is not None and (timestamp_ms - self._last_fatigue_ms) / 1000.0 < self.hold_s:
            return Decision(FATIGUED, ("recent fatigue sign",))

        attention = []
        if recent_yawns >= self.yawns_attention:
            attention.append(f"{recent_yawns} yawns in 5 min")
        if perclos is not None and perclos > self.perclos_attention:
            attention.append(f"PERCLOS {perclos * 100:.1f}% > {self.perclos_attention * 100:.0f}%")
        if attention:
            return Decision(ATTENTION, tuple(attention))
        return Decision(NORMAL)
