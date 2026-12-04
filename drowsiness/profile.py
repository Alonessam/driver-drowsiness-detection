"""Driver profile: the normal EAR of a rested driver, kept between drives (work package 5).

The eye threshold is a fraction of the driver's normal EAR. Measured in the first seconds of a drive it is only right if the
driver is rested at that moment. A profile made when the driver was fresh is used from the first frame of the next drives, so a
driver who is already tired when the system starts is judged against the fresh baseline. On the UTA-RLDD videos this raised the
time in which the PERCLOS rule alone sounds the alarm in the drowsy videos from 9.1 % to 14.1 % without any alarm in the alert
videos (tools/tune_perclos.py). The profile holds one number and a date, nothing else; it is stored in the `profiles` folder.
"""
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from .paths import ROOT

PROFILE_DIR = ROOT / "profiles"
MIN_EAR, MAX_EAR = 0.05, 0.60       # plausible normal EAR values; anything else in a file is ignored


def safe_name(name):
    """File name part of a profile name: letters, digits, '_' and '-' only, at most 40 characters."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", str(name).strip())[:40]
    return cleaned or "driver"


class DriverProfile:
    def __init__(self, name, folder=None):
        self.name = safe_name(name)
        self.path = Path(folder or PROFILE_DIR) / f"{self.name}.json"     # folder may be a str (bug found in WP7)

    def load(self):
        """The saved normal EAR (float), or None if there is no usable profile."""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            value = float(data["normal_ear"])
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return value if MIN_EAR <= value <= MAX_EAR else None

    def age_days(self):
        """Days since the profile was saved, or None if unknown."""
        try:
            saved = datetime.fromisoformat(json.loads(self.path.read_text(encoding="utf-8"))["saved"])
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return max((datetime.now() - saved).days, 0)

    def save(self, normal_ear):
        """Saves the normal EAR; returns the path."""
        value = float(normal_ear)
        if not MIN_EAR <= value <= MAX_EAR:
            raise ValueError(f"normal EAR {value:.3f} is outside the plausible range {MIN_EAR}-{MAX_EAR}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"name": self.name, "normal_ear": round(value, 4),
                                         "saved": datetime.now().isoformat(timespec="seconds")}, indent=1), encoding="utf-8")
        return self.path


LOW_RATIO = 0.80          # today's open-eye level below this fraction of the profile counts as a warning
STALE_DAYS = 30


def compare_with_profile(profile_ear, today_ear, low_ratio=LOW_RATIO):
    """A warning text if today's open-eye EAR is clearly lower than the saved one (tired eyes, or a profile that was made when the
    driver was already tired), otherwise None."""
    if today_ear < low_ratio * profile_ear:
        return f"eyes {100 * (1 - today_ear / profile_ear):.0f}% more closed than in your profile (tired?)"
    return None


class ProfileSession:
    """Driver profile handling of the application (nothing happens without a profile name).

    - With a saved profile its normal EAR is used from the first frame. During the first calibration_s seconds today's open-eye EAR is
      measured as well and compared with the profile (a warning is shown if it is clearly lower), and an old profile is reported.
    - Without a saved profile the first calibration is saved as the profile as soon as it is finished.
    - save() (the p key) stores the current calibration; reset() (the r key) drops the stored value for this drive.
    """

    def __init__(self, name, monitor, folder=None, calibration_s=3.0, stale_days=STALE_DAYS):
        self.profile = DriverProfile(name, folder) if name else None
        self.calibration_s = calibration_s
        self.pending_save = False
        self.status = ""
        self.warning = ""
        self._profile_ear = None
        self._today = []
        self._today_start_ms = None
        self._checked = True
        if self.profile and not monitor.sunglasses:
            value = self.profile.load()
            if value is not None:
                monitor.eyes.preset_normal_ear(value)
                self._profile_ear = value
                self._checked = False
                age = self.profile.age_days()
                self.status = f"loaded, normal EAR {value:.2f}"
                if age is not None and age > stale_days:
                    self.status += f", {age} days old (r then p renews it)"
            else:
                self.pending_save = True
                self.status = "new, saved after the calibration"

    def update(self, monitor, timestamp_ms, ear):
        """Called for every frame (ear: EAR of the frame or None)."""
        if not self.profile or monitor.sunglasses:
            return
        if not self._checked and ear is not None:
            if self._today_start_ms is None:
                self._today_start_ms = timestamp_ms
            self._today.append(ear)
            if (timestamp_ms - self._today_start_ms) / 1000.0 >= self.calibration_s and len(self._today) >= 10:
                self._checked = True
                self.warning = compare_with_profile(self._profile_ear, float(np.median(self._today))) or ""
        if self.pending_save and monitor.eyes.is_calibrated:
            self.save(monitor)

    def save(self, monitor):
        if not self.profile:
            return
        if monitor.sunglasses or not monitor.eyes.is_calibrated:
            self.status = "not saved (calibrate first)"
            return
        self.profile.save(monitor.eyes.normal_ear)
        self._profile_ear = monitor.eyes.normal_ear
        self.pending_save = False
        self._checked = True
        self.warning = ""
        self.status = f"saved, normal EAR {monitor.eyes.normal_ear:.2f}"

    def reset(self):
        if self.profile:
            self.pending_save = False
            self._checked = True
            self.warning = ""
            self.status = "recalibrated for this drive (p saves it)"

    def lines(self):
        """Text lines for the screen (a short status line and, if needed, a warning line)."""
        if not self.profile:
            return []
        lines = [f"Profile {self.profile.name}: {self.status}"]
        if self.warning:
            lines.append(f"WARNING: {self.warning}")
        return lines

    def line(self):
        """All lines in one text (None without a profile)."""
        lines = self.lines()
        return " | ".join(lines) if lines else None
