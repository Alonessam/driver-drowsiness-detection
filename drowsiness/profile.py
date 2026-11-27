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
        self.path = (folder or PROFILE_DIR) / f"{self.name}.json"

    def load(self):
        """The saved normal EAR (float), or None if there is no usable profile."""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            value = float(data["normal_ear"])
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return value if MIN_EAR <= value <= MAX_EAR else None

    def save(self, normal_ear):
        """Saves the normal EAR; returns the path."""
        value = float(normal_ear)
        if not MIN_EAR <= value <= MAX_EAR:
            raise ValueError(f"normal EAR {value:.3f} is outside the plausible range {MIN_EAR}-{MAX_EAR}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"name": self.name, "normal_ear": round(value, 4),
                                         "saved": datetime.now().isoformat(timespec="seconds")}, indent=1), encoding="utf-8")
        return self.path
