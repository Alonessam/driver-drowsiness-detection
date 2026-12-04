"""Session log: every detected event with its time is written to a CSV file (numbers and text only, no images)."""
import csv
from datetime import datetime
from pathlib import Path

from .paths import ROOT


def default_log_path():
    return ROOT / "logs" / f"session_{datetime.now():%Y%m%d_%H%M%S}.csv"


class SessionLog:
    """Appends rows time_s, event, detail, state to a CSV file; the file is flushed after every row."""

    HEADER = ["time_s", "event", "detail", "state"]

    def __init__(self, path=None):
        self.path = Path(path) if path else default_log_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "w", newline="", encoding="utf-8-sig")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self.HEADER)
        self._file.flush()
        self.rows = 0

    def write(self, time_s, event, detail="", state=""):
        self._writer.writerow([f"{time_s:.2f}", event, detail, state])
        self._file.flush()
        self.rows += 1

    def close(self):
        if not self._file.closed:
            self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
