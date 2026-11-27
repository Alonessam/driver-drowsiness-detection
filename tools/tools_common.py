"""Small helpers shared by the evaluation and test tools."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from yawddplus import load_segments  # noqa: E402

DEFAULT_PARTICIPANT = "developer"


def load_yawn_labels():
    """YawDD+ labels with lower-case keys ('mirror/<video name>')."""
    return {key.lower(): value for key, value in load_segments().items()}


def ask(prompt, default=""):
    """input() that shows the prompt on standard output (the batch menus redirect standard error to a log file, which would
    hide the prompt); returns the default if there is no console to ask."""
    print(prompt, end="", flush=True)
    try:
        answer = input().strip()
    except EOFError:
        print()
        return default
    return answer or default


def clean_participant(name):
    """A short code for the result files: letters, digits, '_' and '-' only."""
    cleaned = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in str(name).strip())[:30]
    return cleaned or DEFAULT_PARTICIPANT


def append_results(path, header, rows):
    """Appends rows to a result CSV. `header` ends with the column "participant". A file written before that column existed gets
    it added (the rows belong to the developer), so old and new results stay in one file."""
    path = Path(path)
    if path.exists():
        with open(path, encoding="utf-8-sig", newline="") as f:
            existing = list(csv.reader(f))
        if existing and "participant" not in existing[0]:
            with open(path, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(existing[0] + ["participant"])
                w.writerows([row + [DEFAULT_PARTICIPANT] for row in existing[1:]])
    is_new = not path.exists()
    with open(path, "a", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        if is_new:
            w.writerow(header)
        w.writerows(rows)
