"""Small helpers shared by the evaluation tools."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from yawddplus import load_segments  # noqa: E402


def load_yawn_labels():
    """YawDD+ labels with lower-case keys ('mirror/<video name>')."""
    return {key.lower(): value for key, value in load_segments().items()}
