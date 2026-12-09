import sys
from pathlib import Path

from PySide6.QtGui import QMovie

# PyInstaller uses sys._MEIPASS to unpack bundled data (assets, models).
if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys._MEIPASS)
else:
    BASE_DIR = Path(__file__).resolve().parent.parent.parent

MODEL_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
TIMO_DIR = ASSETS_DIR / "timo"
FONTS_DIR = ASSETS_DIR / "fonts"

LANDMARKER_PATH = MODEL_DIR / "face_landmarker.task"
IMAGE_MODEL_PATH = MODEL_DIR / "image_model.pt"
TABULAR_MODEL_PATH = MODEL_DIR / "tabular_model.json"

STATE_FILE = Path.home() / ".timo_state.json"

FOCUS_OPTIONS = [15, 25, 45, 60]
BREAK_OPTIONS = [5, 10, 15]
SAMPLE_TASKS = [
    "Outline the introduction",
    "Reply to two emails",
    "Tidy the reading list",
]

DIALOGUES = {
    "focused": [
        "Keep it up!",
        "You're in the zone!",
        "Nice focus.",
        "Great job!",
        "Let's go!",
    ],
    "distracted_1": [
        "Eyes on the screen!",
        "Lost in thought?",
        "Let's get back to it.",
    ],
    "distracted_2": [
        "That's the second time...",
        "Focus! You were doing so well.",
        "I see you looking away.",
    ],
    "away": [
        "Where did you go?",
        "I'll be here when you get back.",
        "Taking a break?",
    ],
}

_complete_ms = None


def complete_gif_path():
    for name in ("complete.gif", "compleat.gif"):
        path = ASSETS_DIR / name
        if path.exists():
            return path
    return None


def complete_gif_ms():
    global _complete_ms
    if _complete_ms is None:
        total = 0
        path = complete_gif_path()
        if path is not None:
            movie = QMovie(str(path))
            for i in range(max(0, movie.frameCount())):
                movie.jumpToFrame(i)
                total += max(10, movie.nextFrameDelay())
        _complete_ms = int(min(3500, max(1000, total))) if total else 1500
    return _complete_ms
