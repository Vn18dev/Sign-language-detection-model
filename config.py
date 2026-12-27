"""
Central configuration for the Sign Language Detection project.
Change the words, the operating hours or the thresholds here only.
"""

from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

DATASET_CSV = DATA_DIR / "landmarks.csv"
MODEL_PATH = MODEL_DIR / "sign_model.joblib"
CONFUSION_PNG = MODEL_DIR / "confusion_matrix.png"

for _d in (DATA_DIR, MODEL_DIR, ASSETS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# Vocabulary - the "known words of your choice"
# Keep these to STATIC shapes; the two-hand landmark layout supports signs
# that use either one hand or both hands.
# ----------------------------------------------------------------------------
LABELS = [
    "HELLO",
    "YES",
    "NO",
    "THANK_YOU",
    "PLEASE",
    "HELP",
    "STOP",
    "I_LOVE_YOU",
    "SORRY",
]

# Key pressed during collection -> label. 1..9 maps onto LABELS order.
COLLECT_KEYMAP = {str(i + 1): lbl for i, lbl in enumerate(LABELS)}

# ----------------------------------------------------------------------------
# Operating window (24-hour clock). The app only performs recognition
# between START and END. Windows that wrap past midnight are supported
# (e.g. START=22, END=6).
# ----------------------------------------------------------------------------
ACTIVE_START_HOUR = 18   # 6:00 PM
ACTIVE_START_MIN = 0
ACTIVE_END_HOUR = 22     # 10:00 PM
ACTIVE_END_MIN = 0

# ----------------------------------------------------------------------------
# Recognition behaviour
# ----------------------------------------------------------------------------
NUM_FEATURES = 126             # fixed two-slot layout; live collection uses one hand
MIN_DETECTION_CONFIDENCE = 0.65
MIN_TRACKING_CONFIDENCE = 0.65
# Keep the camera workload modest while retaining enough detail for hand landmarks.
CAMERA_MAX_HANDS = 2
LANDMARK_SMOOTHING = 0.65  # higher values favor the newest observation
SAMPLE_INTERVAL_SECONDS = 0.12
CONFIDENCE_THRESHOLD = 0.70   # below this the prediction is shown as "unsure"
SMOOTHING_WINDOW = 12         # frames of majority voting in live mode
STABLE_FRAMES_TO_COMMIT = 10  # frames a word must hold before it joins the sentence

CAMERA_INDEX = 0
FRAME_WIDTH = 960
FRAME_HEIGHT = 540

# ----------------------------------------------------------------------------
# Theme
# ----------------------------------------------------------------------------
BG = "#12151c"
PANEL = "#1b2029"
ACCENT = "#4da3ff"
OK = "#38c172"
WARN = "#f0a500"
DANGER = "#e3506b"
TEXT = "#e8ecf3"
MUTED = "#8b93a3"
