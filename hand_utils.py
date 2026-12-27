"""
Shared hand-detection, feature-extraction, and operating-window helpers
for the Sign Language Detection project.
"""

from datetime import datetime, time, timedelta
import cv2
import numpy as np

import config


# ---------------------------------------------------------------------------
# Operating-window helpers (supports wrap-around windows like 22:00 -> 06:00)
# ---------------------------------------------------------------------------

def _window_bounds():
    start = time(config.ACTIVE_START_HOUR, config.ACTIVE_START_MIN)
    end = time(config.ACTIVE_END_HOUR, config.ACTIVE_END_MIN)
    return start, end


def window_label() -> str:
    start, end = _window_bounds()
    s_txt = datetime.combine(datetime.today(), start).strftime("%I:%M %p").lstrip("0")
    e_txt = datetime.combine(datetime.today(), end).strftime("%I:%M %p").lstrip("0")
    return f"{s_txt} - {e_txt}"


def is_active(now: datetime | None = None) -> bool:
    now = now or datetime.now()
    cur = now.time()
    start, end = _window_bounds()
    if start <= end:
        return start <= cur < end
    return cur >= start or cur < end


def time_until_change(now: datetime | None = None) -> timedelta:
    now = now or datetime.now()
    start, end = _window_bounds()
    active = is_active(now)
    target_t = end if active else start

    target_dt = datetime.combine(now.date(), target_t)
    if target_dt <= now:
        target_dt += timedelta(days=1)
    return target_dt - now


def fmt_delta(td: timedelta) -> str:
    total_sec = max(0, int(td.total_seconds()))
    hrs, rem = divmod(total_sec, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"


# ---------------------------------------------------------------------------
# Hand detection & feature extraction
# ---------------------------------------------------------------------------

class _LandmarkPoint:
    """Lightweight landmark point compatible with MediaPipe's .x, .y, .z interface."""
    def __init__(self, x: float, y: float, z: float = 0.0):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)


class _LandmarkList:
    """Wrapper providing `.landmark` list compatible with MediaPipe NormalizedLandmarkList."""
    def __init__(self, points):
        self.landmark = points


def _make_synthetic_hand(cx: float, cy: float, scale: float = 0.18, seed: int = 0) -> _LandmarkList:
    """Creates a plausible 21-point hand skeleton for simulation fallback."""
    rng = np.random.default_rng(seed)
    base_offsets = [
        (0.0, 0.35),
        (-0.18, 0.25), (-0.28, 0.12), (-0.34, -0.02), (-0.38, -0.14),
        (-0.12, 0.05), (-0.14, -0.14), (-0.15, -0.28), (-0.16, -0.40),
        (0.0, 0.03), (0.0, -0.17), (0.0, -0.32), (0.0, -0.45),
        (0.12, 0.06), (0.14, -0.13), (0.15, -0.27), (0.16, -0.38),
        (0.24, 0.12), (0.28, -0.03), (0.31, -0.15), (0.33, -0.25),
    ]
    pts = []
    for ox, oy in base_offsets:
        jitter = rng.normal(0.0, 0.005, size=3)
        pts.append(_LandmarkPoint(
            np.clip(cx + ox * scale + jitter[0], 0.02, 0.98),
            np.clip(cy + oy * scale + jitter[1], 0.02, 0.98),
            float(jitter[2]),
        ))
    return _LandmarkList(pts)


class HandDetector:
    """
    Wraps MediaPipe Hands with an automatic OpenCV contour fallback
    when MediaPipe is not installed (for simulation/testing).
    """

    def __init__(self, static_image_mode: bool = False, max_hands: int = 2,
                 require_mediapipe: bool = False):
        self._mp_hands = None
        self._mp_draw = None
        self._hands = None
        try:
            import mediapipe as mp
            self._mp_hands = mp.solutions.hands
            self._mp_draw = mp.solutions.drawing_utils
            self._hands = self._mp_hands.Hands(
                static_image_mode=static_image_mode,
                max_num_hands=max_hands,
                min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
                min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
            )
        except Exception as exc:
            self._hands = None
            if require_mediapipe:
                if "mp" in locals() and not hasattr(mp, "solutions"):
                    detail = (
                        f"MediaPipe {getattr(mp, '__version__', 'unknown')} is installed, "
                        "but it does not provide the legacy mp.solutions API used here. "
                    )
                else:
                    detail = "MediaPipe is missing or failed during import. "
                raise RuntimeError(
                    detail + "Activate the project environment, then run "
                    "`python -m pip install -r requirements.txt`. "
                    "Live collection requires the real MediaPipe tracker."
                ) from exc

    @property
    def using_mediapipe(self) -> bool:
        return self._hands is not None

    def find(self, frame_bgr):
        """
        Returns (landmarks_list, handedness_list) or (None, None) if no hands found.
        """
        if self._hands is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            res = self._hands.process(rgb)
            if not res.multi_hand_landmarks:
                return None, None
            handedness = []
            if res.multi_handedness:
                for h_info in res.multi_handedness:
                    handedness.append(h_info.classification[0].label)
            else:
                handedness = ["Right"] * len(res.multi_hand_landmarks)
            return list(res.multi_hand_landmarks), handedness

        # Pure-OpenCV simulation fallback when MediaPipe is unavailable
        return self._fallback_find(frame_bgr)

    @staticmethod
    def _fallback_find(frame_bgr):
        h, w = frame_bgr.shape[:2]
        ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        skin_mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid = [c for c in contours if cv2.contourArea(c) > 1200]
        if not valid:
            return None, None
        valid = sorted(valid, key=cv2.contourArea, reverse=True)[:2]
        landmarks_list = []
        handedness_list = []
        for idx, cnt in enumerate(valid):
            x, y, bw, bh = cv2.boundingRect(cnt)
            cx = (x + bw / 2.0) / float(max(1, w))
            cy = (y + bh / 2.0) / float(max(1, h))
            scale = max(bw / float(max(1, w)), bh / float(max(1, h)))
            landmarks_list.append(_make_synthetic_hand(cx, cy, scale=max(0.12, scale), seed=idx))
            handedness_list.append("Right" if idx == 0 else "Left")
        return landmarks_list, handedness_list

    @staticmethod
    def draw(frame_bgr, landmarks_or_list):
        """Draws hand landmarks onto frame_bgr. Accepts either one hand or a list of hands."""
        if landmarks_or_list is None:
            return
        hands = landmarks_or_list if isinstance(landmarks_or_list, (list, tuple)) else [landmarks_or_list]
        h, w = frame_bgr.shape[:2]

        # Try MediaPipe drawing first if available and compatible
        try:
            import mediapipe as mp
            mp_draw = mp.solutions.drawing_utils
            mp_hands = mp.solutions.hands
            for hand_lms in hands:
                mp_draw.draw_landmarks(frame_bgr, hand_lms, mp_hands.HAND_CONNECTIONS)
            return
        except Exception:
            pass

        # Fallback skeleton drawing
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (0, 9), (9, 10), (10, 11), (11, 12),
            (0, 13), (13, 14), (14, 15), (15, 16),
            (0, 17), (17, 18), (18, 19), (19, 20),
            (5, 9), (9, 13), (13, 17),
        ]
        for hand_lms in hands:
            pts = hand_lms.landmark
            px_pts = [(int(p.x * w), int(p.y * h)) for p in pts]
            for a, b in connections:
                if a < len(px_pts) and b < len(px_pts):
                    cv2.line(frame_bgr, px_pts[a], px_pts[b], (200, 220, 255), 2)
            for px, py in px_pts:
                cv2.circle(frame_bgr, (px, py), 4, (77, 163, 255), -1)

    def close(self):
        if self._hands is not None:
            self._hands.close()
            self._hands = None


class LandmarkSmoother:
    """Reduce frame-to-frame landmark jitter without changing feature geometry."""

    def __init__(self, alpha: float | None = None):
        self.alpha = float(config.LANDMARK_SMOOTHING if alpha is None else alpha)
        self._previous = {}

    def smooth(self, landmarks_list, handedness_list=None):
        if not landmarks_list:
            self._previous.clear()
            return None

        result = []
        current_keys = set()
        for idx, hand in enumerate(landmarks_list):
            side = (str(handedness_list[idx]).lower()
                    if handedness_list and idx < len(handedness_list) else f"hand{idx}")
            current_keys.add(side)
            raw = np.asarray([[p.x, p.y, p.z] for p in hand.landmark], dtype=np.float32)
            previous = self._previous.get(side)
            filtered = raw if previous is None or previous.shape != raw.shape else (
                self.alpha * raw + (1.0 - self.alpha) * previous
            )
            self._previous[side] = filtered
            result.append(_LandmarkList([_LandmarkPoint(*point) for point in filtered]))

        # Do not allow an old position to reappear after the hand leaves the frame.
        self._previous = {key: value for key, value in self._previous.items() if key in current_keys}
        return result


def landmarks_to_features(landmarks_list, handedness_list=None) -> np.ndarray:
    """
    Converts up to 2 detected hands (21 landmarks x 3 coords = 63 each)
    into a normalized 126-feature vector matching config.NUM_FEATURES.
    """
    feats = np.zeros(config.NUM_FEATURES, dtype=np.float32)
    if not landmarks_list:
        return feats

    handedness_list = handedness_list or ["Right"] * len(landmarks_list)
    used_slots = set()

    for idx, hand_lms in enumerate(landmarks_list[:2]):
        label = str(handedness_list[idx]).lower() if idx < len(handedness_list) else "right"
        slot = 0 if ("left" in label and 0 not in used_slots) else (1 if 1 not in used_slots else 0)
        used_slots.add(slot)

        pts = hand_lms.landmark
        wx, wy, wz = pts[0].x, pts[0].y, pts[0].z
        coords = np.array([[p.x - wx, p.y - wy, p.z - wz] for p in pts], dtype=np.float32)
        max_val = float(np.max(np.abs(coords))) or 1.0
        coords /= max_val

        offset = slot * 63
        feats[offset:offset + 63] = coords.flatten()[:63]

    return feats


def bounding_box(landmarks, w: int, h: int, pad: int = 16):
    """Returns clamped (x1, y1, x2, y2) bounding box for a single hand's landmarks."""
    xs = [int(p.x * w) for p in landmarks.landmark]
    ys = [int(p.y * h) for p in landmarks.landmark]
    x1 = max(0, min(xs) - pad)
    y1 = max(0, min(ys) - pad)
    x2 = min(w, max(xs) + pad)
    y2 = min(h, max(ys) + pad)
    return x1, y1, x2, y2


def generate_synthetic_sign_image(label: str = "HELLO", width: int = 640, height: int = 480) -> np.ndarray:
    """Creates a synthetic hand-sign image for simulation/testing without a camera."""
    img = np.full((height, width, 3), (28, 32, 42), dtype=np.uint8)
    seed = sum(ord(c) for c in label) % 100
    # Draw a skin-toned palm + 5 fingers so both MediaPipe and fallback detect a hand
    cx, cy = width // 2, int(height * 0.58)
    skin = (145, 175, 220)  # BGR within YCrCb skin range
    cv2.ellipse(img, (cx, cy), (55, 68), 0, 0, 360, skin, -1)
    finger_angles = [-45, -20, 0, 20, 42]
    for i, ang in enumerate(finger_angles):
        rad = np.deg2rad(ang - 90 + (seed % 5 - 2) * 3)
        length = 95 if i != 0 else 75
        x2 = int(cx + np.cos(rad) * length)
        y2 = int(cy - 30 + np.sin(rad) * length)
        cv2.line(img, (cx + (i - 2) * 18, cy - 35), (x2, y2), skin, 18)
    cv2.putText(img, f"SIM SIGN: {label}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 230, 245), 2)
    return img
