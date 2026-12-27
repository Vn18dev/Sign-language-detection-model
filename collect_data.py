"""Collect labeled, smoothed one- or two-hand landmarks from the webcam.

Run ``python collect_data.py``. Select a word with 1..9, hold its static pose
inside the guide, and press SPACE. Samples are captured at a limited rate so
one still pose does not flood the dataset with near-identical frames.
"""

import argparse
import csv
import os
import sys
import time
from collections import Counter
from pathlib import Path


def use_project_environment():
    """Restart under this project’s venv when launched by another Python."""
    project_dir = Path(__file__).resolve().parent
    if os.name == "nt":
        project_python = project_dir / ".venv" / "Scripts" / "python.exe"
    else:
        project_python = project_dir / ".venv" / "bin" / "python"

    if project_python.is_file() and Path(sys.executable).resolve() != project_python.resolve():
        os.execv(str(project_python), [str(project_python), str(Path(__file__).resolve()), *sys.argv[1:]])


use_project_environment()

import cv2
import numpy as np

import config
from hand_utils import HandDetector, LandmarkSmoother, landmarks_to_features, bounding_box


def load_existing():
    rows = []
    if config.DATASET_CSV.exists():
        with open(config.DATASET_CSV, newline="", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            next(reader, None)
            rows = [r for r in reader if len(r) == config.NUM_FEATURES + 1]
    return rows


def save(rows):
    config.DATASET_CSV.parent.mkdir(parents=True, exist_ok=True)
    header = [f"f{i}" for i in range(config.NUM_FEATURES)] + ["label"]
    with open(config.DATASET_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def generate_synthetic_dataset(samples_per_label=60):
    """Create deterministic placeholder data for software demonstrations only."""
    rng = np.random.default_rng(42)
    rows = []
    for idx, lbl in enumerate(config.LABELS):
        base = rng.normal(0.0, 0.35, size=config.NUM_FEATURES).astype(np.float32)
        base[idx * 5:(idx * 5) + 5] += 1.2
        for _ in range(samples_per_label):
            sample = base + rng.normal(0.0, 0.08, size=config.NUM_FEATURES).astype(np.float32)
            rows.append([f"{v:.6f}" for v in sample] + [lbl])
    save(rows)
    print(f"Generated {len(rows)} synthetic demo samples -> {config.DATASET_CSV}")


def main():
    ap = argparse.ArgumentParser(description="Collect sign-language landmark samples")
    ap.add_argument("--simulate", action="store_true",
                    help="Generate synthetic demo data without a webcam")
    ap.add_argument("--samples", type=int, default=60,
                    help="Samples per word when using --simulate (default: 60)")
    ap.add_argument("--fresh", action="store_true",
                    help="Start a new CSV in memory; the existing CSV is not loaded")
    args = ap.parse_args()
    if args.samples < 1:
        ap.error("--samples must be at least 1")
    if args.simulate:
        generate_synthetic_dataset(args.samples)
        return

    rows = [] if args.fresh else load_existing()
    print(f"Starting with {len(rows)} samples from {config.DATASET_CSV}")
    try:
        detector = HandDetector(static_image_mode=False, max_hands=config.CAMERA_MAX_HANDS,
                                require_mediapipe=True)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    if not cap.isOpened():
        detector.close()
        cap.release()
        raise SystemExit("Could not open the camera. Check CAMERA_INDEX and close other camera apps.")

    smoother = LandmarkSmoother()
    label_idx = 0
    recording = False
    last_sample_at = 0.0
    last_saved_count = len(rows)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            current = config.LABELS[label_idx]
            raw, handedness = detector.find(frame)
            hands = smoother.smooth(raw, handedness)

            if hands:
                for hand_idx, hand in enumerate(hands):
                    HandDetector.draw(frame, hand)
                    x1, y1, x2, y2 = bounding_box(hand, w, h, pad=12)
                    color = (77, 163, 255) if hand_idx == 0 else (90, 220, 150)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    side = (handedness[hand_idx]
                            if handedness and hand_idx < len(handedness) else f"Hand {hand_idx + 1}")
                    cv2.putText(frame, f"{side} tracked", (x1, max(88, y1 - 9)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                now = time.monotonic()
                if recording and now - last_sample_at >= config.SAMPLE_INTERVAL_SECONDS:
                    feats = landmarks_to_features(hands, handedness)
                    rows.append([f"{v:.6f}" for v in feats] + [current])
                    last_sample_at = now
            else:
                cv2.putText(frame, "No hand detected - move into the guide and improve lighting",
                            (12, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (70, 170, 255), 2)

            counts = Counter(r[-1] for r in rows)
            cv2.rectangle(frame, (0, 0), (w, 72), (25, 28, 36), -1)
            cv2.putText(frame, f"WORD: {current}", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
            state = "RECORDING" if recording else "PAUSED  |  SPACE to record"
            color = (80, 200, 120) if recording else (150, 160, 175)
            cv2.putText(frame, f"{state}   this word: {counts[current]}   total: {len(rows)}",
                        (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1)
            cv2.putText(frame, "1-9 word  |  SPACE pause  |  D undo 25  |  Q save",
                        (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1)
            cv2.imshow("Sign data collection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                recording = not recording
                last_sample_at = 0.0
            elif key == ord("d"):
                indices = [i for i, row in enumerate(rows) if row[-1] == current]
                for idx in reversed(indices[-25:]):
                    rows.pop(idx)
                print(f"Removed up to 25 samples for {current}.")
            else:
                ch = chr(key) if 32 <= key < 127 else ""
                if ch in config.COLLECT_KEYMAP:
                    label_idx = config.LABELS.index(config.COLLECT_KEYMAP[ch])
                    recording = False

            # Checkpoint periodically so an interrupted session keeps its progress.
            if len(rows) - last_saved_count >= 25:
                save(rows)
                last_saved_count = len(rows)
    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()

    save(rows)
    counts = Counter(r[-1] for r in rows)
    print(f"\nSaved {len(rows)} samples -> {config.DATASET_CSV}")
    for lbl in config.LABELS:
        print(f"  {lbl:<12} {counts.get(lbl, 0)}")


if __name__ == "__main__":
    main()
