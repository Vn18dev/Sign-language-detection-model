"""Streamlit interface for image-based sign-language recognition."""

from datetime import datetime
from pathlib import Path

import cv2
import joblib
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

import config
import hand_utils
from hand_utils import HandDetector, bounding_box, landmarks_to_features


MODEL_CANDIDATES = (
    config.MODEL_PATH,
    config.BASE_DIR / "sign_model.joblib",
)


@st.cache_resource
def load_model(model_path: str):
    return joblib.load(model_path)


def available_model_path() -> Path | None:
    return next((path for path in MODEL_CANDIDATES if path.is_file()), None)


def main():
    st.set_page_config(page_title="Sign Language Recognition", page_icon="🤟")
    st.title("Sign Language Recognition")
    st.write(
        "Take a hand-sign photo with your camera or upload an image. "
        "This model recognizes static poses, not movement-based signs."
    )

    now = datetime.now()
    if not hand_utils.is_active(now):
        remaining = hand_utils.fmt_delta(hand_utils.time_until_change(now))
        st.warning(
            f"Recognition is available between {hand_utils.window_label()}. "
            f"It unlocks in {remaining}."
        )
        st.stop()

    model_path = available_model_path()
    if model_path is None:
        st.error(
            "The trained model bundle was not found. Add "
            "`models/sign_model.joblib` or `sign_model.joblib` to the project."
        )
        st.stop()

    bundle = load_model(str(model_path))
    pipeline = bundle["pipeline"]
    labels = list(bundle["labels"])
    algorithm = bundle.get("algorithm", "model")
    test_accuracy = bundle.get("test_accuracy")
    accuracy_text = (
        f" | test accuracy {test_accuracy:.1%}"
        if test_accuracy is not None
        else ""
    )
    st.caption(
        f"Model: {algorithm} | {len(labels)} labels{accuracy_text} "
        f"| recognition window: {hand_utils.window_label()}"
    )

    source = st.radio(
        "Image source",
        ("Camera", "Upload"),
        horizontal=True,
    )
    if source == "Camera":
        image_file = st.camera_input("Take a picture of a hand sign")
    else:
        image_file = st.file_uploader(
            "Choose an image",
            type=("jpg", "jpeg", "png", "bmp", "webp"),
        )

    if image_file is None:
        return

    try:
        rgb_image = np.asarray(Image.open(image_file).convert("RGB"))
    except (UnidentifiedImageError, OSError):
        st.error("This image could not be opened. Try another image file.")
        return

    frame = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    annotated = frame.copy()
    detector = HandDetector(
        static_image_mode=True,
        max_hands=config.CAMERA_MAX_HANDS,
        require_mediapipe=True,
    )
    try:
        landmarks_list, handedness_list = detector.find(frame)
    finally:
        detector.close()

    if landmarks_list is None:
        st.image(annotated, channels="BGR", use_container_width=True)
        st.warning("No hand was detected. Try a clearer, well-lit photo.")
        return

    HandDetector.draw(annotated, landmarks_list)
    height, width = annotated.shape[:2]
    for landmarks in landmarks_list:
        x1, y1, x2, y2 = bounding_box(landmarks, width, height)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 163, 77), 2)

    features = landmarks_to_features(landmarks_list, handedness_list).reshape(1, -1)
    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(features)[0]
    else:
        prediction = pipeline.predict(features)[0]
        probabilities = np.array(
            [1.0 if label == prediction else 0.0 for label in labels]
        )
    ranked = sorted(
        zip(labels, probabilities),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    label, confidence = ranked[0]

    image_column, result_column = st.columns((3, 2))
    with image_column:
        st.image(annotated, channels="BGR", use_container_width=True)
    with result_column:
        st.subheader(label.replace("_", " "))
        st.metric("Confidence", f"{confidence:.1%}")
        if confidence < config.CONFIDENCE_THRESHOLD:
            st.info("Low confidence. Try a clearer photo with the hand in view.")
        st.markdown("**Top predictions**")
        for candidate, probability in ranked[:3]:
            st.progress(
                float(probability),
                text=f"{candidate.replace('_', ' ')} — {probability:.1%}",
            )

        hands = ", ".join(handedness_list or []) or "Unknown"
        st.caption(f"Detected hand(s): {hands}")


if __name__ == "__main__":
    main()
