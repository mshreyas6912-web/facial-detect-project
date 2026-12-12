"""Local web interface for uploaded and webcam-captured images."""

from __future__ import annotations

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from emotion_recognizer import EmotionRecognizer


@st.cache_resource
def load_recognizer() -> EmotionRecognizer:
    return EmotionRecognizer()


def main() -> None:
    st.set_page_config(
        page_title="Facial Expression Recognition",
        page_icon="🙂",
        layout="wide",
    )
    st.title("Facial Expression Recognition")
    st.caption(
        "Detect a face and estimate one of seven expressions from an image or "
        "a webcam capture."
    )

    try:
        recognizer = load_recognizer()
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as error:
        st.error(str(error))
        st.stop()

    mode = st.radio(
        "Choose an input",
        ("Upload image", "Webcam capture"),
        horizontal=True,
    )
    if mode == "Upload image":
        image_file = st.file_uploader(
            "Choose a face image",
            type=("jpg", "jpeg", "png", "bmp", "webp"),
        )
    else:
        image_file = st.camera_input("Take a picture with your webcam")

    if image_file is None:
        st.info("Upload an image or take a webcam picture to begin.")
        return

    try:
        with Image.open(image_file) as source:
            rgb_image = np.asarray(source.convert("RGB"))
        image_bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        predictions = recognizer.analyze(image_bgr)
    except (OSError, ValueError, cv2.error) as error:
        st.error(f"Could not process this image: {error}")
        return

    annotated = image_bgr.copy()
    for prediction in predictions:
        x, y, width, height = prediction.box
        cv2.rectangle(annotated, (x, y), (x + width, y + height), (89, 221, 175), 2)
        cv2.putText(
            annotated,
            f"{prediction.emotion} {prediction.confidence:.1f}%",
            (x, max(y - 10, 22)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (89, 221, 175),
            2,
            cv2.LINE_AA,
        )

    left, right = st.columns((3, 2), gap="large")
    with left:
        st.image(annotated, channels="BGR", width="stretch")
    with right:
        if not predictions:
            st.warning("No face detected. Try a clear, front-facing image.")
            return
        st.subheader("Predictions")
        for index, prediction in enumerate(predictions, start=1):
            st.metric(
                f"Face {index} - {prediction.emotion}",
                f"{prediction.confidence:.1f}%",
            )
            st.caption("Confidence")
        st.caption(
            "Expression labels are estimates from a FER2013-trained model, "
            "not facts about a person's internal state."
        )


if __name__ == "__main__":
    main()
