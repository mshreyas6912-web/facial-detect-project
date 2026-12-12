"""Face detection and CNN-based emotion prediction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_SIZE = 48
EMOTION_LABELS = (
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral",
)
TRAINED_MODEL_PATH = Path("model/emotion_cnn.keras")
PRETRAINED_MODEL_PATH = Path("model/emotion_model_quantized.tflite")


@dataclass(frozen=True)
class EmotionPrediction:
    box: tuple[int, int, int, int]
    emotion: str
    confidence: float


def preprocess_face(
    face: np.ndarray,
    image_size: tuple[int, int] = (IMAGE_SIZE, IMAGE_SIZE),
) -> np.ndarray:
    """Denoise and resize a face crop to raw grayscale pixels for the CNN."""
    if face is None or face.size == 0:
        raise ValueError("The face image is empty.")
    if face.ndim == 3:
        face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    if face.ndim != 2:
        raise ValueError("Expected a grayscale or BGR face image.")

    height, width = image_size
    denoised = cv2.GaussianBlur(face, (3, 3), 0)
    resized = cv2.resize(
        denoised,
        (width, height),
        interpolation=cv2.INTER_AREA,
    )
    return resized.astype(np.float32).reshape(1, height, width, 1)


class EmotionRecognizer:
    """Detect faces with OpenCV and classify them with a trained or pretrained CNN."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        if model_path is None:
            model_file = next(
                (
                    candidate
                    for candidate in (TRAINED_MODEL_PATH, PRETRAINED_MODEL_PATH)
                    if candidate.is_file()
                ),
                None,
            )
        else:
            model_file = Path(model_path)

        if model_file is None or not model_file.is_file():
            raise FileNotFoundError(
                "No emotion model found. Place the pretrained model at "
                f"{PRETRAINED_MODEL_PATH.resolve()} or train one with "
                "'python train_model.py --csv dataset/fer2013.csv'."
            )

        try:
            import tensorflow as tf
        except ImportError as error:
            raise ImportError(
                "TensorFlow is required. Install project dependencies with "
                "'python -m pip install -r requirements.txt'."
            ) from error

        self.is_tflite = model_file.suffix.lower() == ".tflite"
        self.model = None
        self.interpreter = None
        if self.is_tflite:
            self.interpreter = tf.lite.Interpreter(model_path=str(model_file))
            self.interpreter.allocate_tensors()
            self.input_details = self.interpreter.get_input_details()[0]
            self.output_details = self.interpreter.get_output_details()[0]
            input_shape = tuple(int(value) for value in self.input_details["shape"])
        else:
            self.model = tf.keras.models.load_model(model_file, compile=False)
            input_shape = tuple(int(value) for value in self.model.input_shape)

        if len(input_shape) != 4 or input_shape[0] != 1 or input_shape[3] != 1:
            raise ValueError(
                f"Expected model input shape (1, height, width, 1), got {input_shape}."
            )
        self.image_size = (input_shape[1], input_shape[2])

        cascade_path = (
            Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        )
        self.face_detector = cv2.CascadeClassifier(str(cascade_path))
        if self.face_detector.empty():
            raise RuntimeError(f"Could not load OpenCV face detector: {cascade_path}")

    def _face_input(self, face: np.ndarray) -> np.ndarray:
        image = preprocess_face(face, self.image_size)
        if not self.is_tflite:
            return image

        image = (image / 127.5) - 1.0
        input_dtype = self.input_details["dtype"]
        if np.issubdtype(input_dtype, np.integer):
            scale, zero_point = self.input_details["quantization"]
            if scale == 0:
                raise ValueError("The quantized model has an invalid input scale.")
            limits = np.iinfo(input_dtype)
            image = np.clip(np.round(image / scale + zero_point), limits.min, limits.max)
        return image.astype(input_dtype)

    def _predict(self, face: np.ndarray) -> np.ndarray:
        face_input = self._face_input(face)
        if self.is_tflite:
            self.interpreter.set_tensor(self.input_details["index"], face_input)
            self.interpreter.invoke()
            scores = self.interpreter.get_tensor(self.output_details["index"])
            if np.issubdtype(scores.dtype, np.integer):
                scale, zero_point = self.output_details["quantization"]
                if scale == 0:
                    raise ValueError("The quantized model has an invalid output scale.")
                scores = (scores.astype(np.float32) - zero_point) * scale
        else:
            scores = self.model.predict(face_input, verbose=0)

        scores = np.asarray(scores, dtype=np.float32)
        if scores.shape != (1, len(EMOTION_LABELS)):
            raise ValueError(
                "The model must return seven emotion scores for each face; "
                f"received shape {scores.shape}."
            )
        if not np.isfinite(scores).all():
            raise ValueError("The model returned non-finite emotion scores.")
        return scores[0]

    @staticmethod
    def _square_crop(
        gray: np.ndarray,
        box: tuple[int, int, int, int],
    ) -> np.ndarray:
        x, y, width, height = box
        side = max(width, height)
        left = x + (width - side) // 2
        top = y + (height - side) // 2
        right = left + side
        bottom = top + side

        pad_left = max(0, -left)
        pad_top = max(0, -top)
        pad_right = max(0, right - gray.shape[1])
        pad_bottom = max(0, bottom - gray.shape[0])
        if pad_left or pad_top or pad_right or pad_bottom:
            gray = cv2.copyMakeBorder(
                gray,
                pad_top,
                pad_bottom,
                pad_left,
                pad_right,
                cv2.BORDER_REPLICATE,
            )
        left += pad_left
        top += pad_top
        return gray[top : top + side, left : left + side]

    def analyze(self, image_bgr: np.ndarray) -> list[EmotionPrediction]:
        """Return a prediction for every detected face in a BGR image."""
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("The input image is empty or could not be decoded.")
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("Expected a three-channel BGR image.")

        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
        )

        predictions: list[EmotionPrediction] = []
        for x, y, width, height in faces:
            box = (int(x), int(y), int(width), int(height))
            scores = self._predict(self._square_crop(gray, box))
            class_index = int(np.argmax(scores))
            predictions.append(
                EmotionPrediction(
                    box=box,
                    emotion=EMOTION_LABELS[class_index],
                    confidence=float(scores[class_index]) * 100.0,
                )
            )
        return predictions
