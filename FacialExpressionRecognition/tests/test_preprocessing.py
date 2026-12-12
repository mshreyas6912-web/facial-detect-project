import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from emotion_recognizer import IMAGE_SIZE, preprocess_face
from train_model import load_fer2013


class PreprocessFaceTests(unittest.TestCase):
    def test_preprocesses_grayscale_face_to_raw_model_input(self):
        face = np.full((90, 72), 128, dtype=np.uint8)

        result = preprocess_face(face)

        self.assertEqual(result.shape, (1, IMAGE_SIZE, IMAGE_SIZE, 1))
        self.assertEqual(result.dtype, np.float32)
        self.assertAlmostEqual(float(result[0, 0, 0, 0]), 128, places=5)

    def test_accepts_color_face_crop(self):
        face = np.zeros((64, 64, 3), dtype=np.uint8)

        result = preprocess_face(face)

        self.assertEqual(result.shape, (1, IMAGE_SIZE, IMAGE_SIZE, 1))

    def test_rejects_empty_face(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            preprocess_face(np.empty((0, 0), dtype=np.uint8))

    def test_loads_training_and_validation_rows_from_fer_csv(self):
        pixels = " ".join(["128"] * (IMAGE_SIZE * IMAGE_SIZE))
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "fer2013.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(("emotion", "pixels", "Usage"))
                writer.writerow((3, pixels, "Training"))
                writer.writerow((5, pixels, "PublicTest"))

            train_x, train_y, valid_x, valid_y = load_fer2013(csv_path)

        self.assertEqual(train_x.shape, (1, IMAGE_SIZE, IMAGE_SIZE, 1))
        self.assertEqual(valid_x.shape, (1, IMAGE_SIZE, IMAGE_SIZE, 1))
        self.assertEqual(train_y.tolist(), [3])
        self.assertEqual(valid_y.tolist(), [5])


if __name__ == "__main__":
    unittest.main()
