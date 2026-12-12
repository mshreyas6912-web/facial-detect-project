"""Train the project CNN using the FER2013 CSV dataset."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from emotion_recognizer import EMOTION_LABELS, IMAGE_SIZE


def load_fer2013(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load FER2013 rows into training and PublicTest validation arrays."""
    train_images: list[np.ndarray] = []
    train_labels: list[int] = []
    valid_images: list[np.ndarray] = []
    valid_labels: list[int] = []

    with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required_columns = {"emotion", "pixels", "Usage"}
        if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                "Expected FER2013 CSV columns: emotion, pixels, and Usage."
            )

        for row_number, row in enumerate(reader, start=2):
            try:
                label = int(row["emotion"])
                pixels = np.fromstring(row["pixels"], sep=" ", dtype=np.uint8)
                usage = row["Usage"].strip()
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid FER2013 data on row {row_number}.") from error

            if not 0 <= label < len(EMOTION_LABELS):
                raise ValueError(
                    f"Emotion label out of range on row {row_number}: {label}."
                )
            if pixels.size != IMAGE_SIZE * IMAGE_SIZE:
                raise ValueError(
                    f"Expected 2304 pixel values on row {row_number}; "
                    f"received {pixels.size}."
                )

            image = pixels.reshape(IMAGE_SIZE, IMAGE_SIZE)
            image = cv2.GaussianBlur(image, (3, 3), 0)
            if usage == "Training":
                train_images.append(image)
                train_labels.append(label)
            elif usage == "PublicTest":
                valid_images.append(image)
                valid_labels.append(label)

    if not train_images or not valid_images:
        raise ValueError(
            "The CSV must contain both Training and PublicTest examples."
        )

    return (
        np.asarray(train_images, dtype=np.uint8)[..., np.newaxis],
        np.asarray(train_labels, dtype=np.int64),
        np.asarray(valid_images, dtype=np.uint8)[..., np.newaxis],
        np.asarray(valid_labels, dtype=np.int64),
    )


def create_model():
    """Build and compile a compact seven-class facial-expression CNN."""
    from tensorflow import keras

    model = keras.Sequential(
        [
            keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 1)),
            keras.layers.Rescaling(1.0 / 255.0),
            keras.layers.RandomFlip("horizontal"),
            keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
            keras.layers.BatchNormalization(),
            keras.layers.MaxPooling2D(),
            keras.layers.Dropout(0.2),
            keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
            keras.layers.BatchNormalization(),
            keras.layers.MaxPooling2D(),
            keras.layers.Dropout(0.25),
            keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
            keras.layers.BatchNormalization(),
            keras.layers.MaxPooling2D(),
            keras.layers.Dropout(0.3),
            keras.layers.Flatten(),
            keras.layers.Dense(128, activation="relu"),
            keras.layers.Dropout(0.4),
            keras.layers.Dense(len(EMOTION_LABELS), activation="softmax"),
        ],
        name="facial_expression_cnn",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_training_plot(history, output_path: Path) -> None:
    """Save training and validation accuracy/loss plots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, metric, title in zip(
        axes,
        ("accuracy", "loss"),
        ("Accuracy", "Loss"),
    ):
        axis.plot(history.history[metric], label="Training")
        axis.plot(history.history[f"val_{metric}"], label="Validation")
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=140)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a seven-emotion CNN using a FER2013 CSV."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("dataset/fer2013.csv"),
        help="Path to fer2013.csv (default: dataset/fer2013.csv)",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("model/emotion_cnn.keras"),
        help="Destination for the trained Keras model",
    )
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive integers.")
    if not args.csv.is_file():
        parser.error(
            f"Dataset not found: {args.csv}. Download FER2013 and place its CSV there."
        )

    try:
        from tensorflow import keras
    except ImportError as error:
        raise SystemExit(
            "TensorFlow is not installed. Run: python -m pip install -r requirements.txt"
        ) from error

    train_x, train_y, valid_x, valid_y = load_fer2013(args.csv)
    model = create_model()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=6,
            restore_best_weights=True,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(args.output),
            monitor="val_accuracy",
            save_best_only=True,
        ),
    ]
    history = model.fit(
        train_x,
        train_y,
        validation_data=(valid_x, valid_y),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
    )
    model.save(args.output)
    plot_path = args.output.with_name("training_history.png")
    save_training_plot(history, plot_path)
    print(f"Saved trained model: {args.output}")
    print(f"Saved training plot: {plot_path}")


if __name__ == "__main__":
    main()
