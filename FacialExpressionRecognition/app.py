"""Tkinter application for webcam and uploaded-image emotion recognition."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from emotion_recognizer import EmotionRecognizer


class EmotionApp:
    def __init__(self, root: tk.Tk, recognizer: EmotionRecognizer) -> None:
        self.root = root
        self.recognizer = recognizer
        self.camera: cv2.VideoCapture | None = None
        self.camera_job: str | None = None
        self.preview_image: ImageTk.PhotoImage | None = None

        self.root.title("Expression Studio | Facial Expression Recognition")
        self.root.geometry("1080x720")
        self.root.minsize(900, 620)
        self.root.configure(bg="#10141f")
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _build_ui(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "TButton",
            font=("Segoe UI", 10, "bold"),
            padding=(12, 9),
            background="#26324a",
            foreground="#f2f5fc",
        )
        style.map("TButton", background=[("active", "#354563")])

        header = tk.Frame(self.root, bg="#10141f", padx=28, pady=22)
        header.pack(fill="x")
        tk.Label(
            header,
            text="Expression Studio",
            bg="#10141f",
            fg="#f4f6fb",
            font=("Segoe UI", 24, "bold"),
        ).pack(anchor="w")
        tk.Label(
            header,
            text="Seven-expression recognition · webcam or image",
            bg="#10141f",
            fg="#9ba8bf",
            font=("Segoe UI", 11),
        ).pack(anchor="w", pady=(4, 0))

        body = tk.Frame(self.root, bg="#10141f", padx=28, pady=4)
        body.pack(fill="both", expand=True)
        sidebar = tk.Frame(body, bg="#191f2e", width=250, padx=18, pady=20)
        sidebar.pack(side="left", fill="y", padx=(0, 20))
        sidebar.pack_propagate(False)
        tk.Label(
            sidebar,
            text="DETECTION MODE",
            bg="#191f2e",
            fg="#9ba8bf",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", pady=(2, 14))
        ttk.Button(sidebar, text="Choose an image", command=self.open_image).pack(
            fill="x", pady=5
        )
        ttk.Button(sidebar, text="Start webcam", command=self.start_camera).pack(
            fill="x", pady=5
        )
        ttk.Button(sidebar, text="Stop webcam", command=self.stop_camera).pack(
            fill="x", pady=5
        )

        tk.Frame(sidebar, bg="#30394b", height=1).pack(fill="x", pady=20)
        tk.Label(
            sidebar,
            text="PREDICTION",
            bg="#191f2e",
            fg="#9ba8bf",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w")
        self.result_label = tk.Label(
            sidebar,
            text="Waiting for an image",
            bg="#191f2e",
            fg="#f4f6fb",
            font=("Segoe UI", 17, "bold"),
            wraplength=210,
            justify="left",
        )
        self.result_label.pack(anchor="w", pady=(12, 4))
        self.confidence_label = tk.Label(
            sidebar,
            text="Confidence: —",
            bg="#191f2e",
            fg="#aebbd0",
            font=("Segoe UI", 11),
        )
        self.confidence_label.pack(anchor="w")
        self.status_label = tk.Label(
            sidebar,
            text="Ready",
            bg="#191f2e",
            fg="#6fd6b0",
            font=("Segoe UI", 10),
            wraplength=210,
            justify="left",
        )
        self.status_label.pack(anchor="w", pady=(24, 0))

        preview_panel = tk.Frame(body, bg="#191f2e", padx=12, pady=12)
        preview_panel.pack(side="left", fill="both", expand=True)
        self.preview = tk.Label(
            preview_panel,
            text="Choose an image or start the webcam",
            bg="#111722",
            fg="#8492aa",
            font=("Segoe UI", 13),
        )
        self.preview.pack(fill="both", expand=True)

        footer = tk.Label(
            self.root,
            text="Predictions are estimates from a FER2013-trained model.",
            bg="#10141f",
            fg="#68758a",
            font=("Segoe UI", 9),
            pady=12,
        )
        footer.pack()

    def open_image(self) -> None:
        selected_path = filedialog.askopenfilename(
            title="Select a facial image",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.webp"),
                ("All files", "*.*"),
            ],
        )
        if not selected_path:
            return

        self.stop_camera()
        try:
            with Image.open(selected_path) as source:
                rgb_image = np.asarray(source.convert("RGB"))
            image_bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
            annotated = self._annotate(image_bgr)
            self._display_frame(annotated)
            self.status_label.configure(text=Path(selected_path).name, fg="#6fd6b0")
        except (OSError, ValueError, cv2.error) as error:
            self.status_label.configure(text="Could not process image", fg="#ff8f8f")
            messagebox.showerror("Image error", str(error), parent=self.root)

    def _annotate(self, frame: np.ndarray) -> np.ndarray:
        predictions = self.recognizer.analyze(frame)
        if not predictions:
            self.result_label.configure(text="No face detected")
            self.confidence_label.configure(text="Confidence: —")
            return frame

        for prediction in predictions:
            x, y, width, height = prediction.box
            cv2.rectangle(frame, (x, y), (x + width, y + height), (89, 221, 175), 2)
            caption = f"{prediction.emotion}  {prediction.confidence:.1f}%"
            cv2.putText(
                frame,
                caption,
                (x, max(y - 10, 22)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (89, 221, 175),
                2,
                cv2.LINE_AA,
            )

        first = predictions[0]
        if len(predictions) == 1:
            self.result_label.configure(text=first.emotion)
            self.confidence_label.configure(
                text=f"Confidence: {first.confidence:.1f}%"
            )
        else:
            self.result_label.configure(text=f"{len(predictions)} faces detected")
            self.confidence_label.configure(
                text=f"First face: {first.emotion} ({first.confidence:.1f}%)"
            )
        return frame

    def _display_frame(self, frame_bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        image.thumbnail((780, 560), Image.Resampling.LANCZOS)
        self.preview_image = ImageTk.PhotoImage(image)
        self.preview.configure(image=self.preview_image, text="")

    def start_camera(self) -> None:
        self.stop_camera()
        camera = cv2.VideoCapture(0)
        if not camera.isOpened():
            camera.release()
            self.status_label.configure(text="Webcam unavailable", fg="#ff8f8f")
            messagebox.showerror(
                "Webcam error",
                "Could not open the default webcam. Check its connection and permissions.",
                parent=self.root,
            )
            return
        self.camera = camera
        self.status_label.configure(text="Live webcam running", fg="#6fd6b0")
        self._update_camera()

    def _update_camera(self) -> None:
        if self.camera is None:
            return
        success, frame = self.camera.read()
        if not success:
            self.stop_camera()
            self.status_label.configure(text="Could not read webcam frame", fg="#ff8f8f")
            return
        try:
            annotated = self._annotate(frame)
            self._display_frame(annotated)
        except (ValueError, cv2.error) as error:
            self.stop_camera()
            self.status_label.configure(text="Webcam processing failed", fg="#ff8f8f")
            messagebox.showerror("Detection error", str(error), parent=self.root)
            return
        self.camera_job = self.root.after(20, self._update_camera)

    def stop_camera(self) -> None:
        if self.camera_job is not None:
            self.root.after_cancel(self.camera_job)
            self.camera_job = None
        if self.camera is not None:
            self.camera.release()
            self.camera = None

    def close(self) -> None:
        self.stop_camera()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    try:
        recognizer = EmotionRecognizer()
    except (FileNotFoundError, ImportError, RuntimeError) as error:
        root.withdraw()
        messagebox.showerror("Cannot start emotion recognition", str(error), parent=root)
        root.destroy()
        return
    EmotionApp(root, recognizer)
    root.mainloop()


if __name__ == "__main__":
    main()
