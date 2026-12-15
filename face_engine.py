import os
import threading

import cv2
import numpy as np


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

YUNET_PATH = os.path.join(
    MODEL_DIR,
    "face_detection_yunet_2023mar.onnx"
)

SFACE_PATH = os.path.join(
    MODEL_DIR,
    "face_recognition_sface_2021dec.onnx"
)


class FaceEngine:

    def __init__(self):

        print("Loading YuNet and SFace models...")

        if not os.path.isfile(YUNET_PATH):
            raise FileNotFoundError(
                f"YuNet model missing: {YUNET_PATH}"
            )

        if not os.path.isfile(SFACE_PATH):
            raise FileNotFoundError(
                f"SFace model missing: {SFACE_PATH}"
            )

        cv2.setNumThreads(1)

        self.lock = threading.Lock()

        self.detector = cv2.FaceDetectorYN.create(
            YUNET_PATH,
            "",
            (320, 320),
            0.8,
            0.3,
            5000
        )

        self.recognizer = cv2.FaceRecognizerSF.create(
            SFACE_PATH,
            ""
        )

        print("YuNet and SFace loaded successfully.")

    def extract_embedding(self, image_bytes):

        image_array = np.frombuffer(
            image_bytes,
            dtype=np.uint8
        )

        image = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if image is None:
            raise ValueError("Invalid image")

        height, width = image.shape[:2]

        if width < 100 or height < 100:
            raise ValueError("Image resolution too small")

        if width * height > 20_000_000:
            raise ValueError("Image resolution too large")

        # Resize large images to reduce memory usage.
        max_dimension = 1600

        if max(height, width) > max_dimension:

            scale = max_dimension / max(height, width)

            image = cv2.resize(
                image,
                (
                    int(width * scale),
                    int(height * scale)
                ),
                interpolation=cv2.INTER_AREA
            )

        height, width = image.shape[:2]

        # YuNet requires the actual image dimensions.
        self.detector.setInputSize((width, height))

        _, faces = self.detector.detect(image)

        if faces is None or len(faces) == 0:
            raise ValueError("No face detected in image")

        if len(faces) != 1:
            raise ValueError(
                "Image must contain exactly one face"
            )

        # Align and crop the detected face.
        aligned_face = self.recognizer.alignCrop(
            image,
            faces[0]
        )

        # Extract facial embedding.
        embedding = self.recognizer.feature(
            aligned_face
        )

        embedding = np.asarray(
            embedding,
            dtype=np.float32
        )

        if not np.isfinite(embedding).all():
            raise ValueError("Invalid face embedding")

        return embedding

    def compare(self, image1, image2):

        # Protect the shared OpenCV model instances.
        with self.lock:

            embedding1 = self.extract_embedding(image1)

            embedding2 = self.extract_embedding(image2)

            score = self.recognizer.match(
                embedding1,
                embedding2,
                cv2.FaceRecognizerSF_FR_COSINE
            )

        score = float(score)

        if not np.isfinite(score):
            raise ValueError("Invalid similarity score")

        return round(score, 4)