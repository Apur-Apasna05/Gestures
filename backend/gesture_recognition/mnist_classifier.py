"""
Runtime Sign Language MNIST Classifier Inference Engine.

Takes raw 28x28 grayscale image patches or hand crops from OpenCV, applies
contrast normalization & CLAHE enhancement, and combines Deep 2D CNN inference
with Biomechanical Anatomical Rules for closed palm / fist signs (A-Y).
"""

import logging
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch

from backend.data_collection.mnist_dataset import DENSE_CLASSES
from backend.gesture_recognition.mnist_cnn import SignLanguageCNN
from backend.gesture_recognition.models import PredictionResult
from backend.gesture_recognition.alphabet_rules import AlphabetGeometricAnalyzer
from backend.hand_detection.models import HandData

logger = logging.getLogger(__name__)


class SignLanguageMNISTClassifier:
    """
    Real-time inference engine for 28x28 Sign Language MNIST letter recognition (A-Y).
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        min_confidence: float = 0.45,
    ) -> None:
        self.model_path = Path(model_path or "models/gesture/sign_language_mnist_cnn.pt")
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.min_confidence = min_confidence

        self.model: Optional[SignLanguageCNN] = None
        self.classes = list(DENSE_CLASSES)
        self.is_loaded = False

        self._clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
        self._load_model()

    def _load_model(self) -> bool:
        """Load trained PyTorch CNN weights from disk."""
        if not self.model_path.exists():
            logger.warning("Sign MNIST CNN weights not found at %s.", self.model_path)
            self.is_loaded = False
            return False

        try:
            checkpoint = torch.load(str(self.model_path), map_location=self.device, weights_only=False)
            self.model = SignLanguageCNN(num_classes=len(self.classes))
            self.model.load_state_dict(checkpoint["state_dict"])
            self.model.to(self.device)
            self.model.eval()
            self.classes = checkpoint.get("classes", self.classes)
            self.is_loaded = True
            logger.info("Sign Language MNIST CNN loaded from %s (Test Acc: %.2f%%)", self.model_path, checkpoint.get("test_acc", 0.0))
            return True
        except Exception as e:
            logger.error("Failed to load Sign Language MNIST CNN from %s: %s", self.model_path, e)
            self.is_loaded = False
            return False

    def predict_image(self, img_28x28: np.ndarray) -> PredictionResult:
        """
        Run inference on a 28x28 grayscale image.

        Args:
            img_28x28: 2D numpy array of shape (28, 28).

        Returns:
            PredictionResult with recognized letter (A-Y) and confidence.
        """
        t_start = time.perf_counter()
        now_ts = time.time()

        if not self.is_loaded or self.model is None:
            return PredictionResult(
                label="Model Not Loaded",
                confidence=0.0,
                is_uncertain=True,
                raw_class="None",
                raw_confidence=0.0,
                latency_ms=0.0,
                timestamp=now_ts,
            )

        # Preprocessing: convert to float in [0, 1] and shape (1, 1, 28, 28)
        norm_img = img_28x28.astype(np.float32)
        if norm_img.max() > 1.0:
            norm_img = norm_img / 255.0

        if norm_img.shape != (28, 28):
            norm_img = cv2.resize(norm_img, (28, 28), interpolation=cv2.INTER_AREA)

        tensor_in = torch.tensor(norm_img, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor_in)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

        best_idx = int(np.argmax(probs))
        best_conf = float(probs[best_idx])
        raw_label = self.classes[best_idx]

        is_uncertain = best_conf < self.min_confidence
        final_label = "Uncertain" if is_uncertain else raw_label

        prob_dict = {cls_name: float(p) for cls_name, p in zip(self.classes, probs)}
        latency_ms = (time.perf_counter() - t_start) * 1000.0

        return PredictionResult(
            label=final_label,
            confidence=best_conf,
            is_uncertain=is_uncertain,
            raw_class=raw_label,
            raw_confidence=best_conf,
            probabilities=prob_dict,
            latency_ms=latency_ms,
            timestamp=now_ts,
        )

    def predict_crop_from_bgr(self, bgr_crop: np.ndarray, hand_data: Optional[HandData] = None) -> PredictionResult:
        """
        Process a BGR hand crop from the camera feed and run hybrid CNN + Geometric inference.
        """
        t_start = time.perf_counter()
        now_ts = time.time()

        # 1. First check biomechanical geometry if hand landmarks available
        if hand_data is not None:
            geom_match = AlphabetGeometricAnalyzer.classify_letter(hand_data)
            if geom_match is not None:
                letter, conf = geom_match
                if conf >= 0.90:
                    return PredictionResult(
                        label=letter,
                        confidence=conf,
                        is_uncertain=False,
                        raw_class=letter,
                        raw_confidence=conf,
                        probabilities={letter: conf},
                        latency_ms=(time.perf_counter() - t_start) * 1000.0,
                        timestamp=now_ts,
                    )

        if bgr_crop is None or bgr_crop.size == 0:
            return PredictionResult(
                label="No Hand Detected",
                confidence=0.0,
                is_uncertain=True,
                raw_class="None",
                raw_confidence=0.0,
                latency_ms=0.0,
                timestamp=now_ts,
            )

        # 2. Convert to grayscale and apply CLAHE enhancement
        gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
        enhanced = self._clahe.apply(gray)
        resized = cv2.resize(enhanced, (28, 28), interpolation=cv2.INTER_AREA)

        cnn_pred = self.predict_image(resized)

        # 3. Fallback to geometric analyzer if CNN is uncertain
        if cnn_pred.is_uncertain and hand_data is not None:
            geom_match = AlphabetGeometricAnalyzer.classify_letter(hand_data)
            if geom_match is not None:
                letter, conf = geom_match
                return PredictionResult(
                    label=letter,
                    confidence=conf,
                    is_uncertain=False,
                    raw_class=letter,
                    raw_confidence=conf,
                    probabilities={letter: conf},
                    latency_ms=(time.perf_counter() - t_start) * 1000.0,
                    timestamp=now_ts,
                )

        return cnn_pred
