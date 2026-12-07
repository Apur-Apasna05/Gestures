"""
Static Gesture Classifier Inference Engine for Samvaad.

Loads trained model bundles, computes class probability distributions, applies
confidence thresholding, and handles unknown/uncertain gesture states.
"""

import logging
import time
from pathlib import Path
from typing import Dict, Optional
import joblib
import numpy as np

from backend.config.settings import GestureModelSettings
from backend.hand_detection.models import HandDetectionResult
from backend.preprocessing.feature_extractor import extract_multi_hand_features, extract_single_hand_features
from backend.gesture_recognition.models import PredictionResult
from backend.gesture_recognition.finger_state import FingerStateAnalyzer

logger = logging.getLogger(__name__)


class StaticGestureClassifier:
    """
    Real-time hybrid inference engine for static sign recognition.
    Combines anatomical finger extension analysis with ML probabilistic models.
    """

    def __init__(
        self,
        config: Optional[GestureModelSettings] = None,
        model_path: Optional[str] = None,
        min_confidence: Optional[float] = None,
    ) -> None:
        self.config = config or GestureModelSettings()
        self.model_path = Path(model_path or self.config.model_path)
        self.min_confidence = (
            min_confidence if min_confidence is not None else self.config.min_confidence_threshold
        )

        self.model = None
        self.label_map: Dict[str, int] = {}
        self.inv_label_map: Dict[int, str] = {}
        self.is_loaded = False
        self.metadata: Dict = {}

        self._load_model()

    def _load_model(self) -> bool:
        """Load serialized model bundle from disk."""
        if not self.model_path.exists():
            logger.warning(
                "Static gesture model not found at '%s'. Classifier running in uninitialized mode.",
                self.model_path.resolve(),
            )
            self.is_loaded = False
            return False

        try:
            bundle = joblib.load(str(self.model_path))
            self.model = bundle["model"]
            self.label_map = bundle.get("label_map", {})
            self.inv_label_map = bundle.get("inv_label_map", {})
            if not self.inv_label_map and self.label_map:
                self.inv_label_map = {v: k for k, v in self.label_map.items()}
            self.metadata = bundle.get("metrics", {})
            self.is_loaded = True
            logger.info(
                "Static gesture model (%s) loaded successfully from '%s' (%d classes, threshold: %.2f)",
                bundle.get("model_type", "unknown"),
                self.model_path.resolve(),
                len(self.inv_label_map),
                self.min_confidence,
            )
            return True
        except Exception as e:
            logger.error("Failed to load gesture model from %s: %s", self.model_path, e)
            self.is_loaded = False
            return False

    def predict_from_features(self, features: np.ndarray) -> PredictionResult:
        """
        Run inference on a normalized (126,) feature vector.

        Args:
            features: 1D numpy array of shape (126,) or (63,).

        Returns:
            PredictionResult containing recognized label, confidence, and uncertainty flag.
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

        # Check for empty hand presence (zero norm)
        feat_norm = float(np.linalg.norm(features))
        if feat_norm < 1e-4:
            return PredictionResult(
                label="No Hand Detected",
                confidence=0.0,
                is_uncertain=True,
                raw_class="None",
                raw_confidence=0.0,
                latency_ms=(time.perf_counter() - t_start) * 1000.0,
                timestamp=now_ts,
            )

        # Ensure correct shape (1, 126)
        vec = features.flatten()
        if len(vec) == 63:
            padded = np.zeros(126, dtype=np.float32)
            padded[63:126] = vec
            vec = padded
        elif len(vec) != 126:
            padded = np.zeros(126, dtype=np.float32)
            take_len = min(126, len(vec))
            padded[:take_len] = vec[:take_len]
            vec = padded

        input_matrix = np.array([vec], dtype=np.float32)

        try:
            # Predict probabilities
            probabilities_arr = self.model.predict_proba(input_matrix)[0]
            classes_in_model = getattr(self.model, "classes_", np.arange(len(probabilities_arr)))

            best_idx = int(np.argmax(probabilities_arr))
            best_class_num = classes_in_model[best_idx]
            raw_confidence = float(probabilities_arr[best_idx])
            raw_label = self.inv_label_map.get(best_class_num, f"CLASS_{best_class_num}")

            prob_dict = {
                self.inv_label_map.get(c, f"CLASS_{c}"): float(prob)
                for c, prob in zip(classes_in_model, probabilities_arr)
            }

            # Apply Confidence Thresholding
            if raw_confidence < self.min_confidence:
                final_label = "Uncertain"
                is_uncertain = True
            else:
                final_label = raw_label
                is_uncertain = False

            t_end = time.perf_counter()
            latency = (t_end - t_start) * 1000.0

            return PredictionResult(
                label=final_label,
                confidence=raw_confidence,
                is_uncertain=is_uncertain,
                raw_class=raw_label,
                raw_confidence=raw_confidence,
                probabilities=prob_dict,
                latency_ms=latency,
                timestamp=now_ts,
            )

        except Exception as e:
            logger.error("Error during model inference: %s", e)
            return PredictionResult(
                label="Inference Error",
                confidence=0.0,
                is_uncertain=True,
                raw_class="Error",
                raw_confidence=0.0,
                latency_ms=(time.perf_counter() - t_start) * 1000.0,
                timestamp=now_ts,
            )

    def predict(
        self,
        detection_result: Optional[HandDetectionResult],
        is_meeting_mode: bool = False,
    ) -> PredictionResult:
        """
        Run hybrid inference directly from a live HandDetectionResult.
        Evaluates anatomical finger state geometry first, then ML probability model.

        Args:
            detection_result: HandDetectionResult from HandDetector.
            is_meeting_mode: Whether meeting conversation semantics are active.

        Returns:
            PredictionResult.
        """
        t_start = time.perf_counter()
        now_ts = time.time()

        if detection_result is None or not detection_result.has_hands:
            return PredictionResult(
                label="No Hand Detected",
                confidence=0.0,
                is_uncertain=True,
                raw_class="None",
                raw_confidence=0.0,
                latency_ms=0.0,
                timestamp=now_ts,
            )

        primary_hand = detection_result.hands[0]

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

        # 1. In Meeting Mode, evaluate meeting geometric signs first
        if is_meeting_mode:
            geom_match = FingerStateAnalyzer.classify_geometric(primary_hand, is_meeting_mode=True)
            if geom_match is not None:
                geom_label, geom_conf = geom_match
                latency_ms = (time.perf_counter() - t_start) * 1000.0
                is_uncertain = geom_conf < self.min_confidence
                final_label = "Uncertain" if is_uncertain else geom_label
                return PredictionResult(
                    label=final_label,
                    confidence=geom_conf,
                    is_uncertain=is_uncertain,
                    raw_class=geom_label,
                    raw_confidence=geom_conf,
                    probabilities={geom_label: geom_conf},
                    latency_ms=latency_ms,
                    timestamp=now_ts,
                )

        # 2. Feature extraction with handedness invariance
        features, _ = extract_multi_hand_features(detection_result)
        if len(detection_result.hands) == 1:
            single_feat = extract_single_hand_features(primary_hand)
            features[0:63] = single_feat
            features[63:126] = single_feat

        ml_pred = self.predict_from_features(features)

        # 3. If ML prediction is confident (>0.75), return it
        if ml_pred.is_recognized and ml_pred.confidence >= 0.75:
            return ml_pred

        # 4. Geometric Sign Fallback & Disambiguation
        geom_match = FingerStateAnalyzer.classify_geometric(primary_hand, is_meeting_mode=is_meeting_mode)
        if geom_match is not None:
            geom_label, geom_conf = geom_match
            latency_ms = (time.perf_counter() - t_start) * 1000.0
            is_uncertain = geom_conf < self.min_confidence
            final_label = "Uncertain" if is_uncertain else geom_label
            return PredictionResult(
                label=final_label,
                confidence=geom_conf,
                is_uncertain=is_uncertain,
                raw_class=geom_label,
                raw_confidence=geom_conf,
                probabilities={geom_label: geom_conf},
                latency_ms=latency_ms,
                timestamp=now_ts,
            )

        return ml_pred
