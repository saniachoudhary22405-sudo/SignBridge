"""MediaPipe hand landmark tracker and ML gesture classifier for SignBridge.

Strictly avoids dummy predictions or hardcoded gestures:
- Real MediaPipe Hands (single-hand & dual-hand) landmark extraction runs on every frame.
- ML classification activates ONLY when a real trained model file is loaded from models/.
- Supports scikit-learn / joblib / pickle models and dict bundles:
  {"model": estimator, "label_encoder": optional, "classes": optional, "feature_dim": optional}
"""

from __future__ import annotations

import pickle
import threading
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any, Optional

import cv2
import joblib
import mediapipe as mp
import numpy as np

from src.sentence_builder import SentenceBuilder

SUPPORTED_MODEL_EXTENSIONS = (".pkl", ".joblib", ".h5", ".keras", ".onnx", ".pt", ".pth", ".tflite")
LOADABLE_SKLEARN_EXTENSIONS = (".pkl", ".joblib")

SINGLE_HAND_DIM = 63  # 21 landmarks * (x, y, z)
DUAL_HAND_DIM = 126   # left hand (63) + right hand (63)

# Standard 21-landmark MediaPipe hand connections (for desktop OpenCV overlay & docs).
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def normalize_hand_landmarks(landmarks: list[list[float]]) -> np.ndarray:
    """Convert 21 (x, y, z) landmarks into a translation- & scale-invariant 63-float vector."""
    arr = np.asarray(landmarks, dtype=np.float32)
    if arr.shape != (21, 3):
        return np.zeros(SINGLE_HAND_DIM, dtype=np.float32)

    wrist = arr[0]
    centered = arr - wrist
    scale = float(np.max(np.linalg.norm(centered[:, :2], axis=1)))
    if scale > 1e-6:
        centered = centered / scale
    return centered.reshape(-1)


def build_feature_vector(hands_data: list[dict[str, Any]], target_dim: int = DUAL_HAND_DIM) -> np.ndarray:
    """Build either a 63-dim (single-hand) or 126-dim (left+right dual-hand) feature vector."""
    if target_dim == SINGLE_HAND_DIM:
        if not hands_data:
            return np.zeros(SINGLE_HAND_DIM, dtype=np.float32)
        return normalize_hand_landmarks(hands_data[0]["landmarks"])

    left_vec = np.zeros(SINGLE_HAND_DIM, dtype=np.float32)
    right_vec = np.zeros(SINGLE_HAND_DIM, dtype=np.float32)
    left_set = False
    right_set = False

    for hand in hands_data[:2]:
        label = str(hand.get("handedness", "")).lower()
        vec = normalize_hand_landmarks(hand["landmarks"])
        if label == "left" and not left_set:
            left_vec = vec
            left_set = True
        elif label == "right" and not right_set:
            right_vec = vec
            right_set = True
        elif not right_set:
            right_vec = vec
            right_set = True
        elif not left_set:
            left_vec = vec
            left_set = True

    return np.concatenate([left_vec, right_vec], axis=0)


class SignModelWrapper:
    """Loads a real trained ML model from models/ without fabricating predictions."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = Path(models_dir)
        self.model: Any = None
        self.label_encoder: Any = None
        self.classes: Optional[list[str]] = None
        self.model_name: Optional[str] = None
        self.model_path: Optional[Path] = None
        self.feature_dim: Optional[int] = None
        self.feature_mode: str = "xyz"
        self.load_error: Optional[str] = None
        self.available_files: list[str] = []
        self.reload()

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def discover_files(self) -> list[str]:
        if not self.models_dir.exists():
            return []
        return sorted(
            p.name
            for p in self.models_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_MODEL_EXTENSIONS
        )

    def reload(self) -> dict[str, Any]:
        """Rescan models/ and attempt to load the first compatible trained model."""
        self.model = None
        self.label_encoder = None
        self.classes = None
        self.model_name = None
        self.model_path = None
        self.feature_dim = None
        self.feature_mode = "xyz"
        self.load_error = None
        self.available_files = self.discover_files()

        if not self.available_files:
            return self.status()

        loadable = [
            self.models_dir / name
            for name in self.available_files
            if Path(name).suffix.lower() in LOADABLE_SKLEARN_EXTENSIONS
        ]
        if not loadable:
            self.load_error = (
                "Found model file(s) with unsupported runtime format for the built-in "
                f"scikit-learn loader: {', '.join(self.available_files)}."
            )
            return self.status()

        candidate = loadable[0]
        try:
            artifact = self._load_artifact(candidate)
            self._unpack_artifact(artifact, candidate)
        except Exception as exc:
            self.load_error = f"Could not load {candidate.name}: {exc}"

        return self.status()

    @staticmethod
    def _load_artifact(path: Path) -> Any:
        if path.suffix.lower() == ".joblib":
            return joblib.load(path)
        try:
            return joblib.load(path)
        except Exception:
            with open(path, "rb") as fh:
                return pickle.load(fh)

    def _unpack_artifact(self, artifact: Any, path: Path) -> None:
        if isinstance(artifact, dict) and "model" in artifact:
            estimator = artifact["model"]
            self.label_encoder = artifact.get("label_encoder")
            classes = artifact.get("classes")
            self.classes = [str(c) for c in classes] if classes is not None else None
            feat_dim = artifact.get("feature_dim")
            self.feature_dim = int(feat_dim) if feat_dim else None
            self.feature_mode = str(artifact.get("feature_mode", "xyz")).lower()
        else:
            estimator = artifact
            self.feature_mode = "xyz"

        if not hasattr(estimator, "predict"):
            raise ValueError("Loaded object does not implement predict().")

        self.model = estimator
        self.model_name = path.name
        self.model_path = path

        if self.feature_dim is None:
            n_in = getattr(estimator, "n_features_in_", None)
            if isinstance(n_in, (int, np.integer)) and int(n_in) > 0:
                self.feature_dim = int(n_in)
            else:
                self.feature_dim = DUAL_HAND_DIM

        if self.classes is None and self.label_encoder is not None and hasattr(self.label_encoder, "classes_"):
            self.classes = [str(c) for c in self.label_encoder.classes_]
        elif self.classes is None and hasattr(estimator, "classes_"):
            self.classes = [str(c) for c in estimator.classes_]

    def predict(self, feature_vector: np.ndarray) -> tuple[Optional[str], float]:
        """Run inference and return (label, confidence in [0, 1])."""
        if not self.is_loaded:
            return None, 0.0

        features = feature_vector.reshape(1, -1)
        expected = self.feature_dim or features.shape[1]
        if features.shape[1] < expected:
            padded = np.zeros((1, expected), dtype=np.float32)
            padded[:, : features.shape[1]] = features
            features = padded
        elif features.shape[1] > expected:
            features = features[:, :expected]

        confidence = 0.0
        raw_pred = None

        if hasattr(self.model, "predict_proba"):
            probs = np.asarray(self.model.predict_proba(features), dtype=np.float32)[0]
            best_idx = int(np.argmax(probs))
            confidence = float(probs[best_idx])
            if hasattr(self.model, "classes_"):
                raw_pred = self.model.classes_[best_idx]
            else:
                raw_pred = best_idx
        else:
            raw_pred = self.model.predict(features)[0]
            confidence = 1.0

        label = self._decode_label(raw_pred)
        return label, max(0.0, min(1.0, confidence))

    def _decode_label(self, raw_pred: Any) -> str:
        if self.label_encoder is not None and hasattr(self.label_encoder, "inverse_transform"):
            try:
                return str(self.label_encoder.inverse_transform([raw_pred])[0])
            except Exception:
                pass
        if isinstance(raw_pred, (int, np.integer)) and self.classes and 0 <= int(raw_pred) < len(self.classes):
            return str(self.classes[int(raw_pred)])
        return str(raw_pred)

    def status(self) -> dict[str, Any]:
        return {
            "model_available": bool(self.available_files),
            "model_loaded": self.is_loaded,
            "model_name": self.model_name,
            "model_files": self.available_files,
            "feature_dim": self.feature_dim,
            "feature_mode": self.feature_mode,
            "classes": self.classes or [],
            "load_error": self.load_error,
        }


class SignDetector:
    """Real-time MediaPipe single-/dual-hand detector with temporal stability."""

    def __init__(
        self,
        models_dir: Path,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        stability_window: int = 4,
        stability_ratio: float = 0.75,
        default_threshold: float = 0.65,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.default_threshold = default_threshold
        self.stability_window = max(2, int(stability_window))
        self.stability_ratio = float(stability_ratio)

        self.model_wrapper = SignModelWrapper(self.models_dir)
        self.sentence_builder = SentenceBuilder()

        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._prediction_history: deque[str] = deque(maxlen=self.stability_window)
        self._last_gesture: Optional[str] = None
        self._last_confidence: float = 0.0
        self._lock = threading.Lock()

    def reload_model(self) -> dict[str, Any]:
        with self._lock:
            self._prediction_history.clear()
            return self.model_wrapper.reload()

    def reset(self, clear_sentence: bool = False) -> dict[str, Any]:
        with self._lock:
            self._prediction_history.clear()
            self._last_gesture = None
            self._last_confidence = 0.0
            if clear_sentence:
                self.sentence_builder.clear()
            return self.status()

    def status(self) -> dict[str, Any]:
        return {
            **self.model_wrapper.status(),
            "sentence": self.sentence_builder.get_text(),
            "word_count": self.sentence_builder.word_count(),
            "last_gesture": self._last_gesture,
            "last_confidence": round(self._last_confidence, 4),
            "stability_window": self.stability_window,
            "default_threshold": self.default_threshold,
        }

    def process_frame(
        self,
        bgr_frame: np.ndarray,
        confidence_threshold: Optional[float] = None,
        append_to_sentence: bool = True,
    ) -> dict[str, Any]:
        """Run MediaPipe hand tracking and (if a real model is loaded) classification."""
        started = time.perf_counter()
        threshold = (
            self.default_threshold
            if confidence_threshold is None
            else max(0.05, min(0.99, float(confidence_threshold)))
        )

        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False

        with self._lock:
            results = self._hands.process(rgb_frame)
            hands_data = self._extract_hands(results)
            hand_count = len(hands_data)
            hand_mode = "none" if hand_count == 0 else ("single" if hand_count == 1 else "dual")

            gesture: Optional[str] = None
            word: Optional[str] = None
            confidence = 0.0
            accepted = False
            stability_progress = 0.0

            if not self.model_wrapper.is_loaded:
                status = "tracking_only_no_model" if hand_count > 0 else "no_model"
                self._prediction_history.clear()
            elif hand_count == 0:
                status = "no_hand"
                self._prediction_history.clear()
            else:
                target_dim = self.model_wrapper.feature_dim or DUAL_HAND_DIM
                if self.model_wrapper.feature_mode == "xy":
                    full_vec = build_feature_vector(hands_data, target_dim=DUAL_HAND_DIM)
                    features = full_vec.reshape(2, 21, 3)[..., :2].reshape(-1)
                    if target_dim == 42:
                        features = features[:42]
                else:
                    features = build_feature_vector(hands_data, target_dim=target_dim)
                raw_label, raw_conf = self.model_wrapper.predict(features)
                confidence = raw_conf

                if raw_label is None or raw_conf < threshold:
                    status = "unknown_rejected"
                    if self._prediction_history:
                        self._prediction_history.popleft()
                else:
                    gesture = raw_label
                    self._prediction_history.append(raw_label)
                    top_label, top_count = Counter(self._prediction_history).most_common(1)[0]
                    stability_progress = min(1.0, top_count / self.stability_window)

                    needed = max(2, int(np.ceil(self.stability_window * self.stability_ratio)))
                    if len(self._prediction_history) >= needed and top_count >= needed:
                        word = top_label
                        status = "recognized"
                        if append_to_sentence:
                            accepted = self.sentence_builder.add_word(top_label)
                    else:
                        status = "stabilizing"

            self._last_gesture = gesture
            self._last_confidence = confidence

            latency_ms = (time.perf_counter() - started) * 1000.0
            return {
                "ok": True,
                "hand_count": hand_count,
                "hand_mode": hand_mode,
                "hands": hands_data,
                "model_available": bool(self.model_wrapper.available_files),
                "model_loaded": self.model_wrapper.is_loaded,
                "model_name": self.model_wrapper.model_name,
                "model_feature_dim": self.model_wrapper.feature_dim,
                "load_error": self.model_wrapper.load_error,
                "status": status,
                "gesture": gesture,
                "word": word,
                "confidence": round(confidence, 4),
                "accepted": accepted,
                "stability_progress": round(stability_progress, 3),
                "sentence": self.sentence_builder.get_text(),
                "word_count": self.sentence_builder.word_count(),
                "latency_ms": round(latency_ms, 1),
            }

    @staticmethod
    def _extract_hands(results: Any) -> list[dict[str, Any]]:
        hands_data: list[dict[str, Any]] = []
        if not results or not results.multi_hand_landmarks:
            return hands_data

        handedness_list = results.multi_handedness or []
        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            label = "Unknown"
            score = 0.0
            if idx < len(handedness_list) and handedness_list[idx].classification:
                cls = handedness_list[idx].classification[0]
                label = str(cls.label)
                score = round(float(cls.score), 3)

            points = [
                [round(float(lm.x), 5), round(float(lm.y), 5), round(float(lm.z), 5)]
                for lm in hand_landmarks.landmark
            ]
            hands_data.append(
                {
                    "handedness": label,
                    "score": score,
                    "landmarks": points,
                }
            )
        return hands_data

    def draw_landmarks(self, bgr_frame: np.ndarray, hands_data: list[dict[str, Any]]) -> np.ndarray:
        """Draw SignBridge lavender/purple hand landmarks onto an OpenCV BGR frame."""
        annotated = bgr_frame.copy()
        height, width = annotated.shape[:2]

        for hand in hands_data:
            pts = [(int(lm[0] * width), int(lm[1] * height)) for lm in hand["landmarks"]]
            for start_idx, end_idx in HAND_CONNECTIONS:
                cv2.line(annotated, pts[start_idx], pts[end_idx], (217, 84, 104), 2, cv2.LINE_AA)
            for px, py in pts:
                cv2.circle(annotated, (px, py), 5, (246, 124, 139), -1, cv2.LINE_AA)
                cv2.circle(annotated, (px, py), 2, (255, 255, 255), -1, cv2.LINE_AA)

        return annotated

    def close(self) -> None:
        with self._lock:
            self._hands.close()
