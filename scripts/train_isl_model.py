"""Train SignBridge's static ISL fingerspelling classifier from RealSign images."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Iterator

import cv2
import joblib
import mediapipe as mp
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, classification_report

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.sign_detector import SINGLE_HAND_DIM, normalize_hand_landmarks

ALPHABET = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _directory_key(name: str) -> str:
    return re.sub(r"[^a-z]", "", name.casefold())


def find_split_directory(dataset_dir: Path, split_name: str) -> Path:
    """Find a dataset split such as Training (A-Z) under an extracted dataset root."""
    root = Path(dataset_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    expected = _directory_key(split_name)
    matches = [
        path
        for path in root.rglob("*")
        if path.is_dir() and _directory_key(path.name).startswith(expected)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one {split_name!r} split under {root}, found {len(matches)}."
        )
    return matches[0]


def _class_directories(split_dir: Path) -> dict[str, Path]:
    directories = {
        child.name.strip().upper(): child
        for child in split_dir.iterdir()
        if child.is_dir() and child.name.strip().upper() in ALPHABET
    }
    missing = sorted(set(ALPHABET) - set(directories))
    if missing:
        raise ValueError(
            f"{split_dir} is missing alphabet class folders: {', '.join(missing)}"
        )
    return directories


def _image_paths(class_dir: Path, limit: int | None) -> Iterator[Path]:
    paths = sorted(
        path
        for path in class_dir.rglob("*")
        if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
    )
    yield from paths if limit is None else paths[:limit]


def extract_split(
    split_dir: Path,
    max_per_class: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert split images to the same normalized 63-value features used at runtime."""
    features: list[np.ndarray] = []
    labels: list[str] = []
    class_dirs = _class_directories(split_dir)

    with mp.solutions.hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.6,
    ) as hands:
        for label in ALPHABET:
            paths = list(_image_paths(class_dirs[label], max_per_class))
            found = 0
            for path in paths:
                image = cv2.imread(str(path))
                if image is None:
                    raise ValueError(f"Could not read dataset image: {path}")

                result = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                if not result.multi_hand_landmarks:
                    continue

                landmarks = [
                    [point.x, point.y, point.z]
                    for point in result.multi_hand_landmarks[0].landmark
                ]
                feature = normalize_hand_landmarks(landmarks)
                if feature.shape != (SINGLE_HAND_DIM,):
                    raise ValueError(f"Unexpected landmark feature shape for {path}")
                features.append(feature)
                labels.append(label)
                found += 1

            print(f"{label}: extracted {found}/{len(paths)} images")
            if found == 0:
                raise ValueError(
                    f"MediaPipe found no hands in class {label} at {class_dirs[label]}"
                )

    return np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=str)


def train(dataset_dir: Path, output_path: Path, max_per_class: int | None = None) -> None:
    training_dir = find_split_directory(dataset_dir, "training")
    testing_dir = find_split_directory(dataset_dir, "testing")

    print(f"Extracting training landmarks from {training_dir}")
    train_features, train_labels = extract_split(training_dir, max_per_class)
    print(f"Extracted {len(train_labels)} training samples")

    print(f"Extracting test landmarks from {testing_dir}")
    test_features, test_labels = extract_split(testing_dir, max_per_class)
    print(f"Extracted {len(test_labels)} test samples")

    classifier = ExtraTreesClassifier(
        n_estimators=200,
        max_depth=24,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    print("Training ExtraTrees ISL alphabet classifier")
    classifier.fit(train_features, train_labels)

    predictions = classifier.predict(test_features)
    accuracy = accuracy_score(test_labels, predictions)
    print(f"\nHeld-out test accuracy: {accuracy:.4f}")
    print(
        classification_report(
            test_labels,
            predictions,
            labels=list(ALPHABET),
            zero_division=0,
        )
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    joblib.dump(
        {
            "model": classifier,
            "classes": list(ALPHABET),
            "feature_dim": SINGLE_HAND_DIM,
            "dataset": "RealSign ISL fingerspelling alphabet (CC0-1.0)",
            "test_accuracy": float(accuracy),
        },
        temporary_path,
        compress=3,
    )
    temporary_path.replace(output_path)
    print(f"Saved model: {output_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        required=True,
        type=Path,
        help="Root directory of the extracted RealSign dataset",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "models" / "isl_alphabet.joblib",
        help="Output model path (default: models/isl_alphabet.joblib)",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        help="Optional limit per class for a quick smoke test; omit for full training",
    )
    args = parser.parse_args()
    if args.max_per_class is not None and args.max_per_class < 1:
        parser.error("--max-per-class must be at least 1")
    train(args.dataset_dir, args.output, args.max_per_class)


if __name__ == "__main__":
    main()
