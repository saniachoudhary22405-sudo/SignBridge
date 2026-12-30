"""Train a real 35-class dual-hand ISL classifier from the Kaggle Indian Sign Language archive.

Expected directory layout (e.g. C:\\Users\\sania\\Downloads\\archive\\Indian):
    Indian/
        1/, 2/, ..., 9/, A/, B/, ..., Z/

Saves:
- Cached MediaPipe landmarks: data/isl_archive_landmarks.npz
- Trained scikit-learn bundle: models/isl_model.joblib
  (126-dim Left+Right normalized landmarks, directly compatible with src/sign_detector.py)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.sign_detector import DUAL_HAND_DIM, build_feature_vector

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def discover_class_dirs(dataset_dir: Path) -> list[tuple[str, Path]]:
    root = Path(dataset_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    # Allow passing either the archive root or the inner "Indian/" directory.
    candidates = [p for p in root.iterdir() if p.is_dir()]
    if len(candidates) == 1 and candidates[0].name.lower() == "indian":
        root = candidates[0]
        candidates = [p for p in root.iterdir() if p.is_dir()]

    classes = sorted((p.name.strip().upper(), p) for p in candidates)
    if not classes:
        raise ValueError(f"No class subdirectories found under {root}")
    return classes


def sample_evenly(paths: list[Path], max_count: int) -> list[Path]:
    if max_count <= 0 or len(paths) <= max_count:
        return paths
    indices = np.linspace(0, len(paths) - 1, num=max_count, dtype=int)
    return [paths[i] for i in indices]


def extract_dataset(
    dataset_dir: Path,
    max_per_class: int = 250,
    min_detection_confidence: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    class_dirs = discover_class_dirs(dataset_dir)
    class_names = [label for label, _ in class_dirs]

    features: list[np.ndarray] = []
    labels: list[str] = []
    started = time.perf_counter()

    with mp.solutions.hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=min_detection_confidence,
    ) as hands:
        for idx, (label, cls_dir) in enumerate(class_dirs, start=1):
            all_paths = sorted(
                p for p in cls_dir.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            chosen = sample_evenly(all_paths, max_per_class)
            found = 0
            dual = 0

            for img_path in chosen:
                frame = cv2.imread(str(img_path))
                if frame is None:
                    continue
                results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if not results.multi_hand_landmarks:
                    continue

                handedness_list = results.multi_handedness or []
                hands_data = []
                for h_idx, h_lms in enumerate(results.multi_hand_landmarks):
                    h_label = "Unknown"
                    if h_idx < len(handedness_list) and handedness_list[h_idx].classification:
                        h_label = str(handedness_list[h_idx].classification[0].label)
                    pts = [[lm.x, lm.y, lm.z] for lm in h_lms.landmark]
                    hands_data.append({"handedness": h_label, "landmarks": pts})

                if len(hands_data) >= 2:
                    dual += 1
                vec = build_feature_vector(hands_data, target_dim=DUAL_HAND_DIM)
                features.append(vec)
                labels.append(label)
                found += 1

            print(
                f"[{idx:02d}/{len(class_dirs)}] {label}: extracted {found}/{len(chosen)} "
                f"(dual-hand: {dual})",
                flush=True,
            )

    elapsed = time.perf_counter() - started
    print(f"Extraction finished in {elapsed:.1f}s — total samples: {len(labels)}", flush=True)
    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(labels, dtype=str),
        class_names,
    )


def mirror_lr(arr: np.ndarray) -> np.ndarray:
    """Flip X coordinates and swap Left/Right hand slots for handedness & mirror invariance."""
    out = arr.copy()
    out[:, 0::3] *= -1.0
    return np.concatenate([out[:, 63:], out[:, :63]], axis=1)


def rotate_2d(arr: np.ndarray, deg_arr: np.ndarray) -> np.ndarray:
    """Rotate each hand's 2D XY landmarks by per-sample angles (degrees)."""
    out = arr.copy().reshape(-1, 2, 21, 3)
    rad = np.deg2rad(deg_arr)[:, None, None]
    c, s = np.cos(rad), np.sin(rad)
    x0, y0 = out[..., 0].copy(), out[..., 1].copy()
    out[..., 0] = c * x0 - s * y0
    out[..., 1] = s * x0 + c * y0
    return out.reshape(-1, DUAL_HAND_DIM)


def to_xy_features(arr: np.ndarray) -> np.ndarray:
    """Drop noisy monocular Z depth and keep 84 (Left 42 + Right 42) XY features."""
    return arr.reshape(-1, 2, 21, 3)[..., :2].reshape(-1, 84)


def augment_training_data(X_train: np.ndarray, y_train: np.ndarray, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Build mirror-, rotation-, aspect-, and jitter-invariant training data."""
    rng = np.random.RandomState(seed)
    X_parts = [X_train, mirror_lr(X_train)]
    y_parts = [y_train, y_train]

    for _ in range(3):
        choose_mirror = (rng.rand(len(X_train), 1) < 0.5)
        base = np.where(choose_mirror, mirror_lr(X_train), X_train).copy()

        # Preserve exact zero-padding on missing hands.
        l_nz = (np.linalg.norm(base[:, :63], axis=1) > 1e-6)[:, None]
        r_nz = (np.linalg.norm(base[:, 63:], axis=1) > 1e-6)[:, None]
        mask = np.concatenate([np.repeat(l_nz, 63, axis=1), np.repeat(r_nz, 63, axis=1)], axis=1)

        # Aspect-ratio jitter simulates square dataset crop vs 16:9 / 4:3 webcams.
        x_scale = rng.uniform(0.88, 1.12, (len(X_train), 1)).astype(np.float32)
        base[:, 0::3] *= x_scale

        # Wrist tilt / 2D rotation augmentation (±24°).
        aug = rotate_2d(base, rng.uniform(-24.0, 24.0, len(X_train)))
        aug += rng.normal(0.0, 0.035, aug.shape).astype(np.float32)
        aug *= mask

        X_parts.append(aug)
        y_parts.append(y_train)

    return np.vstack(X_parts), np.concatenate(y_parts)


def train_and_save(
    dataset_dir: Path,
    output_path: Path,
    cache_path: Path,
    max_per_class: int = 250,
    reuse_cache: bool = False,
) -> dict[str, float]:
    if reuse_cache and cache_path.exists():
        print(f"Loading cached landmarks from {cache_path}", flush=True)
        cached = np.load(cache_path, allow_pickle=False)
        X = cached["X"].astype(np.float32)
        y = cached["y"].astype(str)
    else:
        X, y, _ = extract_dataset(dataset_dir, max_per_class=max_per_class)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, X=X, y=y)
        print(f"Saved landmark cache: {cache_path}", flush=True)

    # Keep only classes with at least 2 samples so stratified splitting works cleanly.
    unique, counts = np.unique(y, return_counts=True)
    valid_classes = sorted(unique[counts >= 2].tolist())
    mask = np.isin(y, valid_classes)
    X, y = X[mask], y[mask]

    label_encoder = LabelEncoder()
    y_enc = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.20, random_state=42, stratify=y_enc
    )

    X_train_aug, y_train_aug = augment_training_data(X_train, y_train)
    F_train = to_xy_features(X_train_aug)
    F_test_clean = to_xy_features(X_test)
    F_test_mirror = to_xy_features(mirror_lr(X_test))

    rng = np.random.RandomState(99)
    te_l = (np.linalg.norm(X_test[:, :63], axis=1) > 1e-6)[:, None]
    te_r = (np.linalg.norm(X_test[:, 63:], axis=1) > 1e-6)[:, None]
    m_mask = np.concatenate([np.repeat(te_r, 63, axis=1), np.repeat(te_l, 63, axis=1)], axis=1)
    combo = (
        rotate_2d(mirror_lr(X_test), rng.uniform(-18.0, 18.0, len(X_test)))
        + rng.normal(0.0, 0.045, X_test.shape).astype(np.float32)
    ) * m_mask
    F_test_combo = to_xy_features(combo)

    print(
        f"Training robust XY MLPClassifier on {len(F_train)} augmented samples "
        f"({len(label_encoder.classes_)} classes, 84 XY features)...",
        flush=True,
    )

    clf = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(256, 128),
            alpha=1e-2,
            batch_size=256,
            max_iter=60,
            early_stopping=True,
            n_iter_no_change=8,
            random_state=42,
        ),
    )
    clf.fit(F_train, y_train_aug)

    for split_name, feats in (
        ("Clean held-out", F_test_clean),
        ("Mirrored (flipX + swap L/R)", F_test_mirror),
        ("Combined webcam shift", F_test_combo),
    ):
        probs = clf.predict_proba(feats)
        preds = probs.argmax(axis=1)
        s_acc = float(accuracy_score(y_test, preds))
        s_conf = float(probs.max(axis=1).mean())
        print(f"  {split_name:28s}: acc={s_acc * 100:5.2f}%  mean_conf={s_conf * 100:5.2f}%", flush=True)

    probs_clean = clf.predict_proba(F_test_clean)
    y_pred = probs_clean.argmax(axis=1)
    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    print(f"\nHeld-out macro F1: {macro_f1:.4f}", flush=True)
    print(
        classification_report(
            label_encoder.inverse_transform(y_test),
            label_encoder.inverse_transform(y_pred),
            labels=list(label_encoder.classes_),
            zero_division=0,
        ),
        flush=True,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(output_path.name + ".tmp")
    joblib.dump(
        {
            "model": clf,
            "label_encoder": label_encoder,
            "classes": [str(c) for c in label_encoder.classes_],
            "feature_dim": 84,
            "feature_mode": "xy",
            "dataset": "Kaggle Indian Sign Language (1-9, A-Z) archive (mirror/rot/aspect/jitter augmented)",
            "train_samples": int(len(F_train)),
            "test_samples": int(len(X_test)),
            "test_accuracy": acc,
            "macro_f1": macro_f1,
        },
        tmp_path,
        compress=3,
    )
    tmp_path.replace(output_path)
    print(f"Saved model bundle: {output_path.resolve()} ({output_path.stat().st_size / (1024*1024):.2f} MB)", flush=True)
    return {"accuracy": acc, "macro_f1": macro_f1, "classes": len(label_encoder.classes_)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Path to extracted ISL archive folder (e.g. C:\\Users\\sania\\Downloads\\archive\\Indian)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "models" / "isl_model.joblib",
        help="Output model bundle path (default: models/isl_model.joblib)",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=PROJECT_ROOT / "data" / "isl_archive_landmarks.npz",
        help="Landmark cache path (default: data/isl_archive_landmarks.npz)",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=250,
        help="Evenly sampled images per class (0 = use all images)",
    )
    parser.add_argument(
        "--reuse-cache",
        action="store_true",
        help="Reuse existing landmark cache without re-running MediaPipe",
    )
    args = parser.parse_args()
    train_and_save(
        dataset_dir=args.dataset_dir,
        output_path=args.output,
        cache_path=args.cache,
        max_per_class=args.max_per_class,
        reuse_cache=args.reuse_cache,
    )


if __name__ == "__main__":
    main()
