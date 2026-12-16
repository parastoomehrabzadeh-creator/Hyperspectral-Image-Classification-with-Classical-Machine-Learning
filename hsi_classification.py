"""Hyperspectral image classification with classical machine learning.

Pipeline:
    1. (optional, --convert) read `.dat` cubes + binary masks and save one
       `.npz` per image with arrays X, y, positions, image_shape;
    2. load all `.npz` files, keeping the image name of every pixel as its group;
    3. main evaluation: leave-one-image-out (train on the other image(s), test
       on the held-out image), so no image contributes pixels to both sides;
    4. for comparison only: the old random pixel-level split, which puts
       neighbouring pixels of the same image in train and test (leaky);
    5. report metrics for the target class next to an "always background"
       baseline, and (when pixel positions are known) draw TP/FP/FN maps.

Expected input structure for --convert:
    data/
      <name>.dat
      <name>_mask.png       white = target (label 0), black = background (label 1)

Label convention (from the original lab assignment):
    white pixels -> target region     -> label 0  (the positive class)
    black pixels -> background region -> label 1
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from tqdm import tqdm

from hsi_reader import read_cube

TARGET_LABEL = 0  # white mask pixels
BACKGROUND_LABEL = 1  # black mask pixels
BASELINE_NAME = "Always background (baseline)"


@dataclass(frozen=True)
class CubeConfig:
    """Inclusive 0-based band range kept from each cube (92 of 100 bands)."""

    first_band: int = 8
    last_band: int = 99


@dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray  # image name of every row
    positions: dict  # image name -> (flat pixel index per row, (height, width)) or None


# --------------------------------------------------------------------------- #
# Conversion .dat + mask -> .npz
# --------------------------------------------------------------------------- #


def read_mask(mask_path: Path, expected_shape: tuple[int, int]) -> np.ndarray:
    """Read a binary mask image and validate its spatial size."""
    mask_bgr = cv2.imread(str(mask_path), cv2.IMREAD_COLOR)
    if mask_bgr is None:
        raise FileNotFoundError(f"Mask file could not be read: {mask_path}")
    if mask_bgr.shape[:2] != expected_shape:
        raise ValueError(
            f"Mask shape {mask_bgr.shape[:2]} does not match cube shape "
            f"{expected_shape} for mask {mask_path}"
        )
    return mask_bgr


def extract_mask_indices(
    mask_bgr: np.ndarray,
    white_threshold: int = 250,
    black_threshold: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean target (white) and background (black) masks.

    Pixels that are neither white nor black are left out of the dataset.
    """
    target = np.all(mask_bgr >= white_threshold, axis=-1)
    background = np.all(mask_bgr <= black_threshold, axis=-1)
    if not target.any():
        raise ValueError("No white/target pixels found in the mask.")
    if not background.any():
        raise ValueError("No black/background pixels found in the mask.")
    return target, background


def convert_dat_to_npz(data_dir: Path, output_dir: Path, cube_config: CubeConfig) -> int:
    """Convert every `<name>.dat` + `<name>_mask.png` pair into `<name>.npz`.

    Rows are ordered target pixels first, then background pixels (row-major
    within each), as in the original lab files. `positions` stores the flat
    pixel index of every row so predictions can be drawn back on the image.
    """
    dat_files = sorted(data_dir.glob("*.dat"))
    if not dat_files:
        raise FileNotFoundError(f"No .dat files found in {data_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    for dat_path in tqdm(dat_files, desc="Converting cubes"):
        cube = read_cube(dat_path, cube_config.first_band, cube_config.last_band)
        mask_path = dat_path.with_name(f"{dat_path.stem}_mask.png")
        target, background = extract_mask_indices(read_mask(mask_path, cube.shape[:2]))

        positions = np.concatenate([np.flatnonzero(target), np.flatnonzero(background)])
        X = cube.reshape(-1, cube.shape[-1])[positions]
        y = np.concatenate(
            [
                np.full(int(target.sum()), TARGET_LABEL, dtype=np.int64),
                np.full(int(background.sum()), BACKGROUND_LABEL, dtype=np.int64),
            ]
        )
        np.savez_compressed(
            output_dir / f"{dat_path.stem}.npz",
            X=X.astype(np.float32),
            y=y,
            positions=positions.astype(np.int64),
            image_shape=np.asarray(cube.shape[:2], dtype=np.int64),
        )
    return len(dat_files)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


def load_npz_dataset(npz_dir: Path) -> Dataset:
    """Stack all `.npz` files; the file stem becomes each row's group."""
    npz_files = sorted(npz_dir.glob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No .npz files found in {npz_dir}")

    X_parts, y_parts, group_parts, positions = [], [], [], {}
    for npz_path in tqdm(npz_files, desc="Loading npz files"):
        with np.load(npz_path, allow_pickle=False) as data:
            if "X" not in data or "y" not in data:
                raise KeyError(f"{npz_path} must contain arrays named 'X' and 'y'.")
            X_i, y_i = data["X"], data["y"]
            if X_i.shape[0] != y_i.shape[0]:
                raise RuntimeError(f"{npz_path}: X and y have different lengths.")
            if "positions" in data and "image_shape" in data:
                positions[npz_path.stem] = (data["positions"], tuple(data["image_shape"]))
            else:
                positions[npz_path.stem] = None
        X_parts.append(X_i.astype(np.float32))
        y_parts.append(y_i.astype(np.int64))
        group_parts.append(np.full(y_i.shape[0], npz_path.stem))

    return Dataset(
        X=np.vstack(X_parts),
        y=np.concatenate(y_parts),
        groups=np.concatenate(group_parts),
        positions=positions,
    )


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #


def assert_no_group_overlap(groups: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray) -> None:
    """Raise if any image contributes pixels to both train and test."""
    shared = np.intersect1d(np.unique(groups[train_idx]), np.unique(groups[test_idx]))
    if shared.size:
        raise RuntimeError(f"Data leakage: images in both train and test: {shared.tolist()}")


def leave_one_image_out(groups: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """One split per image: test = that image, train = every other image."""
    images = np.unique(groups)
    if images.size < 2:
        raise ValueError("Leave-one-image-out needs at least two images.")
    splits = []
    for image in images:
        test_idx = np.flatnonzero(groups == image)
        train_idx = np.flatnonzero(groups != image)
        assert_no_group_overlap(groups, train_idx, test_idx)
        splits.append((str(image), train_idx, test_idx))
    return splits


def random_pixel_split(
    y: np.ndarray, test_size: float, random_state: int
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified random pixel split (the original method; leaky)."""
    idx = np.arange(y.shape[0])
    train_idx, test_idx = train_test_split(
        idx, test_size=test_size, random_state=random_state, stratify=y
    )
    return np.sort(train_idx), np.sort(test_idx)


def subsample_train(
    train_idx: np.ndarray, y: np.ndarray, max_samples: int | None, random_state: int
) -> np.ndarray:
    """Optionally reduce training pixels (stratified) to save time and memory."""
    if max_samples is None or train_idx.size <= max_samples:
        return train_idx
    keep, _ = train_test_split(
        train_idx,
        train_size=max_samples,
        random_state=random_state,
        stratify=y[train_idx],
    )
    return np.sort(keep)


# --------------------------------------------------------------------------- #
# Models and metrics
# --------------------------------------------------------------------------- #


def build_models(random_state: int = 42) -> dict[str, object]:
    return {
        BASELINE_NAME: DummyClassifier(strategy="constant", constant=BACKGROUND_LABEL),
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state),
        ),
        "Linear SVM": make_pipeline(
            StandardScaler(),
            LinearSVC(class_weight="balanced", random_state=random_state, max_iter=20000),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def score_for_label(model: object, X: np.ndarray, positive_label: int) -> np.ndarray:
    """Continuous score where higher means 'more likely positive_label'."""
    classes = np.asarray(model.classes_)
    if hasattr(model, "predict_proba"):
        label_index = np.flatnonzero(classes == positive_label)
        if label_index.size != 1:
            # e.g. a constant baseline that never saw/predicts the positive label
            return np.zeros(X.shape[0])
        return model.predict_proba(X)[:, label_index[0]]
    if hasattr(model, "decision_function"):
        decision = model.decision_function(X)
        if decision.ndim != 1 or classes.size != 2:
            raise ValueError("Only binary decision_function output is supported.")
        return decision if classes[1] == positive_label else -decision
    raise TypeError("Model must expose predict_proba or decision_function.")


def _ratio(num: float, den: float) -> float:
    return num / den if den else float("nan")


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    positive_label: int = TARGET_LABEL,
    negative_label: int = BACKGROUND_LABEL,
) -> dict[str, float]:
    """Metrics for `positive_label`, computed directly from the confusion matrix.

    Precision is NaN when the model predicts no positives (e.g. the baseline).
    """
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[negative_label, positive_label]
    ).ravel()
    precision = _ratio(tp, tp + fp)
    sensitivity = _ratio(tp, tp + fn)
    specificity = _ratio(tn, tn + fp)
    f1 = _ratio(2 * tp, 2 * tp + fp + fn)
    y_true_pos = (y_true == positive_label).astype(int)
    has_both = 0 < y_true_pos.sum() < y_true_pos.size
    return {
        "n_test": int(y_true.size),
        "n_target": int(tp + fn),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "Precision": precision,
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "F1": f1,
        "Balanced_Accuracy": (sensitivity + specificity) / 2,
        "Accuracy": _ratio(tp + tn, tp + tn + fp + fn),
        "PR_AUC": average_precision_score(y_true_pos, y_score) if has_both else float("nan"),
        "ROC_AUC": roc_auc_score(y_true_pos, y_score) if has_both else float("nan"),
    }


# --------------------------------------------------------------------------- #
# Prediction maps
# --------------------------------------------------------------------------- #


def save_prediction_map(
    path: Path,
    X_image: np.ndarray,
    positions: np.ndarray,
    shape: tuple[int, int],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    positive_label: int = TARGET_LABEL,
) -> None:
    """Pseudo-RGB of the test image with TP (green), FP (red), FN (blue)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h, w = shape
    rgb = np.zeros((h * w, 3), dtype=np.float32)
    # approx. red / green / blue bands within the 92-band cube
    rgb[positions] = X_image[:, [37, 10, 2]]
    rgb = rgb.reshape(h, w, 3)
    rgb = (rgb - rgb.min((0, 1))) / (np.ptp(rgb, axis=(0, 1)) + 1e-9)
    rgb = np.sqrt(rgb)

    overlay = np.zeros((h * w, 4), dtype=np.float32)
    pos_t, pos_p = y_true == positive_label, y_pred == positive_label
    overlay[positions[pos_t & pos_p]] = (0, 1, 0, 0.55)  # TP
    overlay[positions[~pos_t & pos_p]] = (1, 0, 0, 0.7)  # FP
    overlay[positions[pos_t & ~pos_p]] = (0, 0.3, 1, 0.7)  # FN

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.imshow(rgb)
    ax.imshow(overlay.reshape(h, w, 4))
    ax.contour((np.isin(np.arange(h * w), positions[pos_t])).reshape(h, w), colors="yellow", linewidths=0.8)
    ax.set_title(f"{title}\ngreen=TP  red=FP  blue=FN  yellow=labelled target outline")
    ax.axis("off")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Experiment
# --------------------------------------------------------------------------- #


def run_split(
    ds: Dataset,
    evaluation: str,
    train_name: str,
    test_name: str,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    args: argparse.Namespace,
) -> list[dict]:
    rows = []
    train_idx = subsample_train(train_idx, ds.y, args.max_train_samples, args.random_state)
    X_train, y_train = ds.X[train_idx], ds.y[train_idx]
    X_test, y_test = ds.X[test_idx], ds.y[test_idx]

    for model_name, model in build_models(args.random_state).items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_score = score_for_label(model, X_test, args.positive_label)
        metrics = evaluate_predictions(y_test, y_pred, y_score, positive_label=args.positive_label)
        rows.append(
            {
                "Evaluation": evaluation,
                "Train": train_name,
                "Test": test_name,
                "n_train": int(train_idx.size),
                "Model": model_name,
                **metrics,
            }
        )
        print(f"  {evaluation:<22} test={test_name:<34} {model_name:<30} "
              f"F1={metrics['F1']:.4f} PR_AUC={metrics['PR_AUC']:.4f}", flush=True)

        if args.save_predictions and model_name != BASELINE_NAME:
            out = args.results.parent / "predictions" / (
                f"{evaluation.split()[0]}__{test_name.replace(' ', '_')}__"
                f"{model_name.lower().replace(' ', '_')}.npz"
            )
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, test_idx=test_idx, y_true=y_test, y_pred=y_pred, y_score=y_score)

        pos_info = ds.positions.get(test_name)
        if args.maps and pos_info is not None and model_name != BASELINE_NAME:
            positions, shape = pos_info
            safe = model_name.lower().replace(" ", "_")
            save_prediction_map(
                args.results.parent / "maps" / f"{test_name}__{safe}.png",
                X_test, positions, shape, y_test, y_pred,
                title=f"train={train_name} -> test={test_name} | {model_name}",
                positive_label=args.positive_label,
            )
    return rows


def run_experiment(ds: Dataset, args: argparse.Namespace) -> pd.DataFrame:
    rows: list[dict] = []
    images = np.unique(ds.groups)

    for test_image, train_idx, test_idx in leave_one_image_out(ds.groups):
        train_name = "+".join(str(i) for i in images if i != test_image)
        rows += run_split(ds, "leave-one-image-out", train_name, test_image, train_idx, test_idx, args)

    if not args.skip_random_split:
        train_idx, test_idx = random_pixel_split(ds.y, args.test_size, args.random_state)
        rows += run_split(
            ds, "random-pixel (leaky)", "random pixels", "random pixels",
            train_idx, test_idx, args,
        )
    return pd.DataFrame(rows)


def save_results(results: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    output_path.with_suffix(".json").write_text(
        json.dumps(results.to_dict(orient="records"), indent=2), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify hyperspectral pixel spectra with classical ML models."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--npz-dir", type=Path, default=Path("data_npz"))
    parser.add_argument("--results", type=Path, default=Path("results/model_results.csv"))
    parser.add_argument("--convert", action="store_true", help="Convert .dat + mask files to .npz first.")
    parser.add_argument("--test-size", type=float, default=0.1, help="Only for the random-pixel comparison split.")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--positive-label", type=int, default=TARGET_LABEL)
    parser.add_argument("--skip-random-split", action="store_true", help="Skip the leaky comparison split.")
    parser.add_argument("--max-train-samples", type=int, default=None,
                        help="Stratified subsample of training pixels per split (saves time/memory).")
    parser.add_argument("--maps", action="store_true",
                        help="Save TP/FP/FN maps (needs 'positions' in the .npz, i.e. files made with --convert).")
    parser.add_argument("--save-predictions", action="store_true",
                        help="Save per-pixel predictions and scores to <results dir>/predictions/*.npz.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.convert:
        count = convert_dat_to_npz(args.data_dir, args.npz_dir, CubeConfig())
        print(f"Converted {count} .dat files to .npz archives.")

    ds = load_npz_dataset(args.npz_dir)
    print(f"Dataset: X={ds.X.shape}, images={list(np.unique(ds.groups))}")
    for image in np.unique(ds.groups):
        labels, counts = np.unique(ds.y[ds.groups == image], return_counts=True)
        print(f"  {image}: {dict(zip(labels.tolist(), counts.tolist()))}")

    results = run_experiment(ds, args)
    cols = ["Evaluation", "Test", "Model", "n_target", "TP", "FP", "FN", "TN",
            "Precision", "Sensitivity", "F1", "PR_AUC", "Balanced_Accuracy"]
    print("\nResults (positive class = label %d):" % args.positive_label)
    with pd.option_context("display.width", 250, "display.float_format", "{:.4f}".format):
        print(results[cols].to_string(index=False))

    save_results(results, args.results)
    print(f"\nSaved results to {args.results}")


if __name__ == "__main__":
    main()
