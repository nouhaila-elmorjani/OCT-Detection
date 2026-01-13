import argparse
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from .predictor import CLASS_NAMES, OCTPredictor


def collect_image_paths(root_dir: str) -> List[Tuple[str, int]]:

    samples: List[Tuple[str, int]] = []
    for idx, class_name in enumerate(CLASS_NAMES):
        class_dir = os.path.join(root_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        for fname in os.listdir(class_dir):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                samples.append((os.path.join(class_dir, fname), idx))
    return samples


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """Compute confusion matrix without external dependencies."""

    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], output_path: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion matrix",
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def evaluate_dataset(data_dir: str, model_path: str = "Trained_Model.keras") -> Dict[str, float]:
    predictor = OCTPredictor(model_path=model_path)
    samples = collect_image_paths(data_dir)

    if not samples:
        raise ValueError(f"No images found under {data_dir}. Expected class subfolders for {CLASS_NAMES}.")

    y_true: List[int] = []
    y_pred: List[int] = []

    for image_path, true_idx in samples:
        label, _, _ = predictor.predict(image_path)
        pred_idx = CLASS_NAMES.index(label)
        y_true.append(true_idx)
        y_pred.append(pred_idx)

    y_true_arr = np.array(y_true, dtype=int)
    y_pred_arr = np.array(y_pred, dtype=int)

    accuracy = float((y_true_arr == y_pred_arr).mean())
    cm = confusion_matrix(y_true_arr, y_pred_arr, num_classes=len(CLASS_NAMES))

    cm_path = os.path.join(data_dir, "confusion_matrix.png")
    plot_confusion_matrix(cm, CLASS_NAMES, cm_path)

    return {"accuracy": accuracy, "confusion_matrix_path": cm_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OCT model on a labeled dataset.")
    parser.add_argument("--data-dir", required=True, help="Path to root folder with class subfolders (CNV, DME, DRUSEN, NORMAL).")
    parser.add_argument("--model-path", default="Trained_Model.keras", help="Path to the trained Keras model.")
    args = parser.parse_args()

    metrics = evaluate_dataset(args.data_dir, model_path=args.model_path)

    print(f"Accuracy: {metrics['accuracy'] * 100:.2f}%")
    print(f"Confusion matrix saved to: {metrics['confusion_matrix_path']}")


if __name__ == "__main__":
    main()
