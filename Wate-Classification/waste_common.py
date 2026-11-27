"""Shared configuration and helpers for the Smart Waste Classification project."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"        # raw images: dataset/<class>/*.jpg
SPLIT_DIR = ROOT / "data_split"       # created once: data_split/{train,val,test}/<class>
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15          # test = remaining 15 %

BIN_MAPPING = {
    "cardboard": "Paper/Cardboard Bin",
    "glass": "Glass Recycling Bin",
    "metal": "Metal Recycling Bin",
    "paper": "Paper Recycling Bin",
    "plastic": "Plastic Recycling Bin",
    "trash": "General Waste Bin",
}

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


def list_images(folder):
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.rglob("*")
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def read_image(path):
    """Read an image as BGR. Works with non-ASCII paths. Returns None if unreadable."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, default=_json_default)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_metrics(y_true, y_pred, model_name, split="test"):
    from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                                 precision_score, recall_score)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = np.arange(len(CLASSES))
    kw = dict(labels=labels, zero_division=0)
    return {
        "model": model_name,
        "split": split,
        "num_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", **kw)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", **kw)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", **kw)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", **kw)),
        "per_class": classification_report(y_true, y_pred, labels=labels,
                                          target_names=CLASSES, output_dict=True,
                                          zero_division=0),
    }


def print_metrics(m):
    print("\n" + "=" * 60)
    print(f"{m['model']}  |  {m['split'].upper()} set ({m['num_samples']} images)")
    print("=" * 60)
    print(f"Accuracy       : {m['accuracy'] * 100:6.2f}%")
    print(f"Precision macro: {m['precision_macro'] * 100:6.2f}%")
    print(f"Recall macro   : {m['recall_macro'] * 100:6.2f}%")
    print(f"F1 macro       : {m['f1_macro'] * 100:6.2f}%")
    print(f"F1 weighted    : {m['f1_weighted'] * 100:6.2f}%")
    print("\nPer-class:")
    for c in CLASSES:
        r = m["per_class"][c]
        print(f"  {c:10} P={r['precision']:.2f} R={r['recall']:.2f} "
              f"F1={r['f1-score']:.2f} n={int(r['support'])}")


def save_confusion_matrix(y_true, y_pred, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(CLASSES)))
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(
        ax=ax, cmap="Blues", xticks_rotation=35, colorbar=False)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)


def require_split():
    for s in ("train", "val", "test"):
        if not (SPLIT_DIR / s).is_dir():
            raise FileNotFoundError(
                f"{SPLIT_DIR / s} not found. Run 02_prepare_split.py first.")
