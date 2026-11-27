"""Step 6 - YOLOv8 classification (Ultralytics). Reuses the same data_split/ folders."""
import argparse
import shutil
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from waste_common import (CLASSES, MODELS_DIR, RESULTS_DIR, ROOT, SEED, SPLIT_DIR,
                          compute_metrics, list_images, print_metrics, require_split,
                          save_confusion_matrix, save_json)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--weights", default="yolov8n-cls.pt")
    args = ap.parse_args()
    require_split()

    model = YOLO(args.weights)
    model.train(data=str(SPLIT_DIR), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                workers=0, project=str(ROOT / "runs"), name="waste_yolov8_cls", exist_ok=True,
                patience=7, seed=SEED, plots=True)

    # Do not hard-code the output path: Ultralytics may add "classify/" to it.
    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"best.pt not found in {save_dir}")
    shutil.copy2(best, MODELS_DIR / "yolo_best.pt")

    # Evaluate on TEST set with the same metric code as the other models
    best_model = YOLO(str(best))
    paths, y_true = [], []
    for idx, cls in enumerate(CLASSES):
        for p in list_images(SPLIT_DIR / "test" / cls):
            paths.append(str(p))
            y_true.append(idx)
    y_pred = []
    for r in best_model.predict(source=paths, imgsz=args.imgsz, batch=32,
                                stream=True, verbose=False):
        y_pred.append(CLASSES.index(r.names[int(r.probs.top1)]))

    metrics = compute_metrics(np.array(y_true), np.array(y_pred), "YOLOv8-cls", "test")
    metrics["epochs_requested"] = args.epochs
    print_metrics(metrics)
    save_json(metrics, RESULTS_DIR / "yolo_test_metrics.json")
    save_json({"run_dir": str(save_dir), "results_csv": str(save_dir / "results.csv")},
              RESULTS_DIR / "yolo_run.json")
    save_confusion_matrix(y_true, y_pred, "YOLOv8-cls - test confusion matrix",
                          RESULTS_DIR / "yolo_confusion_matrix.png")
    print(f"\nSaved model -> {MODELS_DIR / 'yolo_best.pt'}")


if __name__ == "__main__":
    main()
