"""Step 7 - Collect metrics of all trained models (same TEST set) and draw comparison charts."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from waste_common import RESULTS_DIR, load_json


def plot_yolo_curves():
    info = RESULTS_DIR / "yolo_run.json"
    if not info.exists():
        return
    csv_path = load_json(info)["results_csv"]
    try:
        with open(csv_path, newline="") as f:
            rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    except FileNotFoundError:
        return
    if not rows:
        return
    for kind, fname in (("loss", "yolo_training_loss.png"), ("accuracy", "yolo_training_accuracy.png")):
        cols = [c for c in rows[0] if kind in c.lower()]
        if not cols:
            continue
        plt.figure(figsize=(8, 5))
        for c in cols:
            plt.plot(range(1, len(rows) + 1), [float(r[c]) for r in rows], label=c)
        plt.xlabel("Epoch")
        plt.title(f"YOLOv8 {kind}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / fname, dpi=200)
        plt.close()


def main():
    files = ["ml_test_metrics.json", "cnn_test_metrics.json", "yolo_test_metrics.json"]
    results = [load_json(RESULTS_DIR / f) for f in files if (RESULTS_DIR / f).exists()]
    if not results:
        raise SystemExit("No *_test_metrics.json found. Train the models first.")

    print(f"{'MODEL':32}{'ACC':>8}{'PREC(m)':>10}{'REC(m)':>9}{'F1(m)':>9}")
    print("-" * 68)
    for r in sorted(results, key=lambda r: -r["f1_macro"]):
        print(f"{r['model']:32}{r['accuracy'] * 100:7.2f}%{r['precision_macro'] * 100:9.2f}%"
              f"{r['recall_macro'] * 100:8.2f}%{r['f1_macro'] * 100:8.2f}%")

    with open(RESULTS_DIR / "model_comparison.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "accuracy", "precision_macro", "recall_macro", "f1_macro"])
        for r in results:
            w.writerow([r["model"], r["accuracy"], r["precision_macro"],
                        r["recall_macro"], r["f1_macro"]])

    names = [r["model"] for r in results]
    x, wd = np.arange(len(names)), 0.38
    plt.figure(figsize=(9, 5))
    b1 = plt.bar(x - wd / 2, [r["accuracy"] * 100 for r in results], wd, label="Accuracy")
    b2 = plt.bar(x + wd / 2, [r["f1_macro"] * 100 for r in results], wd, label="Macro F1")
    for b in list(b1) + list(b2):
        plt.text(b.get_x() + b.get_width() / 2, b.get_height() + 1,
                 f"{b.get_height():.1f}", ha="center", fontsize=9)
    plt.xticks(x, names)
    plt.ylim(0, 105)
    plt.ylabel("Test score (%)")
    plt.title("Model comparison on the same held-out test set")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "model_comparison.png", dpi=250)
    plt.close()
    plot_yolo_curves()
    print(f"\nSaved charts and CSV in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
