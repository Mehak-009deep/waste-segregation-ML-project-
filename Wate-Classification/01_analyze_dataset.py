"""Step 1 - Dataset audit: counts, imbalance, corrupt files, duplicates, image sizes."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from waste_common import (CLASSES, DATASET_DIR, RESULTS_DIR, file_md5, list_images,
                          read_image, save_json)


def main():
    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {DATASET_DIR}")

    counts, corrupt, sizes, seen, dups = {}, [], [], {}, []
    for cls in CLASSES:
        paths = list_images(DATASET_DIR / cls)
        counts[cls] = len(paths)
        for p in paths:
            img = read_image(p)
            if img is None:
                corrupt.append(str(p))
                continue
            sizes.append(img.shape[:2])
            h = file_md5(p)
            if h in seen:
                dups.append((str(p), seen[h]))
            else:
                seen[h] = str(p)

    total = sum(counts.values())
    print("Dataset distribution\n" + "-" * 34)
    for c, n in counts.items():
        print(f"{c:<10}: {n:5d}  ({100 * n / max(total, 1):5.1f}%)")
    print("-" * 34)
    print(f"Total images     : {total}")
    nonzero = [n for n in counts.values() if n > 0]
    ratio = max(nonzero) / min(nonzero) if nonzero else 0
    print(f"Imbalance ratio  : {ratio:.1f}x (largest / smallest class)")
    print(f"Corrupt files    : {len(corrupt)}")
    print(f"Exact duplicates : {len(dups)}  (removed automatically in step 2)")
    if sizes:
        a = np.array(sizes)
        print(f"Image size (HxW) : min {a.min(0)}, max {a.max(0)}, median {np.median(a, 0)}")
    if ratio > 3:
        print("NOTE: classes are imbalanced - judge models by macro-F1, not accuracy alone.")

    plt.figure(figsize=(8, 5))
    bars = plt.bar(counts.keys(), counts.values(), color="#2b5c8f")
    for b in bars:
        plt.text(b.get_x() + b.get_width() / 2, b.get_height() + 3,
                 int(b.get_height()), ha="center")
    plt.title("Dataset class distribution")
    plt.ylabel("Image count")
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    out = RESULTS_DIR / "class_distribution.png"
    plt.savefig(out, dpi=200)
    plt.close()

    save_json({"counts": counts, "total": total, "imbalance_ratio": ratio,
               "corrupt": corrupt, "duplicates": dups}, RESULTS_DIR / "dataset_report.json")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
