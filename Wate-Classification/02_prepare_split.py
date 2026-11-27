"""Step 2 - Create ONE stratified train/val/test split used by ALL models.

Exact duplicate files are dropped first so the same image cannot land in both
train and test (data leakage).  Output: data_split/{train,val,test}/<class>/
"""
import argparse
import random
import shutil

from waste_common import (CLASSES, DATASET_DIR, RESULTS_DIR, SEED, SPLIT_DIR, TRAIN_RATIO,
                          VAL_RATIO, file_md5, list_images, read_image, save_json)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="delete and rebuild the split")
    args = ap.parse_args()

    if SPLIT_DIR.exists():
        if not args.force:
            print(f"{SPLIT_DIR} already exists. Use --force to rebuild it.")
            return
        shutil.rmtree(SPLIT_DIR)

    rng = random.Random(SEED)
    seen, summary = set(), {}
    for cls in CLASSES:
        if not (DATASET_DIR / cls).is_dir():
            raise FileNotFoundError(f"Missing class folder: {DATASET_DIR / cls}")
        images, dropped = [], 0
        for p in list_images(DATASET_DIR / cls):
            if read_image(p) is None:
                dropped += 1
                continue
            h = file_md5(p)
            if h in seen:
                dropped += 1
                continue
            seen.add(h)
            images.append(p)
        if len(images) < 10:
            raise ValueError(f"Too few usable images in '{cls}': {len(images)}")

        rng.shuffle(images)
        n = len(images)
        n_tr, n_va = int(n * TRAIN_RATIO), int(n * VAL_RATIO)
        parts = {"train": images[:n_tr], "val": images[n_tr:n_tr + n_va],
                 "test": images[n_tr + n_va:]}
        for split, files in parts.items():
            dest = SPLIT_DIR / split / cls
            dest.mkdir(parents=True, exist_ok=True)
            for i, p in enumerate(files):
                shutil.copy2(p, dest / f"{i:05d}_{p.name}")
        summary[cls] = {k: len(v) for k, v in parts.items()} | {"dropped": dropped}
        print(f"{cls:10} train={len(parts['train']):4d} val={len(parts['val']):4d} "
              f"test={len(parts['test']):4d} dropped={dropped}")

    save_json(summary, RESULTS_DIR / "split_summary.json")
    print(f"\nSplit created in {SPLIT_DIR}")


if __name__ == "__main__":
    main()
