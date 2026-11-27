"""Step 3 - Extract hand-crafted features for each split (for the classical ML models)."""
import numpy as np

from waste_common import CLASSES, RESULTS_DIR, SPLIT_DIR, list_images, read_image, require_split
from waste_features import FEATURE_COUNT, extract_features


def main():
    require_split()
    for split in ("train", "val", "test"):
        X, y = [], []
        for idx, cls in enumerate(CLASSES):
            for p in list_images(SPLIT_DIR / split / cls):
                img = read_image(p)
                if img is None:
                    continue
                X.append(extract_features(img))
                y.append(idx)
            print(f"[{split}] {cls:10} done")
        X, y = np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)
        assert X.shape[1] == FEATURE_COUNT, X.shape
        np.savez_compressed(RESULTS_DIR / f"features_{split}.npz", X=X, y=y)
        print(f"[{split}] saved {X.shape}\n")


if __name__ == "__main__":
    main()
