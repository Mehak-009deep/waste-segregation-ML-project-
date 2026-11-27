"""Step 8 - Predict one image.   python 08_predict.py --model yolo --image path/to/img.jpg"""
import argparse
import pickle
import sys

import numpy as np

from waste_common import BIN_MAPPING, CLASSES, MODELS_DIR, read_image


def predict_ml(path):
    from waste_features import extract_features
    with open(MODELS_DIR / "best_ml_model.pkl", "rb") as f:
        bundle = pickle.load(f)           # only load pickle files you created yourself
    img = read_image(path)
    if img is None:
        raise ValueError("Could not read image.")
    feats = extract_features(img).reshape(1, -1)
    if feats.shape[1] != bundle["feature_count"]:
        raise ValueError("Feature size mismatch - re-run steps 3 and 4.")
    probs = bundle["model"].predict_proba(feats)[0]
    classes = bundle["model"].classes_
    out = np.zeros(len(CLASSES))
    out[np.asarray(classes, dtype=int)] = probs
    return out


def predict_cnn(path):
    import tensorflow as tf
    model = tf.keras.models.load_model(MODELS_DIR / "cnn_best.keras")
    size = model.input_shape[1:3]
    img = tf.keras.utils.load_img(path, target_size=size)
    arr = tf.keras.utils.img_to_array(img)[None]
    return model.predict(arr, verbose=0)[0]


def predict_yolo(path):
    from ultralytics import YOLO
    r = YOLO(str(MODELS_DIR / "yolo_best.pt")).predict(path, imgsz=224, verbose=False)[0]
    out = np.zeros(len(CLASSES))
    for i, p in enumerate(r.probs.data.cpu().numpy()):
        out[CLASSES.index(r.names[i])] = p
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ml", "cnn", "yolo"], default="yolo")
    ap.add_argument("--image", required=True)
    ap.add_argument("--threshold", type=float, default=0.60)
    a = ap.parse_args()

    probs = {"ml": predict_ml, "cnn": predict_cnn, "yolo": predict_yolo}[a.model](a.image)
    order = np.argsort(probs)[::-1]
    top = CLASSES[order[0]]
    print(f"\nModel: {a.model.upper()}")
    if probs[order[0]] < a.threshold:
        print(f"Prediction: UNCERTAIN (best guess {top}, {probs[order[0]] * 100:.1f}%) - check manually")
    else:
        print(f"Prediction: {top.upper()} ({probs[order[0]] * 100:.1f}%)  ->  {BIN_MAPPING[top]}")
    print("\nTop 3:")
    for i in order[:3]:
        print(f"  {CLASSES[i]:10} {probs[i] * 100:6.2f}%")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        sys.exit(f"ERROR: {e}")
