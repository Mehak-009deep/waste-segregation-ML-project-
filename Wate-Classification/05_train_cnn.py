"""Step 5 - CNN. Default: MobileNetV2 transfer learning. Use --backbone scratch for a plain CNN.

Train on TRAIN, early-stop on VAL, report on TEST once.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

from waste_common import (CLASSES, MODELS_DIR, RESULTS_DIR, SEED, SPLIT_DIR, compute_metrics,
                          list_images, print_metrics, require_split, save_confusion_matrix,
                          save_json)

IMG_SIZE = (224, 224)
BATCH = 32
L = tf.keras.layers


def load_ds(split, shuffle):
    ds = tf.keras.utils.image_dataset_from_directory(
        str(SPLIT_DIR / split), class_names=CLASSES, label_mode="int",
        image_size=IMG_SIZE, batch_size=BATCH, shuffle=shuffle, seed=SEED)
    return ds.prefetch(tf.data.AUTOTUNE)


def augmentation():
    return tf.keras.Sequential([L.RandomFlip("horizontal"), L.RandomRotation(0.10),
                                L.RandomZoom(0.15), L.RandomContrast(0.15),
                                L.RandomTranslation(0.10, 0.10)], name="augmentation")


def build_model(backbone):
    inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
    x = augmentation()(inputs)          # active only during training
    base = None
    if backbone == "mobilenetv2":
        base = tf.keras.applications.MobileNetV2(
            input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet")
        base.trainable = False
        x = L.Rescaling(1 / 127.5, offset=-1)(x)       # MobileNetV2 expects [-1, 1]
        x = base(x, training=False)
        x = L.GlobalAveragePooling2D()(x)
        x = L.Dropout(0.3)(x)
    else:
        x = L.Rescaling(1 / 255.0)(x)
        for f in (32, 64, 128, 256):
            x = L.Conv2D(f, 3, padding="same", activation="relu")(x)
            x = L.BatchNormalization()(x)
            x = L.MaxPooling2D()(x)
        x = L.GlobalAveragePooling2D()(x)
        x = L.Dense(256, activation="relu")(x)
        x = L.Dropout(0.5)(x)
    outputs = L.Dense(len(CLASSES), activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="waste_cnn"), base


def fit(model, train_ds, val_ds, epochs, lr, class_weight):
    model.compile(tf.keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", ["accuracy"])
    cbs = [tf.keras.callbacks.EarlyStopping("val_loss", patience=5, restore_best_weights=True),
           tf.keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=2, min_lr=1e-7)]
    return model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                     callbacks=cbs, class_weight=class_weight).history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["mobilenetv2", "scratch"], default="mobilenetv2")
    args = ap.parse_args()
    require_split()
    tf.keras.utils.set_random_seed(SEED)

    train_ds, val_ds, test_ds = load_ds("train", True), load_ds("val", False), load_ds("test", False)

    counts = [len(list_images(SPLIT_DIR / "train" / c)) for c in CLASSES]
    y_tr = np.repeat(np.arange(len(CLASSES)), counts)
    cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=y_tr)))
    print("Class weights:", {CLASSES[k]: round(float(v), 2) for k, v in cw.items()})

    model, base = build_model(args.backbone)
    history = {}

    def merge(h):
        for k, v in h.items():
            history.setdefault(k, []).extend(v)

    if args.backbone == "mobilenetv2":
        print("\nPhase 1: training classifier head (backbone frozen)")
        merge(fit(model, train_ds, val_ds, 15, 1e-3, cw))
        print("\nPhase 2: fine-tuning top 40 backbone layers")
        base.trainable = True
        for layer in base.layers[:-40]:
            layer.trainable = False
        for layer in base.layers[-40:]:
            if isinstance(layer, L.BatchNormalization):
                layer.trainable = False
        merge(fit(model, train_ds, val_ds, 15, 1e-5, cw))
    else:
        merge(fit(model, train_ds, val_ds, 40, 1e-3, cw))

    y_true = np.concatenate([y.numpy() for _, y in test_ds])
    y_pred = np.argmax(model.predict(test_ds, verbose=0), axis=1)
    metrics = compute_metrics(y_true, y_pred, f"CNN ({args.backbone})", "test")
    metrics["best_val_accuracy"] = float(max(history["val_accuracy"]))
    print_metrics(metrics)

    model.save(MODELS_DIR / "cnn_best.keras")
    save_json(metrics, RESULTS_DIR / "cnn_test_metrics.json")
    save_confusion_matrix(y_true, y_pred, f"CNN ({args.backbone}) - test confusion matrix",
                          RESULTS_DIR / "cnn_confusion_matrix.png")
    for key, title in (("accuracy", "Accuracy"), ("loss", "Loss")):
        plt.figure(figsize=(8, 5))
        plt.plot(history[key], label=f"train {key}")
        plt.plot(history[f"val_{key}"], label=f"val {key}")
        plt.title(f"CNN training - {title}")
        plt.xlabel("Epoch")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / f"cnn_{key}.png", dpi=200)
        plt.close()
    print(f"\nSaved model -> {MODELS_DIR / 'cnn_best.keras'}")


if __name__ == "__main__":
    main()
