"""Step 4 - Classical ML. Fit on TRAIN, choose best model on VAL, report on TEST once."""
import pickle

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from waste_common import (CLASSES, MODELS_DIR, RESULTS_DIR, SEED, compute_metrics,
                          print_metrics, save_confusion_matrix, save_json)


def load(split):
    d = np.load(RESULTS_DIR / f"features_{split}.npz")
    return d["X"], d["y"]


def make_models():
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=400, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
        "KNN": Pipeline([("scaler", StandardScaler()),
                         ("clf", KNeighborsClassifier(n_neighbors=5, weights="distance"))]),
        "Logistic Regression": Pipeline([("scaler", StandardScaler()),
                                         ("clf", LogisticRegression(
                                             max_iter=3000, class_weight="balanced",
                                             random_state=SEED))]),
        "SVM (RBF)": Pipeline([("scaler", StandardScaler()),
                               ("clf", SVC(kernel="rbf", C=10, gamma="scale", probability=True,
                                           class_weight="balanced", random_state=SEED))]),
    }


def main():
    X_tr, y_tr = load("train")
    X_va, y_va = load("val")
    X_te, y_te = load("test")
    print(f"train={len(X_tr)} val={len(X_va)} test={len(X_te)} features={X_tr.shape[1]}")

    val_scores, best = {}, (None, None, -1.0)
    for name, model in make_models().items():
        print(f"\nTraining {name} ...")
        model.fit(X_tr, y_tr)
        m = compute_metrics(y_va, model.predict(X_va), name, "val")
        val_scores[name] = {k: m[k] for k in ("accuracy", "f1_macro", "f1_weighted")}
        print(f"  VAL accuracy={m['accuracy'] * 100:.2f}%  macro-F1={m['f1_macro'] * 100:.2f}%")
        if m["f1_macro"] > best[2]:
            best = (name, model, m["f1_macro"])

    name, model, _ = best
    print(f"\nBest model on VALIDATION set: {name}  -> evaluating once on TEST set")
    pred = model.predict(X_te)
    metrics = compute_metrics(y_te, pred, f"ML: {name}", "test")
    metrics["validation_scores_all_models"] = val_scores
    print_metrics(metrics)

    save_json(metrics, RESULTS_DIR / "ml_test_metrics.json")
    save_confusion_matrix(y_te, pred, f"ML: {name} - test confusion matrix",
                          RESULTS_DIR / "ml_confusion_matrix.png")
    with open(MODELS_DIR / "best_ml_model.pkl", "wb") as f:
        pickle.dump({"model": model, "model_name": name, "classes": CLASSES,
                     "feature_count": int(X_tr.shape[1]),
                     "test_accuracy": metrics["accuracy"]}, f)
    print(f"\nSaved model -> {MODELS_DIR / 'best_ml_model.pkl'}")


if __name__ == "__main__":
    main()
