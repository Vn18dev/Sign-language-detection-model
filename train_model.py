"""
Step 2 - train the classifier.

Run:  python train_model.py

Compares a Random Forest, an SVM and a small MLP with 5-fold cross
validation on the landmark features, keeps whichever wins, prints a
per-word report and writes models/sign_model.joblib.
"""

import os
import sys
from pathlib import Path


def use_project_environment():
    """Restart under this project’s venv when launched by another Python."""
    project_dir = Path(__file__).resolve().parent
    if os.name == "nt":
        project_python = project_dir / ".venv" / "Scripts" / "python.exe"
    else:
        project_python = project_dir / ".venv" / "bin" / "python"

    if project_python.is_file() and Path(sys.executable).resolve() != project_python.resolve():
        os.execv(str(project_python), [str(project_python), str(Path(__file__).resolve()), *sys.argv[1:]])


use_project_environment()

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config


CANDIDATES = {
    "RandomForest": Pipeline([
        ("scale", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=400, max_depth=None, min_samples_leaf=1,
            n_jobs=-1, random_state=42)),
    ]),
    "SVM_RBF": Pipeline([
        ("scale", StandardScaler()),
        ("clf", SVC(C=10.0, gamma="scale", probability=True, random_state=42)),
    ]),
    "MLP": Pipeline([
        ("scale", StandardScaler()),
        ("clf", MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=800,
                              early_stopping=True, random_state=42)),
    ]),
}


def load_dataset():
    if not config.DATASET_CSV.exists():
        raise SystemExit(
            f"No dataset at {config.DATASET_CSV}.\nRun:  python collect_data.py  first."
        )
    df = pd.read_csv(config.DATASET_CSV)
    feature_cols = [f"f{i}" for i in range(config.NUM_FEATURES)]
    df = df.dropna(subset=feature_cols + ["label"])
    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy()

    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features, {len(set(y))} classes")
    for lbl, n in sorted(pd.Series(y).value_counts().items()):
        print(f"  {lbl:<12} {n}")
    if pd.Series(y).value_counts().min() < 30:
        print("\n[warning] some words have very few samples - collect more for a usable model.")
    return X, y


def main():
    X, y = load_dataset()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\nCross-validating candidates (5-fold on the training split)...")
    min_class_count = int(pd.Series(y_tr).value_counts().min())
    cv_folds = max(2, min(5, min_class_count))
    scores = {}
    for name, pipe in CANDIDATES.items():
        cv = cross_val_score(pipe, X_tr, y_tr, cv=cv_folds, n_jobs=-1)
        scores[name] = float(cv.mean())
        print(f"  {name:<14} {cv.mean():.4f}  (+/- {cv.std():.4f})")

    best_name = max(scores, key=lambda k: scores[k])
    best = CANDIDATES[best_name]
    print(f"\nWinner: {best_name}. Fitting on the full training split...")
    best.fit(X_tr, y_tr)

    y_pred = best.predict(X_te)
    acc = accuracy_score(y_te, y_pred)
    print(f"\nHeld-out test accuracy: {acc:.4f}\n")
    print(classification_report(y_te, y_pred, digits=3))

    labels = sorted(set(y))
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_te, y_pred, labels=labels, xticks_rotation=45, cmap="Blues", ax=ax, colorbar=False
    )
    ax.set_title(f"{best_name} - test accuracy {acc:.3f}")
    fig.tight_layout()
    fig.savefig(config.CONFUSION_PNG, dpi=150)
    print(f"Confusion matrix -> {config.CONFUSION_PNG}")

    joblib.dump(
        {"pipeline": best, "labels": list(best.named_steps["clf"].classes_),
         "algorithm": best_name, "test_accuracy": float(acc)},
        config.MODEL_PATH,
    )
    print(f"Model            -> {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
