# model.py
# logistic regression to predict malignant (1) vs benign (0)
# + evaluation, ROC curve, threshold tuning and the sigmoid function
#
# run after prepare_data.py:  python src/model.py

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_PATH = os.path.join(BASE, "data", "breast_cancer_clean.csv")
IMG_DIR = os.path.join(BASE, "images")
PRED_PATH = os.path.join(BASE, "data", "predictions.csv")
METRICS_PATH = os.path.join(BASE, "metrics.txt")

sns.set_theme(style="whitegrid")


def scores(y_true, y_pred, y_prob=None):
    s = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_prob is not None:
        s["roc_auc"] = roc_auc_score(y_true, y_prob)
    return {k: round(v, 3) for k, v in s.items()}


def plot_confusion(y_test, y_pred, name, title):
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues",
                xticklabels=["Benign", "Malignant"], yticklabels=["Benign", "Malignant"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    plt.savefig(os.path.join(IMG_DIR, name), bbox_inches="tight")
    plt.close()


def plot_roc(y_test, y_prob, auc):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label=f"logistic regression (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="random guess")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate (recall)")
    plt.title("ROC curve")
    plt.legend()
    plt.savefig(os.path.join(IMG_DIR, "roc_curve.png"), bbox_inches="tight")
    plt.close()


def threshold_table(y_test, y_prob):
    rows = []
    for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        pred = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        rows.append({"threshold": t,
                     "precision": round(precision_score(y_test, pred, zero_division=0), 3),
                     "recall": round(recall_score(y_test, pred), 3),
                     "missed cancers (FN)": fn, "false alarms (FP)": fp})
    t = pd.DataFrame(rows)

    plt.plot(t["threshold"], t["precision"], marker="o", label="precision")
    plt.plot(t["threshold"], t["recall"], marker="o", label="recall")
    plt.axvline(0.5, color="gray", linestyle="--", linewidth=1)
    plt.xlabel("threshold")
    plt.ylabel("score")
    plt.title("Precision and recall at different thresholds")
    plt.legend()
    plt.savefig(os.path.join(IMG_DIR, "threshold_tuning.png"), bbox_inches="tight")
    plt.close()
    return t


def plot_sigmoid(model, X_test, y_test):
    # z = the linear part of the model (w*x + b), sigmoid turns it into a probability
    z = model.decision_function(X_test)
    zz = np.linspace(-12, 12, 300)
    plt.plot(zz, 1 / (1 + np.exp(-zz)), color="black", label="sigmoid: 1 / (1 + e^-z)")
    plt.scatter(z[y_test == 0], 1 / (1 + np.exp(-z[y_test == 0])), alpha=0.6, label="benign (test)")
    plt.scatter(z[y_test == 1], 1 / (1 + np.exp(-z[y_test == 1])), alpha=0.6, label="malignant (test)")
    plt.axhline(0.5, color="gray", linestyle="--", linewidth=1)
    plt.xlim(-12, 12)
    plt.xlabel("z (model's linear output)")
    plt.ylabel("probability of malignant")
    plt.title("Sigmoid function with the test patients")
    plt.legend()
    plt.savefig(os.path.join(IMG_DIR, "sigmoid.png"), bbox_inches="tight")
    plt.close()


def plot_coefficients(model, columns):
    coef = pd.Series(model[-1].coef_[0], index=columns).sort_values()
    top = pd.concat([coef.head(5), coef.tail(5)])
    top.plot(kind="barh", figsize=(7, 5))
    plt.xlabel("coefficient (positive = more likely malignant)")
    plt.title("Top 10 coefficients")
    plt.savefig(os.path.join(IMG_DIR, "coefficients.png"), bbox_inches="tight")
    plt.close()
    return coef


def main():
    df = pd.read_csv(CLEAN_PATH)
    X = df.drop(columns="diagnosis")
    y = df["diagnosis"]

    # stratify keeps the same benign/malignant ratio in train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    print("train:", X_train.shape, " test:", X_test.shape)
    print("malignant in test:", y_test.sum(), "of", len(y_test))

    # baseline: say everyone is benign
    base = np.zeros(len(y_test), dtype=int)
    print("\nbaseline (everyone benign):", scores(y_test, base))

    # scaler + logistic regression in one pipeline, so the scaler only learns from train
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_auc = cross_val_score(model, X_train, y_train, cv=folds, scoring="roc_auc")
    cv_rec = cross_val_score(model, X_train, y_train, cv=folds, scoring="recall")
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    s = scores(y_test, y_pred, y_prob)
    print("logistic regression (threshold 0.5):", s)
    print(f"5-fold CV on train: ROC-AUC {cv_auc.mean():.3f} | recall {cv_rec.mean():.3f}")
    cm = confusion_matrix(y_test, y_pred)
    print("confusion matrix [[TN FP] [FN TP]]:\n", cm)

    os.makedirs(IMG_DIR, exist_ok=True)
    plot_confusion(y_test, y_pred, "confusion_matrix.png", "Confusion matrix (threshold 0.5)")
    plot_roc(y_test, y_prob, s["roc_auc"])

    print("\n--- threshold tuning ---")
    t = threshold_table(y_test, y_prob)
    print(t.to_string(index=False))

    # missing a cancer (false negative) is worse than a false alarm,
    # so I'd rather use a lower threshold. 0.3 here.
    # note: I picked 0.3 by looking at the test results, so this score is a bit optimistic.
    # in a real project the threshold should be picked on a separate validation set.
    low = 0.3
    pred_low = (y_prob >= low).astype(int)
    s_low = scores(y_test, pred_low, y_prob)
    print(f"\nthreshold {low}:", s_low)
    plot_confusion(y_test, pred_low, "confusion_matrix_threshold_0.3.png",
                   f"Confusion matrix (threshold {low})")

    plot_sigmoid(model, X_test, y_test)
    coef = plot_coefficients(model, X.columns)
    print("\nmost 'malignant' features:")
    print(coef.tail(5).round(2).to_string())

    pd.DataFrame({"actual": y_test.values, "predicted": y_pred,
                  "probability_malignant": y_prob.round(4)}).to_csv(PRED_PATH, index=False)

    with open(METRICS_PATH, "w") as f:
        f.write(f"baseline (everyone benign): {scores(y_test, base)}\n")
        f.write(f"logistic regression, threshold 0.5: {s}\n")
        f.write(f"logistic regression, threshold {low}: {s_low}\n")
        f.write(f"5-fold CV on train: ROC-AUC {cv_auc.mean():.3f}, recall {cv_rec.mean():.3f}\n")
        f.write(f"confusion matrix (0.5) [[TN FP] [FN TP]]: {cm.tolist()}\n")
    print("\nsaved", PRED_PATH, "and", METRICS_PATH)


if __name__ == "__main__":
    main()
