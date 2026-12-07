# eda.py
# charts comparing malignant and benign tumours, saved in images/
#
# run after prepare_data.py:  python src/eda.py

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_PATH = os.path.join(BASE, "data", "breast_cancer_clean.csv")
IMG_DIR = os.path.join(BASE, "images")

sns.set_theme(style="whitegrid")


def save(name):
    os.makedirs(IMG_DIR, exist_ok=True)
    plt.savefig(os.path.join(IMG_DIR, name), bbox_inches="tight")
    plt.close()


def class_balance(df):
    ax = sns.countplot(data=df, x="label")
    ax.bar_label(ax.containers[0])
    plt.title("Benign vs malignant")
    plt.xlabel("")
    save("class_balance.png")


def feature_boxplots(df, features):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, f in zip(axes.flat, features):
        sns.boxplot(data=df, x="label", y=f, ax=ax)
        ax.set_xlabel("")
        ax.set_title(f)
    plt.suptitle("Some features for benign vs malignant")
    plt.tight_layout()
    save("feature_boxplots.png")
    print(df.groupby("label")[features].median().round(3).T)


def correlation_with_target(df):
    corr = df.drop(columns="label").corr()["diagnosis"].drop("diagnosis").sort_values()
    corr.plot(kind="barh", figsize=(7, 9))
    plt.xlabel("correlation with diagnosis (1 = malignant)")
    plt.title("Which features are linked to malignant tumours")
    save("correlation_with_diagnosis.png")
    print("top 5:")
    print(corr.sort_values(ascending=False).head(5).round(2))
    print("lowest 5:")
    print(corr.head(5).round(2))


def mean_features_heatmap(df):
    cols = [c for c in df.columns if c.endswith("_mean")]
    plt.figure(figsize=(9, 7))
    sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation between the _mean features")
    save("mean_features_heatmap.png")
    # radius, perimeter and area are almost the same thing (all measure size)
    print("radius vs perimeter:", round(df["radius_mean"].corr(df["perimeter_mean"]), 3))
    print("radius vs area:", round(df["radius_mean"].corr(df["area_mean"]), 3))


def main():
    df = pd.read_csv(CLEAN_PATH)
    df["label"] = df["diagnosis"].map({0: "Benign", 1: "Malignant"})

    print("--- class balance ---")
    class_balance(df)
    print(df["label"].value_counts())

    print("\n--- feature medians ---")
    feature_boxplots(df, ["radius_mean", "concave points_worst", "texture_mean", "smoothness_mean"])

    print("\n--- correlation with diagnosis ---")
    correlation_with_target(df)

    print("\n--- size features overlap ---")
    mean_features_heatmap(df)

    print("\ncharts saved in", IMG_DIR)


if __name__ == "__main__":
    main()
