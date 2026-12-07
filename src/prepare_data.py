# prepare_data.py
# loads the breast cancer data, checks it, encodes the target
# and saves data/breast_cancer_clean.csv
#
# run from the project folder:  python src/prepare_data.py

import os
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE, "data", "breast_cancer.csv")
CLEAN_PATH = os.path.join(BASE, "data", "breast_cancer_clean.csv")


def load_raw():
    return pd.read_csv(RAW_PATH)


def check_data(df):
    print("shape:", df.shape)
    print("missing values:", df.isnull().sum().sum())
    print("duplicate rows:", df.duplicated().sum())
    print("duplicate ids:", df["id"].duplicated().sum())
    print("\ndiagnosis counts:")
    counts = df["diagnosis"].value_counts()
    print(counts)
    print((counts / len(df) * 100).round(1).astype(str) + "%")


def prepare(df):
    df = df.copy()
    # malignant = 1 (cancer), benign = 0
    df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})
    # id is just a number for each patient, it doesn't help the model
    df = df.drop(columns="id")
    return df


def main():
    df = load_raw()
    check_data(df)
    df = prepare(df)
    df.to_csv(CLEAN_PATH, index=False)
    print("\nsaved", CLEAN_PATH, df.shape)
    print("features:", df.shape[1] - 1)


if __name__ == "__main__":
    main()
