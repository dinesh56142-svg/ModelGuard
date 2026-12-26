import os
import pandas as pd
from sklearn.datasets import load_breast_cancer

RAW_DIR = "data/raw"
OUT_PATH = os.path.join(RAW_DIR, "breast_cancer_raw.csv")


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    data = load_breast_cancer(as_frame=True)
    df = data.frame.copy()
    df.to_csv(OUT_PATH, index=False)

    print(f"Dataset shape: {df.shape}")
    print(f"Missing values: {int(df.isna().sum().sum())}")
    print(f"Duplicate rows: {int(df.duplicated().sum())}")
    print("\nClass distribution:")
    counts = df["target"].value_counts().sort_index()
    total = len(df)
    print(f"  0 (malignant): {counts[0]} ({counts[0]/total*100:.1f}%)")
    print(f"  1 (benign): {counts[1]} ({counts[1]/total*100:.1f}%)")
    print(f"\nSaved raw dataset to: {OUT_PATH}")


if __name__ == "__main__":
    main()
