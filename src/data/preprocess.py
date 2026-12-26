import os
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_PATH = "data/raw/breast_cancer_raw.csv"
OUT_DIR = "data/processed"
RANDOM_STATE = 42


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(RAW_PATH)

    # First split: 50% Teacher Training, 50% Temp (Query Pool + Held-Out Test)
    teacher_train, temp_df = train_test_split(
        df,
        test_size=0.50,
        stratify=df["target"],
        random_state=RANDOM_STATE,
    )

    # Second split: divide the remaining 50% equally into 25% Query Pool & 25% Held-Out Test
    query_pool, held_out_test = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["target"],
        random_state=RANDOM_STATE,
    )

    teacher_train.to_csv(f"{OUT_DIR}/teacher_train.csv", index=False)
    query_pool.to_csv(f"{OUT_DIR}/query_pool.csv", index=False)
    held_out_test.to_csv(f"{OUT_DIR}/held_out_test.csv", index=False)

    print("Stratified 50 / 25 / 25 split complete (random_state=42):")
    for name, part in [
        ("teacher_train.csv", teacher_train),
        ("query_pool.csv", query_pool),
        ("held_out_test.csv", held_out_test),
    ]:
        counts = part["target"].value_counts().sort_index().to_dict()
        print(f"  {name:20s}: {len(part):3d} rows | class counts (0=malignant, 1=benign): {counts}")

    # Verify zero overlap
    assert len(set(teacher_train.index) & set(query_pool.index)) == 0
    assert len(set(teacher_train.index) & set(held_out_test.index)) == 0
    assert len(set(query_pool.index) & set(held_out_test.index)) == 0
    print("\nLeakage check passed: 0 overlapping rows across all 3 partitions.")


if __name__ == "__main__":
    main()
