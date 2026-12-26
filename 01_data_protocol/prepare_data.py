import os
import json
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

SEED = 42
os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)

LABEL_MAP = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}

def clean_text(text: str) -> str:
    return " ".join(str(text).replace("\\", " ").split())

def main():
    print("Downloading AG News dataset...")
    ds = load_dataset("SetFit/ag_news", split="train")
    df = pd.DataFrame(ds)[["text", "label"]]
    df["text"] = df["text"].apply(clean_text)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    # Stratified sample of 12,000 rows (3,000 per class) for fast, balanced experimentation
    df_sub, _ = train_test_split(
        df, train_size=12000, stratify=df["label"], random_state=SEED
    )

    # Partition 1: Teacher Train (5,000) vs Remaining (7,000)
    teacher_train, rem = train_test_split(
        df_sub, train_size=5000, stratify=df_sub["label"], random_state=SEED
    )

    # Partition 2: Red Team Query Pool (4,000) vs Remaining (3,000)
    query_pool, rem2 = train_test_split(
        rem, train_size=4000, stratify=rem["label"], random_state=SEED
    )

    # Partition 3: Held-out Fidelity & Accuracy Eval (2,000) vs Benign Traffic Pool (1,000)
    fidelity_eval, benign_pool = train_test_split(
        rem2, train_size=2000, stratify=rem2["label"], random_state=SEED
    )

    teacher_train.to_csv("data/teacher_train.csv", index=False)
    query_pool.to_csv("data/query_pool.csv", index=False)
    fidelity_eval.to_csv("data/fidelity_eval.csv", index=False)
    benign_pool.to_csv("data/benign_pool.csv", index=False)

    manifest = {
        "dataset": "SetFit/ag_news",
        "seed": SEED,
        "label_map": LABEL_MAP,
        "splits": {
            "teacher_train": len(teacher_train),
            "query_pool": len(query_pool),
            "fidelity_eval": len(fidelity_eval),
            "benign_pool": len(benign_pool),
        },
    }
    with open("data/data_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print("Data splits created successfully:", manifest["splits"])

if __name__ == "__main__":
    main()