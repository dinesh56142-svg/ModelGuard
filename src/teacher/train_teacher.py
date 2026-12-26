import json
import os
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.evaluation.metrics import compute_classification_metrics

TRAIN_PATH = "data/processed/teacher_train.csv"
TEST_PATH = "data/processed/held_out_test.csv"
MODEL_DIR = "models/teacher"
RESULTS_DIR = "experiments/results"
RANDOM_STATE = 42


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    feature_cols = [c for c in train_df.columns if c != "target"]
    X_train, y_train = train_df[feature_cols], train_df["target"]
    X_test, y_test = test_df[feature_cols], test_df["target"]

    # Primary Teacher: StandardScaler + Logistic Regression (fit only on teacher_train)
    teacher_lr = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    teacher_lr.fit(X_train, y_train)
    lr_metrics = compute_classification_metrics(y_test, teacher_lr.predict(X_test), "LogisticRegression")

    # Syllabus comparison: Constrained Decision Tree
    teacher_dt = DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE)
    teacher_dt.fit(X_train, y_train)
    dt_metrics = compute_classification_metrics(y_test, teacher_dt.predict(X_test), "DecisionTree(max_depth=4)")

    joblib.dump(teacher_lr, f"{MODEL_DIR}/teacher_model.joblib")
    joblib.dump(feature_cols, f"{MODEL_DIR}/feature_names.joblib")

    report = {
        "random_state": RANDOM_STATE,
        "positive_class": "1 (benign)",
        "class_mapping": {"0": "malignant", "1": "benign"},
        "confusion_matrix_order": ["0 (malignant)", "1 (benign)"],
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "primary_teacher": lr_metrics,
        "comparison_tree": dt_metrics,
    }
    with open(f"{RESULTS_DIR}/teacher_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=== E1: Teacher Model Baseline (Held-Out Test Set) ===")
    print("Positive class: 1 (benign) | Confusion matrix order: [0 (malignant), 1 (benign)]")
    for m in [lr_metrics, dt_metrics]:
        print(f"\nModel: {m['model']}")
        print(f"  Accuracy : {m['accuracy']:.4f}")
        print(f"  Precision (pos=1 benign): {m['precision']:.4f}")
        print(f"  Recall    (pos=1 benign): {m['recall']:.4f}")
        print(f"  F1-Score  (pos=1 benign): {m['f1_score']:.4f}")
        print(f"  Malignant (0) Recall    : {m['per_class_metrics']['0_malignant']['recall']:.4f}")
        print(f"  Confusion Matrix: {m['confusion_matrix']}")


if __name__ == "__main__":
    main()
