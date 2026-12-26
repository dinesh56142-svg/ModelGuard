import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation.metrics import compute_classification_metrics, compute_fidelity


def train_and_evaluate_student(
    X_stolen,
    y_stolen,
    teacher_model,
    X_test,
    y_test,
    random_state: int = 42,
    min_samples_per_class: int = 1,
) -> dict:
    """
    Train a Student model strictly on API-permitted pseudo-labels (y_stolen)
    using its own StandardScaler + LogisticRegression pipeline.

    Why min_samples_per_class=1 (minimum 2 total samples, 1 per class):
    LogisticRegression requires at least two distinct classes to fit a binary
    decision boundary. Rather than imposing an arbitrary threshold like 4,
    this function checks the actual mathematical requirement of the estimator:
    at least 1 sample from class 0 and 1 sample from class 1.
    """
    X_arr = np.asarray(X_stolen, dtype=np.float64)
    y_arr = np.asarray(y_stolen, dtype=int)

    if len(y_arr) == 0:
        return {
            "status": "insufficient_data",
            "reason": "no_permitted_samples",
            "n_samples": 0,
            "n_classes": 0,
            "student_accuracy": None,
            "teacher_student_fidelity": None,
            "metrics": None,
        }

    unique_classes, counts = np.unique(y_arr, return_counts=True)
    if len(unique_classes) < 2:
        return {
            "status": "single_class",
            "reason": f"only_class_{int(unique_classes[0])}_present",
            "n_samples": int(len(y_arr)),
            "n_classes": 1,
            "student_accuracy": None,
            "teacher_student_fidelity": None,
            "metrics": None,
        }

    if int(counts.min()) < min_samples_per_class:
        return {
            "status": "insufficient_data",
            "reason": f"fewer_than_{min_samples_per_class}_samples_in_a_class",
            "n_samples": int(len(y_arr)),
            "n_classes": int(len(unique_classes)),
            "student_accuracy": None,
            "teacher_student_fidelity": None,
            "metrics": None,
        }

    # Student fits its own scaler strictly on its permitted query records
    student = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]
    )
    student.fit(X_arr, y_arr)

    X_test_arr = np.asarray(X_test, dtype=np.float64)
    student_preds = student.predict(X_test_arr)
    teacher_preds = teacher_model.predict(X_test)

    metrics = compute_classification_metrics(y_test, student_preds, model_name="Student_LogisticRegression")
    fidelity = compute_fidelity(teacher_preds, student_preds)

    return {
        "status": "trained",
        "reason": "ok",
        "n_samples": int(len(y_arr)),
        "n_classes": int(len(unique_classes)),
        "student_accuracy": metrics["accuracy"],
        "teacher_student_fidelity": fidelity,
        "metrics": metrics,
    }
