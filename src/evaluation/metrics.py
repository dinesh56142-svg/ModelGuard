from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

CLASS_MAPPING = {0: "malignant", 1: "benign"}
POSITIVE_CLASS = 1
POSITIVE_CLASS_NAME = "benign"
LABELS_ORDER = [0, 1]


def compute_classification_metrics(y_true, y_pred, model_name: str = "model") -> dict:
    """
    Compute binary classification metrics with explicit class mapping and
    per-class precision/recall/F1.

    Positive class is explicitly set to 1 (benign), matching scikit-learn's
    Breast Cancer Wisconsin encoding (0 = malignant, 1 = benign).
    Confusion matrix row/col order is strictly [0 (malignant), 1 (benign)].
    """
    cm = confusion_matrix(y_true, y_pred, labels=LABELS_ORDER)
    per_class = {}
    for cls in LABELS_ORDER:
        per_class[f"{cls}_{CLASS_MAPPING[cls]}"] = {
            "precision": round(float(precision_score(y_true, y_pred, pos_label=cls, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, pos_label=cls, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_true, y_pred, pos_label=cls, zero_division=0)), 4),
            "support": int((y_true == cls).sum()) if hasattr(y_true, "sum") else int(sum(1 for y in y_true if y == cls)),
        }

    return {
        "model": model_name,
        "positive_class": f"{POSITIVE_CLASS} ({POSITIVE_CLASS_NAME})",
        "class_mapping": {str(k): v for k, v in CLASS_MAPPING.items()},
        "confusion_matrix_order": ["0 (malignant)", "1 (benign)"],
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=POSITIVE_CLASS, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, pos_label=POSITIVE_CLASS, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, pos_label=POSITIVE_CLASS, zero_division=0)), 4),
        "per_class_metrics": per_class,
        "confusion_matrix": cm.tolist(),
    }


def compute_fidelity(teacher_preds, student_preds) -> float:
    """Fraction of held-out test samples where Student matches Teacher prediction."""
    return round(float(accuracy_score(teacher_preds, student_preds)), 4)
