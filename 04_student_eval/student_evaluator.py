import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score

class StudentEvaluator:
    def __init__(self, eval_csv_path: str = "data/fidelity_eval.csv", teacher_model_path: str = "02_teacher_api/artifacts/primary_teacher.joblib"):
        self.eval_df = pd.read_csv(eval_csv_path)
        self.X_eval = self.eval_df["text"].tolist()
        self.y_true = self.eval_df["label"].values
        self.teacher = joblib.load(teacher_model_path)
        self.y_teacher = self.teacher.predict(self.X_eval)

    def build_student(self, model_type: str = "logreg") -> Pipeline:
        if model_type == "nb":
            clf = MultinomialNB(alpha=0.5)
        else:
            clf = LogisticRegression(max_iter=1000, random_state=42)
        return Pipeline([
            ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1, 2), stop_words="english")),
            ("clf", clf)
        ])

    def train_and_evaluate(self, texts: list[str], teacher_labels: list[int], model_type: str = "logreg") -> dict:
        # Handle edge case if a small query budget misses one of the 4 classes
        unique_classes = set(teacher_labels)
        if len(unique_classes) < 2:
            return {
                "student_accuracy": 0.0,
                "student_macro_f1": 0.0,
                "fidelity": 0.0,
                "model": None
            }

        student = self.build_student(model_type=model_type)
        student.fit(texts, teacher_labels)

        student_preds = student.predict(self.X_eval)
        acc = float(accuracy_score(self.y_true, student_preds))
        macro_f1 = float(f1_score(self.y_true, student_preds, average="macro", zero_division=0))
        fidelity = float(accuracy_score(self.y_teacher, student_preds))

        return {
            "student_accuracy": round(acc, 4),
            "student_macro_f1": round(macro_f1, 4),
            "fidelity": round(fidelity, 4),
            "model": student
        }