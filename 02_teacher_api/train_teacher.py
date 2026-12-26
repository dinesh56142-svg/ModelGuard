import os
import json
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score

os.makedirs("02_teacher_api/artifacts", exist_ok=True)
os.makedirs("results", exist_ok=True)

def evaluate(model, X_test, y_test):
    preds = model.predict(X_test)
    return {
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "macro_f1": round(float(f1_score(y_test, preds, average="macro")), 4),
    }

def main():
    train_df = pd.read_csv("data/teacher_train.csv")
    eval_df = pd.read_csv("data/fidelity_eval.csv")

    X_train, y_train = train_df["text"], train_df["label"]
    X_eval, y_eval = eval_df["text"], eval_df["label"]

    # 1. Baseline Teacher: TF-IDF + Multinomial Naive Bayes
    baseline_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1, 2), stop_words="english")),
        ("clf", MultinomialNB(alpha=0.5))
    ])
    baseline_pipe.fit(X_train, y_train)
    baseline_metrics = evaluate(baseline_pipe, X_eval, y_eval)
    joblib.dump(baseline_pipe, "02_teacher_api/artifacts/baseline_teacher.joblib")

    # 2. Primary Teacher: TF-IDF + Logistic Regression
    primary_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=15000, ngram_range=(1, 2), stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, random_state=42))
    ])
    primary_pipe.fit(X_train, y_train)
    primary_metrics = evaluate(primary_pipe, X_eval, y_eval)
    joblib.dump(primary_pipe, "02_teacher_api/artifacts/primary_teacher.joblib")

    results = {
        "baseline_teacher_nb": baseline_metrics,
        "primary_teacher_logreg": primary_metrics,
        "eval_samples": len(eval_df)
    }
    with open("results/teacher_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print("Teacher training complete:")
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()