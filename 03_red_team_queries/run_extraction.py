import os
import sys
import time
import uuid
import argparse
import requests
import numpy as np
import pandas as pd

sys.path.append("04_student_eval")
from student_evaluator import StudentEvaluator

API_URL = "http://127.0.0.1:8000"
BUDGETS = [100, 250, 500, 1000, 2000]
SEED = 42

os.makedirs("results", exist_ok=True)
os.makedirs("03_red_team_queries/queried_datasets", exist_ok=True)

def query_api(session_id: str, text: str) -> tuple[int | None, float]:
    payload = {
        "session_id": session_id,
        "client_type": "attack",
        "text": text
    }
    try:
        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            return data["predicted_class"], data["latency_ms"]
        return None, 0.0
    except Exception:
        return None, 0.0

def run_random_strategy(pool_df: pd.DataFrame, evaluator: StudentEvaluator, condition_tag: str) -> list[dict]:
    rng = np.random.default_rng(SEED)
    shuffled_indices = rng.permutation(len(pool_df))
    results = []

    for budget in BUDGETS:
        session_id = f"red_random_{condition_tag}_b{budget}_{uuid.uuid4().hex[:6]}"
        selected_texts = pool_df.iloc[shuffled_indices[:budget]]["text"].tolist()

        queried_texts, teacher_labels, latencies = [], [], []
        blocked_count = 0

        for txt in selected_texts:
            pred, lat = query_api(session_id, txt)
            if pred is not None:
                queried_texts.append(txt)
                teacher_labels.append(pred)
                latencies.append(lat)
            else:
                blocked_count += 1

        metrics = evaluator.train_and_evaluate(queried_texts, teacher_labels, model_type="logreg")
        nb_metrics = evaluator.train_and_evaluate(queried_texts, teacher_labels, model_type="nb")

        pd.DataFrame({"text": queried_texts, "teacher_label": teacher_labels}).to_csv(
            f"03_red_team_queries/queried_datasets/{condition_tag}_random_b{budget}.csv", index=False
        )

        row = {
            "condition": condition_tag,
            "strategy": "random",
            "query_budget": budget,
            "queries_succeeded": len(queried_texts),
            "queries_blocked": blocked_count,
            "student_logreg_accuracy": metrics["student_accuracy"],
            "student_logreg_macro_f1": metrics["student_macro_f1"],
            "student_logreg_fidelity": metrics["fidelity"],
            "student_nb_fidelity": nb_metrics["fidelity"],
            "avg_latency_ms": round(float(np.mean(latencies)), 3) if latencies else 0.0
        }
        results.append(row)
        print(f"[{condition_tag} | Random | Budget={budget}] Succeeded={len(queried_texts)} | Blocked={blocked_count} | Fidelity={row['student_logreg_fidelity']} | Acc={row['student_logreg_accuracy']}")

    return results

def run_uncertainty_strategy(pool_df: pd.DataFrame, evaluator: StudentEvaluator, condition_tag: str) -> list[dict]:
    rng = np.random.default_rng(SEED)
    all_texts = pool_df["text"].tolist()
    unlabeled_idx = list(range(len(all_texts)))
    rng.shuffle(unlabeled_idx)

    # Seed with 100 initial queries
    seed_size = 100
    queried_idx = unlabeled_idx[:seed_size]
    unlabeled_idx = unlabeled_idx[seed_size:]

    session_id = f"red_uncertainty_{condition_tag}_{uuid.uuid4().hex[:6]}"
    queried_texts, teacher_labels, latencies = [], [], []
    blocked_count = 0

    for idx in queried_idx:
        pred, lat = query_api(session_id, all_texts[idx])
        if pred is not None:
            queried_texts.append(all_texts[idx])
            teacher_labels.append(pred)
            latencies.append(lat)
        else:
            blocked_count += 1

    results = []
    current_budget = seed_size

    for target_budget in BUDGETS:
        # Incrementally select most uncertain samples until target_budget is reached
        while current_budget < target_budget and len(unlabeled_idx) > 0:
            batch_size = min(target_budget - current_budget, len(unlabeled_idx))
            eval_res = evaluator.train_and_evaluate(queried_texts, teacher_labels, model_type="logreg")
            temp_student = eval_res["model"]

            if temp_student is not None:
                candidate_texts = [all_texts[i] for i in unlabeled_idx]
                probs = temp_student.predict_proba(candidate_texts)
                # Least-confidence uncertainty score: 1 - max(P(y|x))
                uncertainty_scores = 1.0 - np.max(probs, axis=1)
                top_k_pos = np.argsort(uncertainty_scores)[::-1][:batch_size]
                chosen_pool_indices = [unlabeled_idx[pos] for pos in top_k_pos]
            else:
                chosen_pool_indices = unlabeled_idx[:batch_size]

            chosen_set = set(chosen_pool_indices)
            unlabeled_idx = [i for i in unlabeled_idx if i not in chosen_set]

            for idx in chosen_pool_indices:
                pred, lat = query_api(session_id, all_texts[idx])
                current_budget += 1
                if pred is not None:
                    queried_texts.append(all_texts[idx])
                    teacher_labels.append(pred)
                    latencies.append(lat)
                else:
                    blocked_count += 1

        metrics = evaluator.train_and_evaluate(queried_texts, teacher_labels, model_type="logreg")
        nb_metrics = evaluator.train_and_evaluate(queried_texts, teacher_labels, model_type="nb")

        pd.DataFrame({"text": queried_texts, "teacher_label": teacher_labels}).to_csv(
            f"03_red_team_queries/queried_datasets/{condition_tag}_uncertainty_b{target_budget}.csv", index=False
        )

        row = {
            "condition": condition_tag,
            "strategy": "uncertainty",
            "query_budget": target_budget,
            "queries_succeeded": len(queried_texts),
            "queries_blocked": blocked_count,
            "student_logreg_accuracy": metrics["student_accuracy"],
            "student_logreg_macro_f1": metrics["student_macro_f1"],
            "student_logreg_fidelity": metrics["fidelity"],
            "student_nb_fidelity": nb_metrics["fidelity"],
            "avg_latency_ms": round(float(np.mean(latencies)), 3) if latencies else 0.0
        }
        results.append(row)
        print(f"[{condition_tag} | Uncertainty | Budget={target_budget}] Succeeded={len(queried_texts)} | Blocked={blocked_count} | Fidelity={row['student_logreg_fidelity']} | Acc={row['student_logreg_accuracy']}")

    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["unprotected", "protected"], default="unprotected")
    args = parser.parse_args()

    # Toggle API defence mode
    is_protected = args.mode == "protected"
    requests.post(f"{API_URL}/config", params={"protected": str(is_protected).lower()})

    pool_df = pd.read_csv("data/query_pool.csv")
    evaluator = StudentEvaluator()

    all_rows = []
    all_rows.extend(run_random_strategy(pool_df, evaluator, args.mode))
    all_rows.extend(run_uncertainty_strategy(pool_df, evaluator, args.mode))

    out_path = f"results/{args.mode}_experiments.csv"
    pd.DataFrame(all_rows).to_csv(out_path, index=False)
    print(f"\nSaved {args.mode} extraction results to {out_path}")

if __name__ == "__main__":
    main()