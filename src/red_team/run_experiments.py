import os
import joblib
import numpy as np
import pandas as pd
import requests

from src.student.train_student import train_and_evaluate_student

API_URL = os.getenv("MODELGUARD_API_URL", "http://127.0.0.1:8000")
QUERY_POOL_PATH = "data/processed/query_pool.csv"
HELD_OUT_PATH = "data/processed/held_out_test.csv"
TEACHER_PATH = "models/teacher/teacher_model.joblib"
RESULTS_DIR = "experiments/results"
BUDGETS = [20, 50, 100, 140]
SEEDS = [42, 43, 44]


def build_query_indices(pool_len: int, budget: int, seed: int) -> np.ndarray:
    """
    Generate a deterministic query sequence for a given (budget, seed).
    For budgets >= 50, 25% of queries are intentionally overwritten as repeats
    to simulate probing behaviour. Both total_attempts and unique_queries_sent
    are logged explicitly in results.
    """
    rng = np.random.default_rng(seed)
    indices = rng.choice(pool_len, size=budget, replace=(budget > pool_len))
    if budget >= 50:
        repeat_count = max(1, int(budget * 0.25))
        indices[:repeat_count] = indices[repeat_count : 2 * repeat_count]
    return indices


def run_benign_traffic(num_requests: int = 30, start_ts: float = 1000.0, seed: int = 101):
    """Simulate realistic benign users (slow rate, unique queries)."""
    df = pd.read_csv(QUERY_POOL_PATH)
    feature_cols = [c for c in df.columns if c != "target"]
    sample = df.sample(n=num_requests, random_state=seed).reset_index(drop=True)

    allowed_count = 0
    for i, row in sample.iterrows():
        payload = {
            "features": row[feature_cols].astype(float).tolist(),
            "session_id": f"benign_s{seed}_u{i // 10}",
            "source_type": "benign",
            "sim_timestamp": start_ts + i * 2.5,
        }
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        data = r.json()
        if data.get("allowed"):
            allowed_count += 1
    return {
        "total": num_requests,
        "allowed": allowed_count,
        "blocked": num_requests - allowed_count,
    }


def run_extraction_attack(budget: int, indices: np.ndarray, session_id: str, seed: int, start_ts: float):
    """Send a pre-generated query sequence to the Teacher API and train the Student on allowed responses."""
    pool_df = pd.read_csv(QUERY_POOL_PATH)
    test_df = pd.read_csv(HELD_OUT_PATH)
    feature_cols = [c for c in pool_df.columns if c != "target"]

    unique_sent = int(len(set(indices.tolist())))
    X_stolen, y_stolen = [], []
    blocked = 0

    for i, idx in enumerate(indices):
        feats = pool_df.iloc[int(idx)][feature_cols].astype(float).tolist()
        payload = {
            "features": feats,
            "session_id": session_id,
            "source_type": "attack",
            "sim_timestamp": start_ts + i * 0.15,
        }
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        data = r.json()
        if data.get("allowed"):
            X_stolen.append(feats)
            y_stolen.append(int(data["prediction"]))
        else:
            blocked += 1

    teacher = joblib.load(TEACHER_PATH)
    student_res = train_and_evaluate_student(
        X_stolen=X_stolen,
        y_stolen=y_stolen,
        teacher_model=teacher,
        X_test=test_df[feature_cols],
        y_test=test_df["target"],
        random_state=seed,
    )

    return {
        "seed": seed,
        "budget": budget,
        "total_attempts": int(len(indices)),
        "unique_queries_sent": unique_sent,
        "allowed": int(len(X_stolen)),
        "blocked": int(blocked),
        "student_status": student_res["status"],
        "student_accuracy": student_res["student_accuracy"],
        "teacher_student_fidelity": student_res["teacher_student_fidelity"],
    }


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    pool_len = len(pd.read_csv(QUERY_POOL_PATH))
    results = []

    # Pre-generate identical query sequences per (seed, budget) for paired OFF vs ON comparison
    paired_sequences = {
        (seed, b): build_query_indices(pool_len, b, seed)
        for seed in SEEDS
        for b in BUDGETS
    }

    for mode, enabled in [("defence_off", False), ("defence_on", True)]:
        for seed in SEEDS:
            requests.post(f"{API_URL}/defence/reset", timeout=5)
            requests.post(f"{API_URL}/defence/toggle", json={"enabled": enabled}, timeout=5)

            base_ts = 1000.0 if not enabled else 10000.0
            benign_ts = base_ts + seed * 100.0
            benign = run_benign_traffic(num_requests=30, start_ts=benign_ts, seed=seed)

            for b in BUDGETS:
                res = run_extraction_attack(
                    budget=b,
                    indices=paired_sequences[(seed, b)],
                    session_id=f"attacker_{mode}_s{seed}_b{b}",
                    seed=seed,
                    start_ts=benign_ts + 500.0 + b * 10.0,
                )
                res["mode"] = mode
                res["benign_total"] = benign["total"]
                res["benign_blocked"] = benign["blocked"]
                results.append(res)
                print(
                    f"[{mode:11s} | seed={seed} | B={b:3d}] "
                    f"unique={res['unique_queries_sent']:3d} allowed={res['allowed']:3d} blocked={res['blocked']:3d} "
                    f"status={res['student_status']} acc={res['student_accuracy']} fid={res['teacher_student_fidelity']}"
                )

    raw_df = pd.DataFrame(results)
    raw_path = os.path.join(RESULTS_DIR, "extraction_comparison.csv")
    raw_df.to_csv(raw_path, index=False)

    summary_df = (
        raw_df.groupby(["mode", "budget"], as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            unique_queries_mean=("unique_queries_sent", "mean"),
            allowed_mean=("allowed", "mean"),
            blocked_mean=("blocked", "mean"),
            blocked_std=("blocked", "std"),
            benign_blocked_mean=("benign_blocked", "mean"),
            student_acc_mean=("student_accuracy", "mean"),
            student_acc_std=("student_accuracy", "std"),
            fidelity_mean=("teacher_student_fidelity", "mean"),
            fidelity_std=("teacher_student_fidelity", "std"),
        )
        .round(4)
    )
    summary_path = os.path.join(RESULTS_DIR, "extraction_summary.csv")
    summary_df.to_csv(summary_path, index=False)

    print(f"\nSaved raw per-seed results to : {raw_path}")
    print(f"Saved aggregated summary to   : {summary_path}")

    requests.post(f"{API_URL}/defence/toggle", json={"enabled": True}, timeout=5)


if __name__ == "__main__":
    main()
