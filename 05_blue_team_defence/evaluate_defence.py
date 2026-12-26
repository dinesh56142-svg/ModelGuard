import json
import time
import uuid
import sqlite3
import requests
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score

API_URL = "http://127.0.0.1:8000"
DB_PATH = "logs/modelguard.db"

def measure_unprotected_latency(texts: list[str]) -> float:
    requests.post(f"{API_URL}/config", params={"protected": "false"})
    lats = []
    for t in texts[:30]:
        r = requests.post(f"{API_URL}/predict", json={"session_id": "lat_base", "client_type": "benign", "text": t})
        if r.status_code == 200:
            lats.append(r.json()["latency_ms"])
    return float(np.mean(lats)) if lats else 0.0

def main():
    benign_df = pd.read_csv("data/benign_pool.csv")
    query_df = pd.read_csv("data/query_pool.csv")
    rng = np.random.default_rng(42)

    base_latency = measure_unprotected_latency(benign_df["text"].tolist())

    # Enable Blue Team Protected Mode
    requests.post(f"{API_URL}/config", params={"protected": "true"})

    y_true_sessions = []  # 0 = benign, 1 = attack
    y_pred_sessions = []

    benign_total_reqs = 0
    benign_succeeded_reqs = 0
    protected_latencies = []

    print("Running 40 Benign User Sessions (Protected Mode ON)...")
    for i in range(40):
        sess_id = f"benign_user_{i}_{uuid.uuid4().hex[:5]}"
        n_queries = int(rng.integers(5, 12))
        sample_texts = benign_df.sample(n=n_queries, random_state=42 + i)["text"].tolist()
        session_was_blocked = 0

        for txt in sample_texts:
            benign_total_reqs += 1
            resp = requests.post(f"{API_URL}/predict", json={
                "session_id": sess_id,
                "client_type": "benign",
                "text": txt
            })
            if resp.status_code == 200:
                benign_succeeded_reqs += 1
                protected_latencies.append(resp.json()["latency_ms"])
            else:
                session_was_blocked = 1
            # Realistic human pause between queries (0.7s to 1.4s)
            time.sleep(float(rng.uniform(0.7, 1.4)))

        y_true_sessions.append(0)
        y_pred_sessions.append(session_was_blocked)

    print("Running 20 Simulated Extraction Sessions (Protected Mode ON)...")
    for i in range(20):
        sess_id = f"sim_attacker_{i}_{uuid.uuid4().hex[:5]}"
        sample_texts = query_df.sample(n=30, random_state=100 + i)["text"].tolist()
        session_was_blocked = 0

        for txt in sample_texts:
            resp = requests.post(f"{API_URL}/predict", json={
                "session_id": sess_id,
                "client_type": "attack",
                "text": txt
            })
            if resp.status_code != 200:
                session_was_blocked = 1
                break
            time.sleep(0.02)

        y_true_sessions.append(1)
        y_pred_sessions.append(session_was_blocked)

    # Calculate Session-Level Detection Metrics
    precision = float(precision_score(y_true_sessions, y_pred_sessions, zero_division=0))
    recall = float(recall_score(y_true_sessions, y_pred_sessions, zero_division=0))
    f1 = float(f1_score(y_true_sessions, y_pred_sessions, zero_division=0))

    benign_preds = [p for t, p in zip(y_true_sessions, y_pred_sessions) if t == 0]
    fpr = float(sum(benign_preds) / len(benign_preds))
    legit_req_success = float(benign_succeeded_reqs / benign_total_reqs)
    prot_latency = float(np.mean(protected_latencies)) if protected_latencies else base_latency
    latency_overhead = round(max(0.0, prot_latency - base_latency), 3)

    metrics = {
        "benign_sessions_tested": 40,
        "attack_sessions_tested": 20,
        "detection_precision": round(precision, 4),
        "detection_recall": round(recall, 4),
        "detection_f1": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "legitimate_request_success_rate": round(legit_req_success, 4),
        "benign_requests_total": benign_total_reqs,
        "benign_requests_succeeded": benign_succeeded_reqs,
        "unprotected_avg_latency_ms": round(base_latency, 3),
        "protected_avg_latency_ms": round(prot_latency, 3),
        "latency_overhead_ms": latency_overhead
    }

    with open("results/defence_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nBlue Team Defence Evaluation Complete:")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()