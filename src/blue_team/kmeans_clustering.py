import os
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

LOG_PATH = "data/experiment_logs/api_requests.csv"
OUT_PATH = "experiments/results/session_clusters.csv"
MODEL_DIR = "models/blue_team"


def main():
    """
    Offline, post-hoc secondary behavioural clustering using K-Means (k=3).
    Note: K-Means is NOT integrated into the live FastAPI /predict endpoint.
    Because it clusters and inspects the same session log dataset, results
    should be interpreted as exploratory behavioural grouping rather than an
    independent proof of malicious intent.
    """
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs("experiments/results", exist_ok=True)

    df = pd.read_csv(LOG_PATH)
    session_df = (
        df.groupby(["session_id", "source_type", "defence_enabled"])
        .agg(
            request_count=("request_count", "max"),
            max_rate=("request_rate_per_sec", "max"),
            max_repetition=("repeated_query_ratio", "max"),
            min_diversity=("query_diversity", "min"),
            max_risk_score=("risk_score", "max"),
            blocked_count=("allowed", lambda s: int((~s.astype(bool)).sum())),
        )
        .reset_index()
    )

    feature_cols = ["request_count", "max_rate", "max_repetition", "min_diversity"]
    X = session_df[feature_cols].astype(float)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    session_df["cluster"] = kmeans.fit_predict(X_scaled)

    cluster_stats = (
        session_df.groupby("cluster")[["max_rate", "max_repetition", "request_count"]]
        .mean()
        .assign(severity=lambda d: d["max_rate"] + d["max_repetition"] * 5 + d["request_count"] * 0.05)
        .sort_values("severity")
    )
    risk_names = ["low_risk", "medium_risk", "high_risk"]
    cluster_map = {cid: risk_names[i] for i, cid in enumerate(cluster_stats.index)}
    session_df["cluster_risk_label"] = session_df["cluster"].map(cluster_map)

    joblib.dump({"scaler": scaler, "kmeans": kmeans, "cluster_map": cluster_map}, f"{MODEL_DIR}/kmeans_defence.joblib")
    session_df.to_csv(OUT_PATH, index=False)

    print("=== K-Means Offline Secondary Behavioural Clustering Summary ===")
    print(cluster_stats[["request_count", "max_rate", "max_repetition"]].round(3))
    print("\nCluster -> Risk Mapping:", cluster_map)
    print(f"Saved session clusters to: {OUT_PATH}")


if __name__ == "__main__":
    main()
