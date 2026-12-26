# ModelGuard — Model Extraction and Adaptive Defence Framework

An end-to-end academic machine learning security project demonstrating **model extraction attacks** against a tabular prediction API and a **rule-based inline adaptive defence**, supported by **offline K-Means behavioural clustering**.

## 1. Architecture & Directory Structure

```text
ModelGuard/
├── dashboard/
│   └── app.py                      # Streamlit SOC dark-mode Command Center dashboard
├── data/
│   ├── raw/                        # breast_cancer_raw.csv (569 rows, 31 cols)
│   ├── processed/                  # teacher_train.csv, query_pool.csv, held_out_test.csv
│   └── experiment_logs/            # api_requests.csv (generated request logs)
├── experiments/
│   └── results/
│       ├── teacher_metrics.json    # Teacher baseline metrics with explicit pos_label & per-class metrics
│       ├── extraction_comparison.csv # Raw per-seed paired results (24 rows: seeds 42, 43, 44)
│       ├── extraction_summary.csv  # Aggregated mean ± std grouped by (mode, budget)
│       └── session_clusters.csv    # Offline K-Means session cluster assignments
├── models/
│   ├── teacher/                    # teacher_model.joblib, feature_names.joblib
│   └── blue_team/                  # kmeans_defence.joblib
├── src/
│   ├── data/
│   │   ├── load_dataset.py         # Downloads & saves Breast Cancer Wisconsin dataset
│   │   └── preprocess.py           # Stratified 50/25/25 split with zero-overlap assertions
│   ├── teacher/
│   │   └── train_teacher.py        # StandardScaler + LogisticRegression & DecisionTree(max_depth=4)
│   ├── student/
│   │   └── train_student.py        # Isolated pseudo-label Student training & edge-case handling
│   ├── evaluation/
│   │   └── metrics.py              # Centralised metrics, explicit pos_label=1 (benign), fidelity
│   ├── blue_team/
│   │   ├── request_features.py     # Feature hashing & rolling-window session stats
│   │   ├── defence_policy.py       # Rule-based inline defence (allow, monitor, block, temporary_block)
│   │   └── kmeans_clustering.py    # Offline post-hoc K-Means (k=3) behavioural clustering
│   ├── red_team/
│   │   └── run_experiments.py      # 3-seed paired extraction experiments & unique query tracking
│   └── api/
│       └── prediction_service.py   # FastAPI service (/health, /predict, /defence/toggle, /defence/reset, /logs)
├── tests/
│   └── test_modelguard.py          # Automated pytest suite
├── .gitignore
├── requirements.txt
└── README.md
```

## 2. Complete Setup & Execution Order

### Prerequisites
- Python 3.10+ (tested on Python 3.12)

### Setup
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### End-to-End Reproduction Steps
Run these commands in order from the `ModelGuard/` root directory:

```powershell
# 1. Load dataset & create stratified 50/25/25 splits
python src/data/load_dataset.py
python src/data/preprocess.py

# 2. Train Teacher model (E1) & save artefacts
python src/teacher/train_teacher.py

# 3. Start Teacher FastAPI service (keep running in Terminal 1)
uvicorn src.api.prediction_service:app --host 127.0.0.1 --port 8000

# 4. Run 3-seed paired Red Team vs. Blue Team experiments (Terminal 2)
python src/red_team/run_experiments.py

# 5. Run offline K-Means behavioural clustering (Terminal 2)
python src/blue_team/kmeans_clustering.py

# 6. Launch Streamlit Dashboard (Terminal 2)
streamlit run dashboard/app.py
```

Open `http://localhost:8501` in your browser.

### Running Automated Tests
```powershell
pytest -v
```

## 3. Experiment Methodology

- **Dataset:** Breast Cancer Wisconsin Diagnostic (`sklearn.datasets.load_breast_cancer`, 569 samples, 30 numerical features, 0 missing values).
- **Stratified Split (`random_state=42`, zero leakage):**
  - Teacher Training: 50% (284 rows)
  - Red Team Query Pool: 25% (142 rows)
  - Held-Out Test / Fidelity Evaluation: 25% (143 rows)
- **Paired Three-Seed Evaluation (`SEEDS = [42, 43, 44]`):**
  - Identical query index sequences are pre-generated per `(seed, budget)` for both `defence_off` and `defence_on` to ensure a strictly paired, fair comparison.
  - Query budgets: `20, 50, 100, 140`.
  - For budgets `>= 50`, 25% of query indices are intentionally overwritten as repeats to simulate probing behaviour. Both `total_attempts` and `unique_queries_sent` are logged explicitly.
- **Student Model (`src/student/train_student.py`):**
  - Trains strictly on API-permitted pseudo-labels using its own `StandardScaler` + `LogisticRegression` pipeline.
  - Never accesses held-out test labels during training.
  - Explicitly handles edge cases (`no_permitted_samples`, `single_class`, or fewer than `min_samples_per_class=1` per class).

## 4. Metrics Definitions

- **Class Mapping:** `0 = malignant`, `1 = benign`.
- **Positive Class:** Explicitly set to **`1 (benign)`** for binary precision, recall, and F1-score, matching scikit-learn's default encoding.
- **Per-Class Metrics:** Reported for both `0_malignant` and `1_benign` in `teacher_metrics.json` so malignant recall (`50 / 53 = 0.9434`) is never obscured by benign recall (`88 / 90 = 0.9778`).
- **Confusion Matrix Order:** Strictly `[0 (malignant), 1 (benign)]`.
- **Fidelity:** Fraction of held-out test samples where the Student model's predicted class matches the Teacher model's predicted class.

## 5. Defence Actions & Honest Terminology

The rule-based inline defence (`AdaptiveDefencePolicy`) evaluates a rolling 60-second window per session using request rate, repeated-query ratio, and request volume:
- `allow` (`risk_score < 0.40`): Request permitted.
- `monitor` (`0.40 <= risk_score < 0.70`): Request permitted and flagged for logging.
- `block` (`risk_score >= 0.70` and `request_count < 45`): Immediate hard rejection (`allowed = False`). No token-bucket throttling or artificial delay is implemented.
- `temporary_block` (`risk_score >= 0.70` and `request_count >= 45`): Hard rejection plus a 30-second temporary session block.

## 6. Key Limitations

- **Simulation-Only Timestamps:** The `/predict` endpoint accepts an optional `sim_timestamp` strictly for deterministic offline experiments. Client-provided timestamps must never be trusted in a production deployment.
- **Offline K-Means Clustering:** `src/blue_team/kmeans_clustering.py` performs post-hoc secondary behavioural clustering on logged sessions. It is **not** integrated inline into the live FastAPI `/predict` endpoint and clusters/evaluates the same session dataset.
- **Remote API Connectivity:** The Streamlit dashboard reads `API_URL` from `MODELGUARD_API_URL` (defaulting to `http://127.0.0.1:8000`). On Streamlit Community Cloud, live sidebar controls require a publicly hosted FastAPI backend.
