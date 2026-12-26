import csv
import os
import time
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.blue_team.defence_policy import AdaptiveDefencePolicy

MODEL_PATH = "models/teacher/teacher_model.joblib"
FEATURES_PATH = "models/teacher/feature_names.joblib"
LOG_DIR = "data/experiment_logs"
LOG_PATH = os.path.join(LOG_DIR, "api_requests.csv")

app = FastAPI(
    title="ModelGuard Teacher API",
    version="1.1.0",
    description=(
        "Academic model extraction target API with rule-based inline defence "
        "(allow / monitor / block / temporary_block). Note: `sim_timestamp` is "
        "accepted strictly for deterministic offline academic simulations and "
        "must not be trusted from clients in a production deployment."
    ),
)

teacher_model = joblib.load(MODEL_PATH)
feature_names = joblib.load(FEATURES_PATH)
defence = AdaptiveDefencePolicy(enabled=True, window_seconds=60.0)

LOG_FIELDS = [
    "timestamp",
    "session_id",
    "source_type",
    "defence_enabled",
    "prediction",
    "confidence",
    "risk_score",
    "risk_category",
    "defence_action",
    "allowed",
    "reason",
    "request_count",
    "request_rate_per_sec",
    "repeated_query_ratio",
    "query_diversity",
]


def ensure_log_file():
    os.makedirs(LOG_DIR, exist_ok=True)
    if not os.path.exists(LOG_PATH):
        with open(LOG_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            writer.writeheader()


def append_log(row: dict):
    ensure_log_file()
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        writer.writerow(row)


class PredictRequest(BaseModel):
    features: list[float] = Field(..., description="30 numerical breast cancer features")
    session_id: str = Field(default="default_session")
    source_type: str = Field(default="unknown", description="benign | attack | demo")
    sim_timestamp: float | None = Field(
        default=None,
        description="SIMULATION ONLY: optional deterministic timestamp for reproducible experiments. Do not trust client timestamps in production.",
    )


class ToggleRequest(BaseModel):
    enabled: bool


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": teacher_model is not None,
        "num_features": len(feature_names),
        "defence_enabled": defence.enabled,
    }


@app.post("/defence/toggle")
def toggle_defence(req: ToggleRequest):
    defence.enabled = req.enabled
    return {"defence_enabled": defence.enabled}


@app.post("/defence/reset")
def reset_defence():
    defence.reset()
    return {"status": "reset", "defence_enabled": defence.enabled}


@app.post("/predict")
def predict(req: PredictRequest):
    if len(req.features) != len(feature_names):
        raise HTTPException(
            status_code=400,
            detail=f"Expected {len(feature_names)} features, got {len(req.features)}.",
        )

    ts = float(req.sim_timestamp) if req.sim_timestamp is not None else time.time()
    decision = defence.evaluate_request(req.session_id, req.features, timestamp=ts)

    pred_label = None
    confidence = None
    if decision["allowed"]:
        X = pd.DataFrame([req.features], columns=feature_names, dtype=np.float64)
        pred_label = int(teacher_model.predict(X)[0])
        proba = teacher_model.predict_proba(X)[0]
        confidence = round(float(np.max(proba)), 4)

    append_log(
        {
            "timestamp": round(ts, 4),
            "session_id": req.session_id,
            "source_type": req.source_type,
            "defence_enabled": defence.enabled,
            "prediction": pred_label if pred_label is not None else -1,
            "confidence": confidence if confidence is not None else -1.0,
            "risk_score": decision["risk_score"],
            "risk_category": decision["risk_category"],
            "defence_action": decision["defence_action"],
            "allowed": decision["allowed"],
            "reason": decision["reason"],
            "request_count": decision["request_count"],
            "request_rate_per_sec": decision["request_rate_per_sec"],
            "repeated_query_ratio": decision["repeated_query_ratio"],
            "query_diversity": decision["query_diversity"],
        }
    )

    if not decision["allowed"]:
        return {
            "allowed": False,
            "prediction": None,
            "message": f"Request blocked by ModelGuard ({decision['defence_action']})",
            "defence": decision,
        }

    return {
        "allowed": True,
        "prediction": pred_label,
        "label_name": "malignant" if pred_label == 0 else "benign",
        "confidence": confidence,
        "defence": decision,
    }


@app.get("/logs")
def get_logs(limit: int = 50):
    ensure_log_file()
    with open(LOG_PATH, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {"total_logs": len(rows), "recent": rows[-limit:]}
