import time
import uuid
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from db import init_db, get_connection

app = FastAPI(title="ModelGuard Prediction API")
init_db()

teacher_model = joblib.load("02_teacher_api/artifacts/primary_teacher.joblib")

STATE = {
    "protected_mode": False
}

# Placeholder hook: Member 5's defence module will plug into this function
defence_evaluator = None

def register_defence(fn):
    global defence_evaluator
    defence_evaluator = fn

import sys
sys.path.append("05_blue_team_defence")
from defence_engine import check_request
register_defence(check_request)

class PredictRequest(BaseModel):
    session_id: str
    client_type: str = "unknown"  # "benign" or "attack" for evaluation tracking
    text: str

class PredictResponse(BaseModel):
    request_id: str
    predicted_class: int
    probabilities: list[float]
    latency_ms: float

@app.get("/health")
def health():
    return {"status": "ok", "protected_mode": STATE["protected_mode"]}

@app.post("/config")
def set_config(protected: bool):
    STATE["protected_mode"] = protected
    return {"protected_mode": STATE["protected_mode"]}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    start_time = time.perf_counter()
    req_id = str(uuid.uuid4())
    now = time.time()
    text_len = len(req.text)

    # Run Blue Team defence check if protected_mode is enabled
    if STATE["protected_mode"] and defence_evaluator is not None:
        is_blocked, reason = defence_evaluator(req.session_id, req.client_type, now, text_len)
        if is_blocked:
            latency_ms = round((time.perf_counter() - start_time) * 1000, 3)
            conn = get_connection()
            conn.execute(
                """INSERT INTO request_logs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (req_id, req.session_id, req.client_type, now, text_len, -1, 0.0, latency_ms, 1, 1, reason)
            )
            conn.commit()
            conn.close()
            raise HTTPException(status_code=429, detail=f"Blocked by ModelGuard Defence: {reason}")

    probs = teacher_model.predict_proba([req.text])[0]
    pred_class = int(np.argmax(probs))
    max_conf = float(np.max(probs))
    latency_ms = round((time.perf_counter() - start_time) * 1000, 3)

    conn = get_connection()
    conn.execute(
        """INSERT INTO request_logs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (req_id, req.session_id, req.client_type, now, text_len, pred_class, max_conf, latency_ms, int(STATE["protected_mode"]), 0, "")
    )
    conn.commit()
    conn.close()

    return PredictResponse(
        request_id=req_id,
        predicted_class=pred_class,
        probabilities=[round(float(p), 6) for p in probs],
        latency_ms=latency_ms
    )