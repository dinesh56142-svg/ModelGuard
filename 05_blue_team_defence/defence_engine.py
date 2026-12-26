import os
import time
import uuid
import joblib
import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.ensemble import IsolationForest
from db import get_connection

MODEL_PATH = "05_blue_team_defence/isolation_forest.joblib"

class LayeredAPIDefence:
    def __init__(self, max_reqs_per_10s: int = 15, min_events_for_anomaly: int = 12):
        self.max_reqs_per_10s = max_reqs_per_10s
        self.min_events_for_anomaly = min_events_for_anomaly
        self.sessions = defaultdict(list)  # session_id -> list of (timestamp, text_len)
        self.flagged_sessions = {}         # session_id -> reason
        self.iso_forest = self._load_or_train_detector()

    def _extract_session_features(self, events: list[tuple[float, int]]) -> list[float]:
        timestamps = [e[0] for e in events]
        lengths = [e[1] for e in events]

        duration = max(timestamps[-1] - timestamps[0], 1e-3)
        req_rate = len(events) / duration

        if len(timestamps) > 1:
            gaps = np.diff(timestamps)
            mean_gap = float(np.mean(gaps))
            std_gap = float(np.std(gaps))
        else:
            mean_gap, std_gap = 1.0, 0.5

        mean_len = float(np.mean(lengths))
        std_len = float(np.std(lengths))

        return [req_rate, mean_gap, std_gap, mean_len, std_len]

    def _load_or_train_detector(self) -> IsolationForest:
        os.makedirs("05_blue_team_defence", exist_ok=True)
        if os.path.exists(MODEL_PATH):
            return joblib.load(MODEL_PATH)

        # Generate synthetic benign baseline session feature vectors (human-paced usage)
        rng = np.random.default_rng(42)
        benign_features = []
        for _ in range(300):
            n_reqs = rng.integers(5, 18)
            gaps = rng.uniform(0.6, 3.5, size=n_reqs - 1)
            timestamps = np.concatenate([[0.0], np.cumsum(gaps)])
            lengths = rng.integers(80, 320, size=n_reqs)
            events = list(zip(timestamps.tolist(), lengths.tolist()))
            benign_features.append(self._extract_session_features(events))

        clf = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
        clf.fit(np.array(benign_features))
        joblib.dump(clf, MODEL_PATH)
        return clf

    def _log_security_event(self, session_id: str, client_type: str, now: float, detector: str, score: float, reason: str):
        conn = get_connection()
        conn.execute(
            """INSERT INTO security_events VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (str(uuid.uuid4()), session_id, client_type, now, detector, round(float(score), 4), reason)
        )
        conn.commit()
        conn.close()

    def evaluate_request(self, session_id: str, client_type: str, now: float, text_len: int) -> tuple[bool, str]:
        if session_id in self.flagged_sessions:
            return True, self.flagged_sessions[session_id]

        self.sessions[session_id].append((now, text_len))
        events = self.sessions[session_id]

        # Layer 1: Sliding-window rate limiter (requests in last 10 seconds)
        recent_count = sum(1 for ts, _ in events if (now - ts) <= 10.0)
        if recent_count > self.max_reqs_per_10s:
            reason = f"RateLimitExceeded ({recent_count} reqs / 10s)"
            self.flagged_sessions[session_id] = reason
            self._log_security_event(session_id, client_type, now, "RateLimiter", -1.0, reason)
            return True, reason

        # Layer 2: Behavioural feature analysis + Isolation Forest once session has enough history
        if len(events) >= self.min_events_for_anomaly:
            feats = np.array([self._extract_session_features(events)])
            pred = self.iso_forest.predict(feats)[0]          # -1 = anomaly, 1 = normal
            score = float(self.iso_forest.decision_function(feats)[0])

            # High sustained velocity or Isolation Forest outlier
            if pred == -1 or feats[0][0] > 3.0:
                reason = f"BehaviouralAnomaly (score={score:.3f}, rate={feats[0][0]:.2f}/s)"
                self.flagged_sessions[session_id] = reason
                self._log_security_event(session_id, client_type, now, "IsolationForest", score, reason)
                return True, reason

        return False, ""

defence_instance = LayeredAPIDefence()

def check_request(session_id: str, client_type: str, now: float, text_len: int) -> tuple[bool, str]:
    return defence_instance.evaluate_request(session_id, client_type, now, text_len)