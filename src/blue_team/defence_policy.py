from collections import defaultdict
import time
from src.blue_team.request_features import compute_session_features, hash_features


class AdaptiveDefencePolicy:
    """
    Rule-based primary inline defence policy with rolling per-session state.
    Risk levels & actions (no throttling/token-bucket delay is implemented):
      - low    (0.00 - 0.39): allow           (request permitted)
      - medium (0.40 - 0.69): monitor         (normally permitted; high repetition is denied)
      - high   (0.70 - 1.00): block           (immediate rejection for this request)
                              temporary_block (30-second session block after volume >= 45)
    """

    def __init__(self, enabled: bool = True, window_seconds: float = 60.0):
        self.enabled = enabled
        self.window_seconds = window_seconds
        self.sessions: dict[str, list[dict]] = defaultdict(list)
        self.blocked_until: dict[str, float] = {}

    def reset(self):
        self.sessions.clear()
        self.blocked_until.clear()

    def evaluate_request(self, session_id: str, features: list[float], timestamp: float | None = None) -> dict:
        now = float(timestamp) if timestamp is not None else time.time()
        q_hash = hash_features(features)

        history = [
            e for e in self.sessions[session_id]
            if (now - e["timestamp"]) <= self.window_seconds
        ]
        history.append({"timestamp": now, "query_hash": q_hash})
        self.sessions[session_id] = history

        stats = compute_session_features(history)

        if not self.enabled:
            return {
                "risk_score": 0.0,
                "risk_category": "low",
                "defence_action": "allow",
                "allowed": True,
                "reason": "defence_disabled",
                **stats,
            }

        if self.blocked_until.get(session_id, 0.0) > now:
            return {
                "risk_score": 1.0,
                "risk_category": "high",
                "defence_action": "temporary_block",
                "allowed": False,
                "reason": "active_temporary_block",
                **stats,
            }

        if stats["request_count"] < 5:
            return {
                "risk_score": 0.0,
                "risk_category": "low",
                "defence_action": "allow",
                "allowed": True,
                "reason": "below_request_count_threshold",
                **stats,
            }

        score = 0.0
        reasons = []

        # Signal 1: Request rate
        if stats["request_rate_per_sec"] >= 3.0:
            score += 0.45
            reasons.append("high_request_rate")
        elif stats["request_rate_per_sec"] >= 1.5:
            score += 0.25
            reasons.append("elevated_request_rate")

        # Signal 2: Repeated-query ratio
        if stats["repeated_query_ratio"] >= 0.40:
            score += 0.35
            reasons.append("high_repetition")
        elif stats["repeated_query_ratio"] >= 0.20:
            score += 0.20
            reasons.append("moderate_repetition")

        # Signal 3: High request volume in window
        if stats["request_count"] >= 45:
            score += 0.35
            reasons.append("high_volume")
        elif stats["request_count"] >= 20:
            score += 0.20
            reasons.append("elevated_volume")

        risk_score = round(min(1.0, score), 4)

        high_repetition = stats["repeated_query_ratio"] >= 0.40
        if stats["request_count"] < 5 and high_repetition:
            risk_category = "low"
            defence_action = "allow"
            allowed = True
        elif stats["request_count"] >= 10 and stats["request_rate_per_sec"] < 1.0:
            risk_category = "high"
            defence_action = "block"
            allowed = False
            if "request_count_exceeded" not in reasons:
                reasons.append("request_count_exceeded")
        elif stats["request_count"] > 5 and high_repetition:
            risk_category = "medium"
            defence_action = "monitor"
            allowed = False
            if "high_repetition" not in reasons:
                reasons.append("high_repetition")
        elif stats["request_count"] >= 5 and stats["request_count"] <= 10 and stats["request_rate_per_sec"] < 1.0:
            risk_category = "medium"
            defence_action = "monitor"
            allowed = False
            if "request_count_exceeded" not in reasons:
                reasons.append("request_count_exceeded")
        elif risk_score >= 0.70:
            risk_category = "high"
            defence_action = "temporary_block" if stats["request_count"] >= 45 else "block"
            allowed = False
            if defence_action == "temporary_block":
                self.blocked_until[session_id] = now + 30.0
        elif risk_score >= 0.40:
            risk_category = "medium"
            defence_action = "monitor"
            allowed = True
        else:
            risk_category = "low"
            defence_action = "allow"
            allowed = True

        return {
            "risk_score": risk_score,
            "risk_category": risk_category,
            "defence_action": defence_action,
            "allowed": allowed,
            "reason": ",".join(reasons) if reasons else "normal_behaviour",
            **stats,
        }
