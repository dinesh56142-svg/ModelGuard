import hashlib
import json


def hash_features(features: list[float]) -> str:
    """Create a deterministic hash of a rounded feature vector to detect repeated queries."""
    rounded = [round(float(x), 4) for x in features]
    payload = json.dumps(rounded, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def compute_session_features(events: list[dict]) -> dict:
    """Compute transparent, syllabus-aligned behavioural features for a session."""
    if not events:
        return {
            "request_count": 0,
            "session_duration_sec": 0.0,
            "request_rate_per_sec": 0.0,
            "unique_queries": 0,
            "repeated_query_ratio": 0.0,
            "query_diversity": 1.0,
        }

    request_count = len(events)
    timestamps = [e["timestamp"] for e in events]
    duration = max(0.0, max(timestamps) - min(timestamps))
    # Floor duration to 1.0s for very short bursts to avoid division by zero
    request_rate = request_count / max(duration, 1.0)

    hashes = [e["query_hash"] for e in events]
    unique_queries = len(set(hashes))
    repeated_queries = request_count - unique_queries
    repeated_ratio = repeated_queries / request_count
    diversity = unique_queries / request_count

    return {
        "request_count": request_count,
        "session_duration_sec": round(duration, 4),
        "request_rate_per_sec": round(request_rate, 4),
        "unique_queries": unique_queries,
        "repeated_query_ratio": round(repeated_ratio, 4),
        "query_diversity": round(diversity, 4),
    }
