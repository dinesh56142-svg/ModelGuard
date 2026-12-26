import os
import sqlite3

DB_PATH = "logs/modelguard.db"

def init_db():
    os.makedirs("logs", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS request_logs (
            request_id TEXT PRIMARY KEY,
            session_id TEXT,
            client_type TEXT,
            timestamp REAL,
            text_len INTEGER,
            predicted_class INTEGER,
            max_confidence REAL,
            latency_ms REAL,
            protected_mode INTEGER,
            blocked INTEGER,
            block_reason TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS security_events (
            event_id TEXT PRIMARY KEY,
            session_id TEXT,
            client_type TEXT,
            timestamp REAL,
            detector TEXT,
            anomaly_score REAL,
            reason TEXT
        )
    """)
    conn.commit()
    conn.close()

def get_connection():
    return sqlite3.connect(DB_PATH, check_same_thread=False)