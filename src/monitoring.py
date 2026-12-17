"""
Prediction logging and monitoring with SQLite.
"""

import os
import sqlite3
from datetime import datetime, timedelta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.environ.get("DB_PATH", os.path.join(ROOT, "data", "predictions.db"))


def _get_conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    return sqlite3.connect(DB_PATH)


def init_db():
    conn = _get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp       TEXT NOT NULL,
            brand           TEXT,
            connectivity    TEXT,
            form_factor     TEXT,
            noise_cancellation TEXT,
            has_mic         INTEGER,
            battery_hours   INTEGER,
            rating          REAL,
            predicted_price REAL,
            price_category  TEXT,
            confidence      TEXT,
            actual_price    REAL
        )
    """)
    conn.commit()
    conn.close()


def log_prediction(input_dict: dict, prediction_result: dict):
    init_db()
    conn = _get_conn()
    conn.execute(
        """
        INSERT INTO predictions
            (timestamp, brand, connectivity, form_factor, noise_cancellation,
             has_mic, battery_hours, rating, predicted_price, price_category, confidence)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.utcnow().isoformat(),
            input_dict.get("brand"),
            input_dict.get("connectivity"),
            input_dict.get("form_factor"),
            input_dict.get("noise_cancellation"),
            int(input_dict.get("has_mic", 0)),
            int(input_dict.get("battery_hours", 0)),
            float(input_dict.get("rating", 0)),
            prediction_result.get("predicted_price"),
            prediction_result.get("price_category"),
            prediction_result.get("confidence"),
        ),
    )
    conn.commit()
    conn.close()


def get_prediction_history(limit: int = 50) -> list:
    init_db()
    conn = _get_conn()
    rows = conn.execute(
        "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    cols = [d[0] for d in conn.execute("SELECT * FROM predictions LIMIT 0").description or []]
    if not cols:
        cols = ["id", "timestamp", "brand", "connectivity", "form_factor",
                "noise_cancellation", "has_mic", "battery_hours", "rating",
                "predicted_price", "price_category", "confidence", "actual_price"]
    conn.close()
    return [dict(zip(cols, row)) for row in rows]


def get_monitoring_stats() -> dict:
    init_db()
    conn = _get_conn()
    total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    today = datetime.utcnow().strftime("%Y-%m-%d")
    today_count = conn.execute(
        "SELECT COUNT(*) FROM predictions WHERE timestamp LIKE ?", (f"{today}%",)
    ).fetchone()[0]
    avg_price = conn.execute("SELECT AVG(predicted_price) FROM predictions").fetchone()[0]

    cat_rows = conn.execute(
        "SELECT price_category, COUNT(*) FROM predictions GROUP BY price_category"
    ).fetchall()
    brand_rows = conn.execute(
        "SELECT brand, COUNT(*) as cnt FROM predictions GROUP BY brand ORDER BY cnt DESC LIMIT 5"
    ).fetchall()
    conn.close()

    return {
        "total_predictions": total,
        "predictions_today": today_count,
        "avg_predicted_price": round(avg_price, 2) if avg_price else 0,
        "price_category_distribution": dict(cat_rows),
        "top_brands": [b[0] for b in brand_rows],
    }


def clear_old_predictions(days: int = 30):
    init_db()
    cutoff = (datetime.utcnow() - timedelta(days=days)).isoformat()
    conn = _get_conn()
    conn.execute("DELETE FROM predictions WHERE timestamp < ?", (cutoff,))
    conn.commit()
    conn.close()


if __name__ == "__main__":
    init_db()
    stats = get_monitoring_stats()
    print("Monitoring stats:", stats)
