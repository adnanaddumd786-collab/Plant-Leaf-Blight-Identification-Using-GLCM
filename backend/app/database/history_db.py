"""SQLite persistence for optional prediction history."""

from __future__ import annotations

import json
import sqlite3
from typing import List, Optional

from app.config import settings


def _get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(settings.db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Ensure prediction history table exists."""
    with _get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                prediction_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                filename TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                classification_status TEXT NOT NULL,
                model_name TEXT NOT NULL,
                model_version TEXT NOT NULL,
                warnings_json TEXT NOT NULL,
                image_reference TEXT
            )
            """
        )
        conn.commit()


def record_prediction(
    prediction_id: str,
    timestamp: str,
    filename: str,
    predicted_class: str,
    confidence: float,
    classification_status: str,
    model_name: str,
    model_version: str,
    warnings: List[str],
    image_reference: Optional[str] = None,
) -> None:
    """Persist prediction metadata when history logging is enabled."""
    if not settings.enable_history:
        return
    init_db()
    stored_ref = image_reference if settings.store_history_images else None
    with _get_connection() as conn:
        conn.execute(
            """
            INSERT INTO prediction_history (
                prediction_id, timestamp, filename, predicted_class, confidence,
                classification_status, model_name, model_version, warnings_json, image_reference
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                prediction_id,
                timestamp,
                filename,
                predicted_class,
                confidence,
                classification_status,
                model_name,
                model_version,
                json.dumps(warnings),
                stored_ref,
            ),
        )
        conn.commit()


def get_history(predicted_class: Optional[str] = None, search: Optional[str] = None) -> List[dict]:
    """Query prediction history ordered newest first."""
    if not settings.enable_history:
        return []
    init_db()
    query = "SELECT * FROM prediction_history WHERE 1=1"
    params: List[object] = []

    if predicted_class and predicted_class.lower() != "all":
        query += " AND predicted_class = ?"
        params.append(predicted_class)
    if search:
        query += " AND (filename LIKE ? OR predicted_class LIKE ?)"
        term = f"%{search}%"
        params.extend([term, term])

    query += " ORDER BY timestamp DESC LIMIT 250"

    with _get_connection() as conn:
        rows = conn.execute(query, params).fetchall()

    return [
        {
            "prediction_id": row["prediction_id"],
            "timestamp": row["timestamp"],
            "filename": row["filename"],
            "predicted_class": row["predicted_class"],
            "confidence": float(row["confidence"]),
            "classification_status": row["classification_status"],
            "model_name": row["model_name"],
            "model_version": row["model_version"],
            "warnings": json.loads(row["warnings_json"]),
            "image_reference": row["image_reference"],
        }
        for row in rows
    ]


def clear_history() -> int:
    """Delete all prediction history rows and return deleted count."""
    init_db()
    with _get_connection() as conn:
        cur = conn.execute("DELETE FROM prediction_history")
        conn.commit()
        return int(cur.rowcount)
