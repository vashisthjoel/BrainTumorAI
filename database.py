"""
SQLite Database Layer for BrainTumorAI Studies and Reports.
"""

import os
import json
import sqlite3
from datetime import datetime
from typing import List, Dict, Any, Optional
from brain_tumor_ai_v2.app.backend.config import settings

def get_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(settings.DATABASE_PATH), exist_ok=True)
    conn = sqlite3.connect(settings.DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS studies (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        study_id TEXT UNIQUE NOT NULL,
        timestamp TEXT NOT NULL,
        filename TEXT NOT NULL,
        v1_prediction TEXT,
        v1_confidence REAL,
        v2_prediction TEXT,
        v2_confidence REAL,
        probabilities_json TEXT,
        uncertainty_json TEXT,
        domain_shift_json TEXT,
        report_markdown TEXT,
        review_status TEXT DEFAULT 'PENDING_REVIEW',
        physician_notes TEXT,
        reviewed_by TEXT,
        reviewed_at TEXT
    );
    """)
    conn.commit()
    conn.close()

def save_study(study: Dict[str, Any]) -> str:
    conn = get_connection()
    cursor = conn.cursor()
    
    study_id = study.get("study_id") or f"STU-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    timestamp = study.get("timestamp") or datetime.now().isoformat()
    
    cursor.execute("""
    INSERT OR REPLACE INTO studies (
        study_id, timestamp, filename, v1_prediction, v1_confidence,
        v2_prediction, v2_confidence, probabilities_json, uncertainty_json,
        domain_shift_json, report_markdown, review_status, physician_notes,
        reviewed_by, reviewed_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        study_id,
        timestamp,
        study.get("filename", "unnamed_scan.jpg"),
        study.get("v1_prediction"),
        study.get("v1_confidence"),
        study.get("v2_prediction"),
        study.get("v2_confidence"),
        json.dumps(study.get("probabilities", {})),
        json.dumps(study.get("uncertainty", {})),
        json.dumps(study.get("domain_shift", {})),
        study.get("report_markdown", ""),
        study.get("review_status", "PENDING_REVIEW"),
        study.get("physician_notes", ""),
        study.get("reviewed_by", ""),
        study.get("reviewed_at", "")
    ))
    conn.commit()
    conn.close()
    return study_id

def get_all_studies(limit: int = 50) -> List[Dict[str, Any]]:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
    SELECT * FROM studies ORDER BY id DESC LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    conn.close()
    
    results = []
    for r in rows:
        item = dict(r)
        item["probabilities"] = json.loads(item["probabilities_json"]) if item["probabilities_json"] else {}
        item["uncertainty"] = json.loads(item["uncertainty_json"]) if item["uncertainty_json"] else {}
        item["domain_shift"] = json.loads(item["domain_shift_json"]) if item["domain_shift_json"] else {}
        results.append(item)
    return results

def get_study_by_id(study_id: str) -> Optional[Dict[str, Any]]:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM studies WHERE study_id = ?", (study_id,))
    row = cursor.fetchone()
    conn.close()
    if not row:
        return None
    item = dict(row)
    item["probabilities"] = json.loads(item["probabilities_json"]) if item["probabilities_json"] else {}
    item["uncertainty"] = json.loads(item["uncertainty_json"]) if item["uncertainty_json"] else {}
    item["domain_shift"] = json.loads(item["domain_shift_json"]) if item["domain_shift_json"] else {}
    return item

def update_study_review(study_id: str, review_data: Dict[str, Any]) -> bool:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
    UPDATE studies SET
        review_status = ?,
        physician_notes = ?,
        reviewed_by = ?,
        reviewed_at = ?
    WHERE study_id = ?
    """, (
        review_data.get("review_status", "REVIEWED"),
        review_data.get("physician_notes", ""),
        review_data.get("reviewed_by", "Attending Radiologist"),
        datetime.now().isoformat(),
        study_id
    ))
    conn.commit()
    updated = cursor.rowcount > 0
    conn.close()
    return updated
