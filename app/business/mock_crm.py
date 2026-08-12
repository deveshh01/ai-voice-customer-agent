"""
Mock Business Tools Layer.

Simulates the "Business Tools Layer" from the architecture diagram:
CRM API, Database, Calendar Booking, Payment Gateway, Internal Microservices.

Uses SQLite so the whole project runs at zero cost with no external
service dependency. In production, swap these functions for real
CRM/ERP/calendar API calls (Salesforce, HubSpot, Google Calendar, etc.)
without changing the agent tool interface.
"""
import sqlite3
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from app.config import settings
from app.utils.logger import logger


def _get_connection() -> sqlite3.Connection:
    Path(settings.SQLITE_DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.SQLITE_DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(seed: bool = True) -> None:
    """Create tables and optionally seed with sample data."""
    conn = _get_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS orders (
            order_id TEXT PRIMARY KEY,
            customer_phone TEXT,
            item TEXT,
            status TEXT,
            eta TEXT,
            created_at TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS appointments (
            appointment_id TEXT PRIMARY KEY,
            customer_phone TEXT,
            customer_name TEXT,
            service TEXT,
            slot_time TEXT,
            status TEXT,
            created_at TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS escalations (
            escalation_id TEXT PRIMARY KEY,
            customer_phone TEXT,
            reason TEXT,
            transcript_snippet TEXT,
            created_at TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS call_logs (
            call_sid TEXT PRIMARY KEY,
            customer_phone TEXT,
            started_at TEXT,
            ended_at TEXT,
            transcript TEXT,
            outcome TEXT
        )
    """)

    conn.commit()

    if seed:
        cur.execute("SELECT COUNT(*) as c FROM orders")
        if cur.fetchone()["c"] == 0:
            sample_orders = [
                ("ORD-1001", "+15551234567", "Wireless Headphones", "Shipped",
                 (datetime.now() + timedelta(days=2)).strftime("%Y-%m-%d"), datetime.now().isoformat()),
                ("ORD-1002", "+15559876543", "Smart Watch", "Processing",
                 (datetime.now() + timedelta(days=5)).strftime("%Y-%m-%d"), datetime.now().isoformat()),
                ("ORD-1003", "+15551112222", "Laptop Stand", "Delivered",
                 (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d"), datetime.now().isoformat()),
            ]
            cur.executemany(
                "INSERT INTO orders VALUES (?,?,?,?,?,?)", sample_orders
            )
            conn.commit()
            logger.info("Seeded sample orders into business.db")

    conn.close()


def get_order_status(order_id: str) -> dict:
    """Tool: look up an order's status by ID."""
    conn = _get_connection()
    row = conn.execute(
        "SELECT * FROM orders WHERE order_id = ? COLLATE NOCASE", (order_id,)
    ).fetchone()
    conn.close()
    if not row:
        return {"found": False, "message": f"No order found with ID {order_id}."}
    return {
        "found": True,
        "order_id": row["order_id"],
        "item": row["item"],
        "status": row["status"],
        "eta": row["eta"],
    }


def book_appointment(customer_phone: str, customer_name: str, service: str, slot_time: str) -> dict:
    """Tool: create a calendar booking / appointment."""
    conn = _get_connection()
    appointment_id = f"APT-{uuid.uuid4().hex[:8].upper()}"
    conn.execute(
        "INSERT INTO appointments VALUES (?,?,?,?,?,?,?)",
        (appointment_id, customer_phone, customer_name, service, slot_time,
         "Confirmed", datetime.now().isoformat()),
    )
    conn.commit()
    conn.close()
    logger.info(f"Booked appointment {appointment_id} for {customer_name} ({service}) at {slot_time}")
    return {
        "appointment_id": appointment_id,
        "status": "Confirmed",
        "service": service,
        "slot_time": slot_time,
    }


def log_escalation(customer_phone: str, reason: str, transcript_snippet: str) -> dict:
    """Tool: route complex issues to a human agent (logged for follow-up)."""
    conn = _get_connection()
    escalation_id = f"ESC-{uuid.uuid4().hex[:8].upper()}"
    conn.execute(
        "INSERT INTO escalations VALUES (?,?,?,?,?)",
        (escalation_id, customer_phone, reason, transcript_snippet, datetime.now().isoformat()),
    )
    conn.commit()
    conn.close()
    logger.warning(f"Escalation logged: {escalation_id} — reason: {reason}")
    return {"escalation_id": escalation_id, "status": "Routed to human agent"}


def log_call(call_sid: str, customer_phone: str, transcript: str = "", outcome: str = "in_progress",
             ended: bool = False) -> None:
    """Persist call metadata for the observability dashboard."""
    conn = _get_connection()
    existing = conn.execute("SELECT * FROM call_logs WHERE call_sid = ?", (call_sid,)).fetchone()
    now = datetime.now().isoformat()
    if existing is None:
        conn.execute(
            "INSERT INTO call_logs VALUES (?,?,?,?,?,?)",
            (call_sid, customer_phone, now, None, transcript, outcome),
        )
    else:
        conn.execute(
            "UPDATE call_logs SET transcript = ?, outcome = ?, ended_at = ? WHERE call_sid = ?",
            (transcript, outcome, now if ended else existing["ended_at"], call_sid),
        )
    conn.commit()
    conn.close()


def get_all_orders() -> list[dict]:
    conn = _get_connection()
    rows = conn.execute("SELECT * FROM orders").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_all_appointments() -> list[dict]:
    conn = _get_connection()
    rows = conn.execute("SELECT * FROM appointments").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_all_escalations() -> list[dict]:
    conn = _get_connection()
    rows = conn.execute("SELECT * FROM escalations").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_all_call_logs() -> list[dict]:
    conn = _get_connection()
    rows = conn.execute("SELECT * FROM call_logs ORDER BY started_at DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]
