"""Tools for Athreya's AI receptionist agent (RAG lookup, calendar slots, bookings, enquiries)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import uuid

from langchain_core.tools import BaseTool, tool

try:
    from .rag import search_knowledge_base
except ImportError:  # Support running main.py directly inside langchain_agent/
    from rag import search_knowledge_base

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "appointments.db"
IST = timezone(timedelta(hours=5, minutes=30), name="IST")

# Default consultation hours (Mon-Sat, IST)
STANDARD_SLOTS_IST = (
    "10:00",
    "11:00",
    "12:00",
    "14:00",
    "15:00",
    "16:00",
    "17:00",
    "18:00",
)


def _get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open SQLite connection and ensure receptionist tables exist."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS appointments (
            id TEXT PRIMARY KEY,
            client_name TEXT NOT NULL,
            company TEXT,
            contact TEXT NOT NULL,
            purpose TEXT NOT NULL,
            project_description TEXT NOT NULL,
            appointment_date TEXT NOT NULL,
            appointment_time TEXT NOT NULL,
            timezone TEXT NOT NULL,
            meeting_format TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS enquiries (
            id TEXT PRIMARY KEY,
            client_name TEXT,
            contact TEXT,
            question_or_request TEXT NOT NULL,
            notes TEXT,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def _parse_date(date_str: str) -> datetime | None:
    """Parse a YYYY-MM-DD date string."""
    try:
        return datetime.strptime(date_str.strip(), "%Y-%m-%d")
    except ValueError:
        return None


def _normalize_time_24h(time_str: str) -> str | None:
    """Normalize '15:00', '3:00 PM', or '3 PM' into HH:MM 24-hour format."""
    cleaned = time_str.strip().upper().replace("IST", "").strip()
    for fmt in ("%H:%M", "%I:%M %p", "%I %p", "%I:%M%p", "%I%p"):
        try:
            return datetime.strptime(cleaned, fmt).strftime("%H:%M")
        except ValueError:
            continue
    return None


def _available_slots_for_date(date_str: str, db_path: Path = DB_PATH) -> tuple[str | None, list[str]]:
    """Compute real unbooked IST slots for a given YYYY-MM-DD date."""
    parsed = _parse_date(date_str)
    if parsed is None:
        return "Invalid date format. Please use YYYY-MM-DD (for example, 2026-12-21).", []

    now_ist = datetime.now(IST)
    target_date = parsed.date()
    if target_date < now_ist.date():
        return f"{date_str} is in the past (today in IST is {now_ist.strftime('%Y-%m-%d')}).", []

    if parsed.weekday() == 6:  # Sunday
        return (
            f"{date_str} is a Sunday. Athreya's standard consultation hours are Monday to Saturday (IST).",
            [],
        )

    with _get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT appointment_time
            FROM appointments
            WHERE appointment_date = ? AND status IN ('confirmed', 'pending')
            """,
            (date_str.strip(),),
        ).fetchall()
    booked = {row["appointment_time"] for row in rows}

    available: list[str] = []
    for slot in STANDARD_SLOTS_IST:
        if slot in booked:
            continue
        slot_dt = datetime.strptime(f"{date_str.strip()} {slot}", "%Y-%m-%d %H:%M").replace(tzinfo=IST)
        if slot_dt <= now_ist + timedelta(minutes=30):
            continue
        available.append(slot)

    return None, available


@tool
def get_current_ist_datetime() -> str:
    """Return the current date, day of week, and time in IST (UTC+5:30)."""
    now = datetime.now(IST)
    return now.strftime("Current IST date/time: %Y-%m-%d (%A) %H:%M IST (UTC+5:30)")


@tool
def check_available_slots(date_str: str) -> str:
    """Check Athreya's available appointment slots in IST for a specific date.

    Args:
        date_str: Target date in YYYY-MM-DD format.
    """
    error, available = _available_slots_for_date(date_str)
    if error:
        return error
    if not available:
        return f"No available consultation slots remain on {date_str} (IST)."
    slots_text = ", ".join(f"{s} IST" for s in available)
    return f"Available slots on {date_str}: {slots_text}"


@tool
def book_appointment(
    client_name: str,
    contact: str,
    purpose: str,
    project_description: str,
    appointment_date: str,
    appointment_time: str,
    meeting_format: str,
    company: str = "",
) -> str:
    """Book a consultation appointment with Athreya after verifying slot availability.

    Args:
        client_name: Caller's full name.
        contact: Caller's email address or phone number.
        purpose: Purpose of the meeting.
        project_description: Brief description of the caller's project or goals.
        appointment_date: Preferred date in YYYY-MM-DD format.
        appointment_time: Preferred time in IST (e.g., '15:00' or '3:00 PM').
        meeting_format: Either 'online' or 'in-person'.
        company: Company or organization name, if applicable.
    """
    norm_time = _normalize_time_24h(appointment_time)
    if norm_time is None:
        return (
            f"Could not parse appointment_time '{appointment_time}'. "
            "Please provide a valid time like '15:00' or '3:00 PM'."
        )

    fmt_clean = meeting_format.strip().lower()
    if fmt_clean not in {"online", "in-person", "in person"}:
        return "meeting_format must be either 'online' or 'in-person'."
    fmt_normalized = "in-person" if "person" in fmt_clean else "online"

    error, available = _available_slots_for_date(appointment_date)
    if error:
        return error

    if norm_time not in available:
        if not available:
            return f"The slot {appointment_date} at {norm_time} IST is unavailable, and no slots remain on that date."
        alt = ", ".join(f"{s} IST" for s in available)
        return (
            f"The slot {appointment_date} at {norm_time} IST is unavailable. "
            f"Real available slots on {appointment_date}: {alt}"
        )

    booking_id = f"APT-{uuid.uuid4().hex[:8].upper()}"
    created_at = datetime.now(IST).isoformat()
    with _get_connection() as conn:
        conn.execute(
            """
            INSERT INTO appointments (
                id, client_name, company, contact, purpose, project_description,
                appointment_date, appointment_time, timezone, meeting_format,
                status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                booking_id,
                client_name.strip(),
                company.strip() or None,
                contact.strip(),
                purpose.strip(),
                project_description.strip(),
                appointment_date.strip(),
                norm_time,
                "IST (UTC+5:30)",
                fmt_normalized,
                "confirmed",
                created_at,
            ),
        )
        conn.commit()

    return (
        f"Appointment confirmed! Booking ID: {booking_id}\n"
        f"- Client: {client_name.strip()}"
        + (f" ({company.strip()})" if company.strip() else "")
        + f"\n- Contact: {contact.strip()}\n"
        f"- Date & Time: {appointment_date.strip()} at {norm_time} IST (UTC+5:30)\n"
        f"- Format: {fmt_normalized}\n"
        f"- Purpose: {purpose.strip()}"
    )


@tool
def record_enquiry(
    question_or_request: str,
    client_name: str = "",
    contact: str = "",
    notes: str = "",
) -> str:
    """Save an unanswered question, pricing/timeline request, or callback enquiry for Athreya.

    Args:
        question_or_request: The question or request requiring Athreya's follow-up.
        client_name: Caller's name if provided.
        contact: Caller's email or phone number if provided.
        notes: Additional context from the conversation.
    """
    enquiry_id = f"ENQ-{uuid.uuid4().hex[:8].upper()}"
    created_at = datetime.now(IST).isoformat()
    with _get_connection() as conn:
        conn.execute(
            """
            INSERT INTO enquiries (id, client_name, contact, question_or_request, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                enquiry_id,
                client_name.strip() or None,
                contact.strip() or None,
                question_or_request.strip(),
                notes.strip() or None,
                created_at,
            ),
        )
        conn.commit()

    return f"Enquiry logged for Athreya with reference ID {enquiry_id}."


def get_tools() -> list[BaseTool]:
    """Return all tools available to the AI receptionist agent."""
    return [
        search_knowledge_base,
        get_current_ist_datetime,
        check_available_slots,
        book_appointment,
        record_enquiry,
    ]
