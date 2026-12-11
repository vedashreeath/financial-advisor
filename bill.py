import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

DB_PATH = Path("expenses.db")


def init_db() -> None:
    """Create the expenses table if it does not exist."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS expenses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                merchant TEXT NOT NULL,
                category TEXT NOT NULL,
                amount REAL NOT NULL,
                currency TEXT NOT NULL DEFAULT 'INR',
                items TEXT
            )
        """)


def log_expense(
    date: str,
    merchant: str,
    category: str,
    amount: float,
    items: str,
    currency: str = "INR",
) -> str:
    """Insert a parsed receipt into SQLite."""
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO expenses (date, merchant, category, amount, currency, items)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (date, merchant, category, float(amount), currency, items),
        )
    return f"Saved {merchant} ({category}): {currency} {float(amount):.2f} on {date}"


def get_spending_breakdown(days: int = 30, category: str | None = None) -> dict:
    """Return exact deterministic totals and category breakdown for the last N days."""
    init_db()
    cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")

    with sqlite3.connect(DB_PATH) as conn:
        if category:
            rows = conn.execute(
                """
                SELECT category, COUNT(*), COALESCE(SUM(amount), 0.0)
                FROM expenses
                WHERE date >= ? AND LOWER(category) = LOWER(?)
                GROUP BY category
                """,
                (cutoff, category),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT category, COUNT(*), COALESCE(SUM(amount), 0.0)
                FROM expenses
                WHERE date >= ?
                GROUP BY category
                ORDER BY SUM(amount) DESC
                """,
                (cutoff,),
            ).fetchall()

    breakdown = {}
    grand_total = 0.0
    for cat, count, total in rows:
        total_val = round(float(total), 2)
        breakdown[cat] = {"count": int(count), "total": total_val}
        grand_total += total_val

    return {
        "days": days,
        "currency": "INR",
        "symbol": "₹",
        "grand_total": round(grand_total, 2),
        "by_category": breakdown,
    }


init_db()