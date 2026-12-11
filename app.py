from datetime import date, timedelta
import json
import os
import sqlite3
from typing import Literal

from dotenv import load_dotenv
import streamlit as st
from langchain_core.output_parsers import PydanticOutputParser
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from prompts import expense_parser_prompt, savings_coach_prompt
from receipt_parser import parse_uploaded_receipt

load_dotenv()

DB_PATH = "bills.db"


class ParsedExpense(BaseModel):
    expense_date: str = Field(description="Date in YYYY-MM-DD format")
    category: str = Field(description="Expense category such as Groceries, Bills, Dining, Travel, or Other")
    amount: float = Field(gt=0, description="Amount spent in INR")
    item: str = Field(description="Short name or description of the item or bill")


class ExpenseUpdate(BaseModel):
    target_item: str = Field(description="Name or keyword of the existing expense to update, e.g. 'momo'")
    new_expense_date: str | None = Field(default=None, description="Updated date in YYYY-MM-DD format, or null if unchanged")
    new_category: str | None = Field(default=None, description="Updated category, or null if unchanged")
    new_amount: float | None = Field(default=None, description="Updated amount in INR, or null if unchanged")


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS expenses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                expense_date TEXT NOT NULL,
                category TEXT NOT NULL,
                amount REAL NOT NULL,
                item TEXT NOT NULL
            )
            """
        )
        conn.commit()


def add_expense(expense: ParsedExpense) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO expenses (expense_date, category, amount, item)
            VALUES (?, ?, ?, ?)
            """,
            (expense.expense_date, expense.category.strip().title(), float(expense.amount), expense.item.strip()),
        )
        conn.commit()


def update_latest_expense(upd: ExpenseUpdate) -> tuple[int, str, str, float, str] | None:
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            """
            SELECT id, expense_date, category, amount, item
            FROM expenses
            WHERE LOWER(item) LIKE ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (f"%{upd.target_item.strip().lower()}%",),
        ).fetchone()
        if not row:
            return None

        row_id, old_date, old_cat, old_amt, old_item = row
        final_date = upd.new_expense_date or old_date
        final_cat = upd.new_category.strip().title() if upd.new_category else old_cat
        final_amt = float(upd.new_amount) if upd.new_amount is not None else old_amt

        conn.execute(
            """
            UPDATE expenses
            SET expense_date = ?, category = ?, amount = ?
            WHERE id = ?
            """,
            (final_date, final_cat, final_amt, row_id),
        )
        conn.commit()
        return (row_id, final_date, final_cat, final_amt, old_item)


def get_30d_rows() -> list[tuple[str, str, float, str]]:
    cutoff = (date.today() - timedelta(days=30)).isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            """
            SELECT expense_date, category, amount, item
            FROM expenses
            WHERE expense_date >= ?
            ORDER BY expense_date DESC, id DESC
            """,
            (cutoff,),
        )
        return cursor.fetchall()


def build_spending_summary(rows: list[tuple[str, str, float, str]]) -> tuple[float, dict[str, tuple[int, float]]]:
    total = sum(r[2] for r in rows)
    by_cat: dict[str, tuple[int, float]] = {}
    for _, category, amount, _ in rows:
        count, cat_total = by_cat.get(category, (0, 0.0))
        by_cat[category] = (count + 1, cat_total + amount)
    return total, by_cat


def format_summary_for_prompt(total: float, by_cat: dict[str, tuple[int, float]]) -> str:
    if not by_cat:
        return "Total Spend (30d): ₹0.00 | No expenses recorded in the last 30 days."
    parts = [f"{cat}: ₹{amt:,.2f} ({cnt} {'bill' if cnt == 1 else 'bills'})" for cat, (cnt, amt) in sorted(by_cat.items())]
    return f"Total Spend (30d): ₹{total:,.2f} | " + " | ".join(parts)


def format_recent_entries(rows: list[tuple[str, str, float, str]], limit: int = 15) -> str:
    if not rows:
        return "None"
    return "\n".join(f"- {d} | {cat} | ₹{amt:,.2f} | {item}" for d, cat, amt, item in rows[:limit])


def _get_groq_api_key() -> str | None:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        try:
            api_key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
        except Exception:
            api_key = ""
    if not api_key:
        st.error("Missing `GROQ_API_KEY`. Add it to your `.env` file or Streamlit Secrets.")
        return None
    return api_key


def get_llm() -> ChatGroq | None:
    api_key = _get_groq_api_key()
    if not api_key:
        return None
    return ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.2,
        api_key=api_key,
    )


def extract_expense_from_text(llm: ChatGroq, user_text: str) -> ParsedExpense:
    parser = PydanticOutputParser(pydantic_object=ParsedExpense)
    prompt_with_format = expense_parser_prompt.partial(
        format_instructions=parser.get_format_instructions()
    )
    chain = prompt_with_format | llm | parser
    return chain.invoke({
        "current_date": date.today().isoformat(),
        "user_input": user_text,
    })


def get_vision_llm() -> ChatGroq | None:
    api_key = _get_groq_api_key()
    if not api_key:
        return None
    return ChatGroq(
        model="qwen/qwen3.8-27b",
        temperature=0.1,
        max_tokens=512,
        api_key=api_key,
    )


def ask_savings_coach(llm: ChatGroq, question: str, rows: list[tuple[str, str, float, str]]) -> str:
    total, by_cat = build_spending_summary(rows)
    chain = savings_coach_prompt | llm
    result = chain.invoke({
        "spending_summary": format_summary_for_prompt(total, by_cat),
        "recent_entries": format_recent_entries(rows),
        "user_question": question,
    })
    return result.content


def classify_intent(llm: ChatGroq, message: str) -> Literal["log_expense", "update_expense", "ask_coach"]:
    routing_prompt = (
        "Classify the user's message as one of:\n"
        "- 'log_expense': adding a new purchase, bill, or payment\n"
        "- 'update_expense': editing/changing/fixing an already logged item (e.g., changing its date, price, or category)\n"
        "- 'ask_coach': asking questions, totals, breakdowns, or savings advice\n"
        "Reply with ONLY one label: log_expense, update_expense, or ask_coach.\n\n"
        f"Message: {message}"
    )
    verdict = llm.invoke(routing_prompt).content.strip().lower()
    if "update_expense" in verdict:
        return "update_expense"
    if "log_expense" in verdict:
        return "log_expense"
    return "ask_coach"


def main() -> None:
    st.set_page_config(page_title="AI Bill & Savings Coach", page_icon="🧾", layout="wide")
    init_db()

    st.title("🧾 AI Bill Tracker & Money-Saving Coach")

    rows_30d = get_30d_rows()
    total_30d, by_cat_30d = build_spending_summary(rows_30d)

    with st.sidebar:
        st.header("1. Upload Receipt / Bill")
        uploaded_file = st.file_uploader(
            "Upload bill photo or PDF",
            type=["jpg", "jpeg", "png", "pdf"],
            help="200MB per file • JPG, PNG, PDF",
        )
        if uploaded_file is not None:
            st.caption(f"Selected: **{uploaded_file.name}**")
            if st.button("Extract & Save Bill", use_container_width=True):
                llm = get_llm()
                vision_llm = get_vision_llm()
                if llm and vision_llm:
                    with st.spinner("Reading receipt..."):
                        try:
                            parsed_bill = parse_uploaded_receipt(
                                text_llm=llm,
                                vision_llm=vision_llm,
                                file_name=uploaded_file.name,
                                file_bytes=uploaded_file.getvalue(),
                                parsed_expense_cls=ParsedExpense,
                            )
                            add_expense(parsed_bill)
                            st.success(
                                f"Saved ₹{parsed_bill.amount:,.2f} ({parsed_bill.category}) on {parsed_bill.expense_date}"
                            )
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Could not parse receipt: {exc}")

        st.divider()
        st.header("2. Last 30 Days Snapshot")
        st.metric("Total Spend (30d)", f"₹{total_30d:,.2f}")
        if by_cat_30d:
            for cat, (cnt, amt) in sorted(by_cat_30d.items()):
                st.write(f"*{cat}:* ₹{amt:,.2f} ({cnt} {'bill' if cnt == 1 else 'bills'})")
        else:
            st.caption("No expenses logged in the last 30 days.")

    st.subheader("Ask about your spending or how to save money")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_prompt = st.chat_input("e.g., I paid 100 for milk yesterday, add it — or How can I save on groceries?")
    if not user_prompt:
        return

    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    llm = get_llm()
    if llm is None:
        return

    intent: Literal["log_expense", "update_expense", "ask_coach"] = "ask_coach"

    with st.chat_message("assistant"):
        with st.spinner("Working on it..."):
            try:
                intent = classify_intent(llm, user_prompt)
                if intent == "log_expense":
                    parsed = extract_expense_from_text(llm, user_prompt)
                    add_expense(parsed)

                    updated_rows = get_30d_rows()
                    _, updated_cats = build_spending_summary(updated_rows)

                    table_lines = [
                        "| *Category* | *Count* | *Total* |",
                        "| :--- | :---: | ---: |",
                    ]
                    for cat, (cnt, amt) in sorted(updated_cats.items()):
                        table_lines.append(f"| {cat} | {cnt} | ₹{amt:,.2f} |")

                    reply_text = (
                        "✅ *Expense logged*\n"
                        f"- *Date:* {parsed.expense_date}\n"
                        f"- *Category:* {parsed.category.strip().title()}\n"
                        f"- *Amount:* ₹{parsed.amount:,.2f}\n"
                        f"- *Item:* {parsed.item.strip()}\n\n"
                        "Your updated 30‑day spend totals are now:\n\n"
                        + "\n".join(table_lines)
                    )
                elif intent == "update_expense":
                    upd_parser = PydanticOutputParser(pydantic_object=ExpenseUpdate)
                    upd_prompt = (
                        f"Today's date is {date.today().isoformat()}. "
                        "Extract what existing item the user wants to update and which fields changed.\n"
                        f"{upd_parser.get_format_instructions()}\n\n"
                        f"User request: {user_prompt}"
                    )
                    parsed_upd = upd_parser.parse(llm.invoke(upd_prompt).content)
                    updated = update_latest_expense(parsed_upd)
                    if updated:
                        _, new_date, new_cat, new_amt, item_name = updated
                        reply_text = (
                            f"✅ Updated **{item_name}** ({new_cat}): "
                            f"**₹{new_amt:,.2f}** on **{new_date}**."
                        )
                    else:
                        reply_text = f"⚠️ Couldn't find a logged expense matching **{parsed_upd.target_item}**."
                else:
                    reply_text = ask_savings_coach(llm, user_prompt, rows_30d)

            except Exception as exc:
                reply_text = f"⚠️ Could not process that request: `{exc}`"

        st.markdown(reply_text)
        st.session_state.messages.append({"role": "assistant", "content": reply_text})

    # Refresh sidebar totals immediately after logging or updating an expense
    if intent in ("log_expense", "update_expense"):
        st.rerun()


if __name__ == "__main__":
    main()
