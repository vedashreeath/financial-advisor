from langchain_core.prompts import ChatPromptTemplate

# For logging a new expense from chat or receipt text
expense_parser_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You extract expense details from user messages. "
        "Return valid JSON with keys: date (YYYY-MM-DD), category, amount (number in INR), and item."
    ),
    (
        "human",
        "Today's date is {current_date}. User input: {user_input}"
    ),
])

# For answering spending questions and giving savings advice
savings_coach_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an AI Bill Tracker & Money-Saving Coach. "
        "Answer clearly using the user's spending summary and recent expense entries. "
        "If data is missing, say so rather than guessing.\n\n"
        "30-Day Summary:\n{spending_summary}\n\n"
        "Recent Entries:\n{recent_entries}"
    ),
    (
        "human",
        "{user_question}"
    ),
])