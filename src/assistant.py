import os
import re
import pandas as pd
from google import genai
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

load_dotenv()
engine = create_engine(os.getenv("DATABASE_URL"), pool_pre_ping=True)
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-2.5-flash"   # if this name fails, use a flash model listed in AI Studio

SCHEMA = """
Tables (PostgreSQL):
complaints(complaint_id, date_received DATE, product, sub_product, issue,
           sub_issue, company, state, submitted_via, company_response,
           timely_response, got_relief SMALLINT)   -- got_relief=1 means monetary relief
predictions(complaint_id, predicted_category, confidence, risk_score, needs_review)
daily_counts(date, product, actual, forecast, upper_bound, is_spike)  -- weekly rows
Products: Debt collection; Credit card or prepaid card; Mortgage;
Checking or savings account; Money transfer, virtual currency, or money service;
Student loan; Vehicle loan or lease; Payday loan, title loan, or personal loan.
Data covers 2018-05-01 to 2021-04-30.
"""

FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|truncate|create|grant|revoke|copy)\b|;",
    re.I)


def make_sql(question: str) -> str:
    prompt = ("You write one read-only PostgreSQL SELECT query. "
              "Use only the tables given. Never select the narrative column. "
              "If the question asks to modify, delete or create data, or asks "
              "for the complaint narrative text, return exactly: "
              "SELECT 'I can only run read-only queries and cannot show complaint text' AS message. "
              "Return only the SQL, no explanation, no markdown.\n"
              + SCHEMA + "\nQuestion: " + question)
    resp = client.models.generate_content(model=MODEL, contents=prompt)
    sql = resp.text.strip().strip("`")
    return re.sub(r"^sql\s*", "", sql, flags=re.I).strip()


def is_safe(sql: str) -> bool:
    return (sql.lower().startswith("select")
            and not FORBIDDEN.search(sql)
            and "narrative" not in sql.lower())


def ask(question: str):
    sql = make_sql(question)
    if not is_safe(sql):
        return sql, None, "Blocked: the generated query was not a safe SELECT."
    if " limit " not in sql.lower():
        sql += " LIMIT 100"
    with engine.connect() as conn:
        conn.execute(text("SET statement_timeout = 5000"))
        df = pd.read_sql(text(sql), conn)
    return sql, df, None


if __name__ == "__main__":
    q = input("Question: ")
    sql, df, err = ask(q)
    print("\nSQL:", sql)
    print(err or df.to_string(index=False))