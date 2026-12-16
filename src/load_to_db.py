import os
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv

load_dotenv()
engine = create_engine(os.getenv("DATABASE_URL"))

df = pd.read_csv("data/cleaned.csv", parse_dates=["date_received", "date_sent"])
df["zip_code"] = df["zip_code"].astype(str)

cols = ["complaint_id", "date_received", "date_sent", "product", "sub_product",
        "issue", "sub_issue", "narrative", "narrative_len", "company", "state",
        "zip_code", "tags", "submitted_via", "public_response",
        "company_response", "timely_response", "got_relief"]

df[cols].to_sql("complaints", engine, if_exists="append",
                index=False, chunksize=2000, method="multi")

with engine.connect() as conn:
    n = conn.exec_driver_sql("SELECT COUNT(*) FROM complaints").scalar()
print(n, "rows in database")