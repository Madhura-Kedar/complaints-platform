import pandas as pd
import re

df = pd.read_csv("data/complaints_small.csv")

# 1. Simple lowercase column names
df = df.rename(columns={
    "Date received": "date_received",
    "Product": "product",
    "Sub-product": "sub_product",
    "Issue": "issue",
    "Sub-issue": "sub_issue",
    "Consumer complaint narrative": "narrative",
    "Company public response": "public_response",
    "Company": "company",
    "State": "state",
    "ZIP code": "zip_code",
    "Tags": "tags",
    "Submitted via": "submitted_via",
    "Date sent to company": "date_sent",
    "Company response to consumer": "company_response",
    "Timely response?": "timely_response",
    "Complaint ID": "complaint_id",
})

# 2. Dates
df["date_received"] = pd.to_datetime(df["date_received"])
df["date_sent"] = pd.to_datetime(df["date_sent"])

# 3. Remove duplicates
df = df.drop_duplicates(subset=["complaint_id"])

# 4. Clean the text
def clean_text(t):
    t = re.sub(r"\b[Xx]{2,}\b", " ", t)        # XXXX placeholders
    t = re.sub(r"[{}]", "", t)                 # braces around amounts
    t = re.sub(r"\s+", " ", t).strip()         # extra whitespace
    return t

df["narrative"] = df["narrative"].astype(str).apply(clean_text)
df["narrative_len"] = df["narrative"].str.len()

# 5. Drop very short narratives
df = df[df["narrative_len"] >= 30]

# 6. Risk label: 1 if the customer got money back
df["got_relief"] = (df["company_response"] == "Closed with monetary relief").astype(int)

# 7. Fill missing values in small columns
df["state"] = df["state"].fillna("Unknown")
df["sub_product"] = df["sub_product"].fillna("Unknown")
df["sub_issue"] = df["sub_issue"].fillna("Unknown")

# 8. Save and report
df.to_csv("data/cleaned.csv", index=False)
print(df.shape)
print(df["got_relief"].mean().round(3), "share with monetary relief")
print(df["narrative_len"].describe())