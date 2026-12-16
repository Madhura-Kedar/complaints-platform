import pandas as pd

parts = []
for chunk in pd.read_csv("data/CCDB_Export_2_May_2018_through_April_2021.csv",
                         chunksize=50_000, low_memory=False):
    chunk = chunk.dropna(subset=["Consumer complaint narrative"])
    chunk = chunk[~chunk["Product"].str.contains("Credit reporting", na=False)]
    parts.append(chunk.sample(frac=0.15, random_state=42))

df = pd.concat(parts)
if len(df) > 50_000:
    df = df.sample(50_000, random_state=42)

df.to_csv("data/complaints_small.csv", index=False)
print(len(df), "rows saved")
print(df["Product"].value_counts())