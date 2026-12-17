import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

load_dotenv()
engine = create_engine(
    os.getenv("DATABASE_URL"), pool_pre_ping=True, pool_recycle=300,
    connect_args={"keepalives": 1, "keepalives_idle": 30,
                  "keepalives_interval": 10, "keepalives_count": 5})
os.makedirs("docs/screenshots", exist_ok=True)

WINDOW = 8        # weeks used as the "normal" baseline
Z = 3.0           # std devs above normal that count as a spike
MIN_COUNT = 10    # ignore tiny counts so small numbers don't trigger alarms

# ---------- 1. Weekly counts per product (local file, no big download) ----------
df = pd.read_csv("data/cleaned.csv", parse_dates=["date_received"],
                 usecols=["date_received", "product"])
weekly = (df.groupby(["product", pd.Grouper(key="date_received", freq="W-MON",
                                            label="left", closed="left")])
            .size().rename("actual").reset_index())

# fill missing weeks with 0 so every product has a full timeline
full = []
for prod, g in weekly.groupby("product"):
    idx = pd.date_range(g["date_received"].min(), g["date_received"].max(), freq="W-MON")
    g = g.set_index("date_received").reindex(idx, fill_value=0)
    g["product"] = prod
    full.append(g.rename_axis("date").reset_index())
w = pd.concat(full, ignore_index=True)


# ---------- 2. Rolling baseline, using ONLY past weeks (no peeking) ----------
def add_bands(g):
    g = g.sort_values("date").copy()
    past = g["actual"].shift(1)
    mean = past.rolling(WINDOW, min_periods=4).mean()
    std = past.rolling(WINDOW, min_periods=4).std().fillna(0)
    std = np.maximum(std, np.sqrt(mean.clip(lower=1)))   # Poisson-style floor
    g["forecast"] = mean
    g["upper_bound"] = mean + Z * std
    g["is_spike"] = (g["actual"] > g["upper_bound"]) & (g["actual"] >= MIN_COUNT)
    return g


w = pd.concat([add_bands(g) for _, g in w.groupby("product")],
              ignore_index=True)
w = w.dropna(subset=["forecast"]).reset_index(drop=True)

print("Weeks analysed:", len(w))
print("Spikes found  :", int(w["is_spike"].sum()))
print("\nTop spikes:")
top = (w[w["is_spike"]].assign(excess=lambda d: d["actual"] - d["upper_bound"])
       .sort_values("excess", ascending=False).head(10))
print(top[["date", "product", "actual", "forecast", "upper_bound"]]
      .round(1).to_string(index=False))

# ---------- 3. How often does it flag? ----------
print(f"\nSpike rate: {w['is_spike'].mean():.1%} of product-weeks")

# ---------- 4. Chart for the README ----------
prod = w.groupby("product")["actual"].sum().idxmax()
g = w[w["product"] == prod]
plt.figure(figsize=(11, 4.5))
plt.plot(g["date"], g["actual"], label="Actual", color="#1D4ED8")
plt.plot(g["date"], g["forecast"], label="Expected", color="#F59E0B")
plt.fill_between(g["date"], g["forecast"], g["upper_bound"], alpha=0.2, color="#F59E0B")
sp_ = g[g["is_spike"]]
plt.scatter(sp_["date"], sp_["actual"], color="#EF4444", zorder=5, label="Spike")
plt.title(f"Weekly complaints: {prod}")
plt.legend()
plt.tight_layout()
plt.savefig("docs/screenshots/spikes.png", dpi=150)

# ---------- 5. Save to Supabase (table daily_counts, one row per week) ----------
out = w[["date", "product", "actual", "forecast", "upper_bound", "is_spike"]].copy()
out["forecast"] = out["forecast"].round(2)
out["upper_bound"] = out["upper_bound"].round(2)
with engine.begin() as conn:
    conn.execute(text("DELETE FROM daily_counts"))
out.to_sql("daily_counts", engine, if_exists="append", index=False,
           chunksize=500, method="multi")
print("\nSaved", len(out), "rows to daily_counts")