import os
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_recall_curve)

load_dotenv()
engine = create_engine(
    os.getenv("DATABASE_URL"), pool_pre_ping=True, pool_recycle=300,
    connect_args={"keepalives": 1, "keepalives_idle": 30,
                  "keepalives_interval": 10, "keepalives_count": 5})
os.makedirs("models", exist_ok=True)
os.makedirs("docs/screenshots", exist_ok=True)

# ---------- 1. Load. NO leakage columns (company_response, public_response,
# timely_response, date_sent) are used as features. ----------
df = pd.read_csv("data/cleaned.csv", parse_dates=["date_received"],
                 usecols=["complaint_id", "date_received", "product", "issue",
                          "state", "submitted_via", "narrative", "got_relief"])
df = df.sort_values("date_received").reset_index(drop=True)
for c in ["issue", "state", "submitted_via"]:
    df[c] = df[c].fillna("Unknown")

n = len(df)
tr, va = int(n * 0.70), int(n * 0.85)
train, val, test = df.iloc[:tr], df.iloc[tr:va], df.iloc[va:]
print("positive rate train/test:",
      round(train.got_relief.mean(), 3), round(test.got_relief.mean(), 3))

# ---------- 2. Features: TF-IDF text + one-hot categoricals ----------
tfidf = TfidfVectorizer(max_features=20_000, ngram_range=(1, 2), min_df=5,
                        max_df=0.9, sublinear_tf=True, stop_words="english")
cat_cols = ["product", "issue", "state", "submitted_via"]
ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=20)

def feats(d, fit=False):
    if fit:
        return sp.hstack([tfidf.fit_transform(d["narrative"]),
                          ohe.fit_transform(d[cat_cols])]).tocsr()
    return sp.hstack([tfidf.transform(d["narrative"]),
                      ohe.transform(d[cat_cols])]).tocsr()

X_tr = feats(train, fit=True)
X_va, X_te = feats(val), feats(test)
y_tr, y_va, y_te = train.got_relief, val.got_relief, test.got_relief
names = list(tfidf.get_feature_names_out()) + list(ohe.get_feature_names_out(cat_cols))

# ---------- 3. Compare models ----------
lr = LogisticRegression(max_iter=2000, C=2, class_weight="balanced")
lr.fit(X_tr, y_tr)
print("LogReg   val ROC-AUC:", round(roc_auc_score(y_va, lr.predict_proba(X_va)[:, 1]), 3),
      "PR-AUC:", round(average_precision_score(y_va, lr.predict_proba(X_va)[:, 1]), 3))

from xgboost import XGBClassifier
spw = (y_tr == 0).sum() / (y_tr == 1).sum()
xgb = XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.1,
                    scale_pos_weight=spw, tree_method="hist", n_jobs=-1,
                    subsample=0.8, colsample_bytree=0.5)
xgb.fit(X_tr, y_tr)
print("XGBoost  val ROC-AUC:", round(roc_auc_score(y_va, xgb.predict_proba(X_va)[:, 1]), 3),
      "PR-AUC:", round(average_precision_score(y_va, xgb.predict_proba(X_va)[:, 1]), 3))

# ---------- 4. Pick the better model, evaluate on TEST ----------
cands = {"LogReg": lr, "XGBoost": xgb}
best_name = max(cands, key=lambda k: roc_auc_score(y_va, cands[k].predict_proba(X_va)[:, 1]))
best = cands[best_name]
p_te = best.predict_proba(X_te)[:, 1]
print(f"\nBest: {best_name}")
print("TEST ROC-AUC:", round(roc_auc_score(y_te, p_te), 3))
print("TEST PR-AUC :", round(average_precision_score(y_te, p_te), 3),
      "(baseline = positive rate", round(y_te.mean(), 3), ")")

# Precision in the top 10% highest-risk complaints
k = int(len(p_te) * 0.10)
top = np.argsort(-p_te)[:k]
print("Relief rate in top 10% riskiest:", round(y_te.iloc[top].mean(), 3),
      "vs overall", round(y_te.mean(), 3))

# ---------- 5. SHAP explanation (on a test sample) ----------
sample = X_te[:500]
if best_name == "LogReg":
    explainer = shap.LinearExplainer(lr, X_tr[:2000])
    sv = explainer.shap_values(sample)
    sv = sv.toarray() if sp.issparse(sv) else sv
else:
    explainer = shap.TreeExplainer(xgb)
    sv = explainer.shap_values(sample)
plt.figure()
shap.summary_plot(sv, sample.toarray(), feature_names=names,
                  max_display=20, show=False)
plt.tight_layout()
plt.savefig("docs/screenshots/shap_summary.png", dpi=150, bbox_inches="tight")
print("Saved SHAP chart")

# ---------- 6. Save model, then score all complaints ----------
joblib.dump({"tfidf": tfidf, "ohe": ohe, "model": best, "cat_cols": cat_cols,
             "feature_names": names, "name": best_name},
            "models/risk_model.joblib")

X_all = feats(df)
risk = best.predict_proba(X_all)[:, 1]
rs = pd.DataFrame({"complaint_id": df["complaint_id"],
                   "risk_score": risk.round(4)})

with engine.begin() as conn:
    conn.execute(text("DROP TABLE IF EXISTS risk_tmp"))
rs.to_sql("risk_tmp", engine, index=False, chunksize=1000, method="multi")
with engine.begin() as conn:
    conn.execute(text("""
        UPDATE predictions p SET risk_score = r.risk_score
        FROM risk_tmp r WHERE p.complaint_id = r.complaint_id"""))
    conn.execute(text("DROP TABLE risk_tmp"))
print("Saved risk scores for", len(rs), "complaints")