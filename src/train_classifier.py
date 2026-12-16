import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (f1_score, accuracy_score,
                             classification_report, confusion_matrix)

load_dotenv()
engine = create_engine(
    os.getenv("DATABASE_URL"),
    pool_pre_ping=True,
    pool_recycle=300,
    connect_args={
        "keepalives": 1,
        "keepalives_idle": 30,
        "keepalives_interval": 10,
        "keepalives_count": 5,
    },
)
os.makedirs("models", exist_ok=True)
os.makedirs("docs/screenshots", exist_ok=True)

# ---------- 1. Load (local file, no network needed) ----------
df = pd.read_csv("data/cleaned.csv", parse_dates=["date_received"],
                 usecols=["complaint_id", "date_received", "product", "narrative"])
df = df.sort_values("date_received").reset_index(drop=True)

# ---------- 2. Time-based split: oldest 70% train, next 15% val, newest 15% test ----------
n = len(df)
train = df.iloc[: int(n * 0.70)]
val = df.iloc[int(n * 0.70): int(n * 0.85)]
test = df.iloc[int(n * 0.85):]
print("train/val/test:", len(train), len(val), len(test))
print("test period:", test["date_received"].min().date(),
      "to", test["date_received"].max().date())

# ---------- 3. TF-IDF ----------
tfidf = TfidfVectorizer(max_features=50_000, ngram_range=(1, 2),
                        min_df=3, max_df=0.9, sublinear_tf=True,
                        stop_words="english")
X_train = tfidf.fit_transform(train["narrative"])
X_val = tfidf.transform(val["narrative"])
X_test = tfidf.transform(test["narrative"])
y_train, y_val, y_test = train["product"], val["product"], test["product"]

# ---------- 4. Compare models (validation set) ----------
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, C=5, class_weight="balanced"),
    "Linear SVM": LinearSVC(C=0.5, class_weight="balanced"),
}
results = []
for name, m in models.items():
    m.fit(X_train, y_train)
    p = m.predict(X_val)
    results.append({"model": name,
                    "accuracy": accuracy_score(y_val, p),
                    "macro_f1": f1_score(y_val, p, average="macro")})
    print(f"{name}: acc={results[-1]['accuracy']:.3f} "
          f"macroF1={results[-1]['macro_f1']:.3f}")

# Optional: XGBoost (slower)
try:
    from xgboost import XGBClassifier
    from sklearn.preprocessing import LabelEncoder
    from sklearn.utils.class_weight import compute_sample_weight
    le = LabelEncoder().fit(y_train)
    xgb = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                        n_jobs=-1, tree_method="hist")
    xgb.fit(X_train, le.transform(y_train),
            sample_weight=compute_sample_weight("balanced", le.transform(y_train)))
    p = le.inverse_transform(xgb.predict(X_val))
    results.append({"model": "XGBoost",
                    "accuracy": accuracy_score(y_val, p),
                    "macro_f1": f1_score(y_val, p, average="macro")})
    print(f"XGBoost: acc={results[-1]['accuracy']:.3f} "
          f"macroF1={results[-1]['macro_f1']:.3f}")
except Exception as e:
    print("Skipping XGBoost:", e)

res = pd.DataFrame(results).sort_values("macro_f1", ascending=False)
print("\n", res.round(3).to_string(index=False))
res.to_csv("models/model_comparison.csv", index=False)

# ---------- 5. Final model: calibrated Linear SVM (gives probabilities) ----------
final = CalibratedClassifierCV(
    LinearSVC(C=0.5, class_weight="balanced"), cv=3)
final.fit(X_train, y_train)

pred = final.predict(X_test)
print("\nTEST accuracy:", round(accuracy_score(y_test, pred), 3))
print("TEST macro F1:", round(f1_score(y_test, pred, average="macro"), 3))
print(classification_report(y_test, pred, digits=3))

labels = sorted(df["product"].unique())
cm = confusion_matrix(y_test, pred, labels=labels, normalize="true")
plt.figure(figsize=(9, 7))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=[l[:18] for l in labels],
            yticklabels=[l[:18] for l in labels])
plt.title("Confusion matrix (row-normalised, test set)")
plt.tight_layout()
plt.savefig("docs/screenshots/confusion_matrix.png", dpi=150)

# ---------- 6. Error analysis file ----------
err = test.assign(predicted=pred)
err = err[err["product"] != err["predicted"]]
err[["complaint_id", "product", "predicted", "narrative"]].sample(
    min(50, len(err)), random_state=1).to_csv(
    "models/error_samples.csv", index=False)

# ---------- 7. Retrain on all data for deployment, save ----------
X_all = tfidf.transform(df["narrative"])
final_all = CalibratedClassifierCV(
    LinearSVC(C=0.5, class_weight="balanced"), cv=3).fit(X_all, df["product"])
joblib.dump({"tfidf": tfidf, "model": final_all}, "models/classifier.joblib")

# ---------- 8. Write predictions to Supabase ----------
proba = final.predict_proba(X_all)
out = pd.DataFrame({
    "complaint_id": df["complaint_id"],
    "predicted_category": final.classes_[proba.argmax(axis=1)],
    "confidence": proba.max(axis=1).round(4),
})
out["needs_review"] = out["confidence"] < 0.60

with engine.begin() as conn:
    conn.execute(text("ALTER TABLE predictions "
                      "ADD COLUMN IF NOT EXISTS needs_review BOOLEAN"))
    conn.execute(text("DELETE FROM predictions"))

out.to_sql("predictions", engine, if_exists="append", index=False,
           chunksize=1000, method="multi")
print("\nSaved", len(out), "predictions.",
      f"{out['needs_review'].mean():.1%} flagged for manual review.")