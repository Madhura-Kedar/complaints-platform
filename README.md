# Customer Complaint Intelligence Platform

A system that reads customer complaints sent to banks and fintechs, routes each one to the right team, flags the serious ones, detects sudden spikes in volume, and lets a manager ask questions in plain English.

Built on **33,041 real complaints** from the CFPB Consumer Complaint Database (May 2018 to April 2021).

 live demo : https://complaints-intelligence.streamlit.app/Assistant
 
## The problem

A bank receives thousands of complaints. Staff sort them by hand, urgent ones get buried, and a failing feature is noticed late. This project automates the sorting, prioritising and early-warning steps.

## What it does

| Feature | What it answers |
|---|---|
| **Routing classifier** | Which team should get this complaint? |
| **Risk score** | How likely is it to end in monetary relief (so handle it first)? |
| **Spike alerts** | Did complaints for a product suddenly jump above normal? |
| **Ask your data** | Plain-English questions answered with read-only SQL |

## Results

| Component | Result |
|---|---|
| Data | 33,041 complaints, 8 product classes |
| Routing classifier (Linear SVM, TF-IDF) | **84.6% accuracy, 0.776 macro F1** on a held-out, newer test period |
| Risk model (Logistic Regression) | **0.835 ROC-AUC**, 0.292 PR-AUC (baseline 0.072) |
| Risk model, business impact | Riskiest 10% of complaints had a **32% relief rate vs 7% overall** (4.5x) |
| Spike detection | **13 spikes** in 1,224 product-weeks (1.1%) |
| Low-confidence routing | 11.2% of complaints flagged for manual review (confidence < 0.60) |

### Model comparison (validation set)

| Model | Accuracy | Macro F1 |
|---|---|---|
| Linear SVM | 0.855 | 0.788 |
| Logistic Regression | 0.850 | 0.783 |
| XGBoost | 0.827 | 0.757 |

Linear models beat XGBoost on TF-IDF text features and trained far faster.

![Confusion matrix](docs/screenshots/confusion_matrix.png)

## Architecture

```
CFPB CSV -> cleaning (pandas) -> Supabase (PostgreSQL)
                                      |
        +-----------------------------+-----------------------------+
        |                |                     |                    |
   Classifier       Risk model            Spike detection      LLM assistant
 (TF-IDF + SVM)  (LogReg + SHAP)       (rolling baseline)   (text to read-only SQL)
        |                |                     |                    |
        +----------------+---------------------+--------------------+
                                      |
                              Streamlit dashboard
```

## Pages

- **Dashboard:** KPIs, monthly trend, products, companies, state map
- **High Risk:** complaints ranked by risk score, with filters
- **Try It:** paste a complaint, get category, confidence, risk score and an explanation of which words drove it
- **Alerts:** weekly counts vs expected range, with spikes highlighted
- **Assistant:** plain-English questions, results shown with the generated SQL

![High risk](docs/screenshots/high_risk.png)
![Alerts](docs/screenshots/alerts.png)
![SHAP summary](docs/screenshots/shap_summary.png)

## Key decisions

- **Excluded "Credit reporting" complaints.** They were 58% of the data, so a model could score well by always guessing that class.
- **Time-based split.** Trained on older complaints and tested on the newest 15%, which is more realistic than a random split.
- **Avoided leakage in the risk model.** Company response, public response, timeliness and date sent are only known after resolution, so they are not used as features.
- **Class weights and macro F1** to handle the 11:1 class imbalance.
- **Confidence threshold.** Predictions under 0.60 are sent to manual review.
- **Simple spike method.** Rolling 8-week mean + 3 standard deviations (with a Poisson-style floor and minimum count of 10), using only past weeks. Chosen over Prophet because it is explainable.

## Spike detection

Weekly counts per product are compared with the mean of the previous 8 weeks plus 3 standard deviations. Examples flagged: Mortgage in the weeks of 2020-03-23 and 2021-03-01, and Debt collection in the week of 2021-03-08. These dates coincide with the COVID period, but the data does not prove the cause. Slow upward trends are not flagged, only sudden jumps.

![Spikes](docs/screenshots/spikes.png)

## Assistant safety

The LLM only writes SQL. The app code runs it, and only if it passes these checks:

1. Must start with `SELECT`
2. Forbidden keywords (`insert`, `update`, `delete`, `drop`, `alter`, `truncate`, `create`, `grant`, `revoke`, `copy`) and `;` are rejected
3. The complaint text column is blocked
4. Automatic `LIMIT 100` and a 5-second timeout
5. Unsafe requests return a fixed message

Tested: "Delete all complaints" and "Show the full complaint text" both returned the safe message and changed no data. YOUR_SCORE (for example "17 of 20 test questions answered correctly").

## Limitations

- Data is a **sample** from 2018 to 2021, so counts are not national volumes.
- Payday/personal loan is the weakest class (F1 about 0.45, only 113 test examples) and overlaps with credit cards and debt collection.
- Spike detection runs as a batch job. It flags past spikes, and is not scheduled live.
- The Try It page scores risk from text only, since product, issue and state are unknown for pasted text.
- The keyword filter is a safety net. A production version should use a read-only database role.

## Run locally

```bash
git clone https://github.com/Madhura-Kedar/complaints-platform.git
cd complaints-platform
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create a `.env` file (never commit it):

```
DATABASE_URL=postgresql+psycopg2://USER:PASSWORD@HOST:5432/postgres
GEMINI_API_KEY=your_key
```

Run the pipeline, then the app:

```bash
python src/prepare_data.py     # sample the CFPB file
python src/clean.py            # clean text, create labels
python src/load_to_db.py       # load into the database
python src/train_classifier.py
python src/train_risk_model.py
python src/forecast.py
python -m streamlit run app/main.py
```

Table definitions are in `sql/create_tables.sql`.

## Tech stack

Python, pandas, scikit-learn, XGBoost, SHAP, SQLAlchemy, PostgreSQL (Supabase), Streamlit, Plotly, Google Gemini API.

## Data

[CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/), public domain.
