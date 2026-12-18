import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import shap
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Try it", page_icon="🧪", layout="wide",
                   initial_sidebar_state="collapsed")
st.title("🧪 Try it: paste a complaint")


@st.cache_resource
def load_models():
    clf = joblib.load("models/classifier.joblib")
    risk = joblib.load("models/risk_model.joblib")
    return clf, risk


clf, risk = load_models()

EXAMPLES = {
    "Payment deducted": "Money was deducted from my account but the payment failed. "
                        "I contacted the bank three times and nobody has refunded me.",
    "Debt collector": "A collection agency keeps calling me about a debt that is not mine. "
                      "I never received any written notice.",
    "Unauthorized charge": "There is an unauthorized charge on my credit card that I did not make. "
                           "The bank charged me a fee on top of it.",
}
choice = st.selectbox("Load an example (optional)", ["-"] + list(EXAMPLES))
text = st.text_area("Complaint text", EXAMPLES.get(choice, ""), height=160)

if st.button("Analyse", type="primary") and text.strip():
    # ---- Routing ----
    Xc = clf["tfidf"].transform([text])
    proba = clf["model"].predict_proba(Xc)[0]
    classes = clf["model"].classes_
    top = proba.argmax()

    # ---- Risk: text only; categorical features left blank (unknown) ----
    r_tfidf = risk["tfidf"].transform([text])
    blank = pd.DataFrame([{c: "Unknown" for c in risk["cat_cols"]}])
    r_cat = risk["ohe"].transform(blank)
    Xr = sp.hstack([r_tfidf, r_cat]).tocsr()
    score = float(risk["model"].predict_proba(Xr)[0, 1])

    c1, c2, c3 = st.columns(3)
    c1.metric("Routed to", classes[top])
    c2.metric("Routing confidence", f"{proba[top]:.0%}")
    c3.metric("Risk score", f"{score:.2f}")

    if proba[top] < 0.60:
        st.warning("Low confidence: this complaint would go to manual review.")
    if score >= 0.5:
        st.error("High risk: handle first.")
    elif score >= 0.25:
        st.info("Medium risk.")
    else:
        st.success("Low risk.")

    left, right = st.columns(2)
    prob_df = pd.DataFrame({"category": classes, "probability": proba}) \
        .sort_values("probability")
    import plotly.express as px
    left.plotly_chart(px.bar(prob_df, x="probability", y="category",
                             orientation="h", title="Category probabilities"),
                      width="stretch")

    # ---- Why this risk score? (works for the Logistic Regression model) ----
    with right:
        st.subheader("Why this risk score?")
        if risk["name"] == "LogReg":
            coef = risk["model"].coef_[0]
            names = np.array(risk["feature_names"])
            contrib = Xr.multiply(coef).toarray()[0]
            idx = np.argsort(-np.abs(contrib))[:12]
            shown = pd.DataFrame({"feature": names[idx], "impact": contrib[idx]}) \
                .sort_values("impact")
            shown["direction"] = np.where(shown["impact"] > 0, "raises risk", "lowers risk")
            fig = px.bar(shown, x="impact", y="feature", orientation="h",
                         color="direction",
                         color_discrete_map={"raises risk": "#EF4444",
                                             "lowers risk": "#10B981"})
            st.plotly_chart(fig, width="stretch")
            st.caption("Each bar is a word's push on the risk score "
                       "(coefficient x TF-IDF value). For a linear model this "
                       "equals its SHAP value up to a constant baseline.")
        else:
            expl = shap.TreeExplainer(risk["model"])
            sv = expl.shap_values(Xr)
            idx = np.argsort(-np.abs(sv[0]))[:12]
            st.bar_chart(pd.Series(sv[0][idx],
                                   index=np.array(risk["feature_names"])[idx]))

st.divider()
st.caption("Risk here uses the text only, since product, issue and state are unknown. "
           "Scores in the High Risk page also use those fields, so they differ slightly.")