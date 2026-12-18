import os
import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

load_dotenv()
st.set_page_config(page_title="High Risk Complaints", page_icon="🚨", layout="wide",
                   initial_sidebar_state="collapsed")
st.title("🚨 High risk complaints")
st.caption("Complaints most likely to end in monetary relief. Handle these first.")


@st.cache_resource
def get_engine():
    return create_engine(os.getenv("DATABASE_URL"), pool_pre_ping=True)


@st.cache_data(ttl=3600)
def load():
    q = """
        SELECT c.complaint_id, c.date_received, c.product, c.company, c.state,
               c.issue, c.narrative, c.got_relief,
               p.predicted_category, p.confidence, p.risk_score, p.needs_review
        FROM complaints c JOIN predictions p USING (complaint_id)
    """
    df = pd.read_sql(text(q), get_engine())
    df["date_received"] = pd.to_datetime(df["date_received"])
    return df


df = load()

st.sidebar.header("Filters")
products = st.sidebar.multiselect("Product", sorted(df["product"].unique()))
min_risk = st.sidebar.slider("Minimum risk score", 0.0, 1.0, 0.5, 0.05)
review_only = st.sidebar.checkbox("Only 'needs manual review'")

f = df[df["risk_score"] >= min_risk]
if products:
    f = f[f["product"].isin(products)]
if review_only:
    f = f[f["needs_review"]]

k1, k2, k3 = st.columns(3)
k1.metric("Complaints shown", f"{len(f):,}")
k2.metric("Avg risk score", f"{f['risk_score'].mean():.2f}" if len(f) else "-")
k3.metric("Actual relief rate in this group",
          f"{f['got_relief'].mean():.1%}" if len(f) else "-",
          help=f"Overall rate is {df['got_relief'].mean():.1%}")

if f.empty:
    st.warning("No complaints match these filters.")
    st.stop()

c1, c2 = st.columns([1, 2])
c1.plotly_chart(px.histogram(df, x="risk_score", nbins=40,
                             title="Risk score distribution"),
                width="stretch")

f = f.sort_values("risk_score", ascending=False).copy()
f["narrative"] = f["narrative"].str.slice(0, 220) + "..."
c2.subheader("Top complaints by risk")
c2.dataframe(
    f[["risk_score", "product", "company", "issue", "predicted_category",
       "confidence", "narrative"]].head(200),
    hide_index=True, width="stretch", height=420,
    column_config={
        "risk_score": st.column_config.ProgressColumn(
            "Risk", min_value=0, max_value=1, format="%.2f"),
        "confidence": st.column_config.NumberColumn("Routing confidence", format="%.2f"),
        "predicted_category": "Routed to",
    })