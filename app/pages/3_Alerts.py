import os
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

load_dotenv()
st.set_page_config(page_title="Alerts", page_icon="⚠️", layout="wide",
                   initial_sidebar_state="collapsed")
st.title("⚠️ Spike alerts")
st.caption("A week is flagged when complaints exceed the expected level "
           "(mean of the previous 8 weeks + 3 standard deviations).")


@st.cache_resource
def get_engine():
    return create_engine(os.getenv("DATABASE_URL"), pool_pre_ping=True)


@st.cache_data(ttl=3600)
def load():
    df = pd.read_sql(text("SELECT * FROM daily_counts"), get_engine())
    df["date"] = pd.to_datetime(df["date"])
    return df


df = load()
product = st.sidebar.selectbox("Product", sorted(df["product"].unique()))
g = df[df["product"] == product].sort_values("date")

fig = go.Figure()
fig.add_scatter(x=g["date"], y=g["upper_bound"], mode="lines",
                line=dict(width=0), showlegend=False)
fig.add_scatter(x=g["date"], y=g["forecast"], mode="lines", name="Expected",
                line=dict(color="#F59E0B"), fill="tonexty",
                fillcolor="rgba(245,158,11,0.2)")
fig.add_scatter(x=g["date"], y=g["actual"], mode="lines", name="Actual",
                line=dict(color="#1D4ED8", width=2))
s = g[g["is_spike"]]
fig.add_scatter(x=s["date"], y=s["actual"], mode="markers", name="Spike",
                marker=dict(color="#EF4444", size=11))
fig.update_layout(template="plotly_white", title=f"Weekly complaints: {product}",
                  legend=dict(orientation="h", y=1.1))
st.plotly_chart(fig, width="stretch")

c1, c2 = st.columns(2)
c1.metric("Spike weeks (this product)", int(g["is_spike"].sum()))
c2.metric("Spike weeks (all products)", int(df["is_spike"].sum()))

st.subheader("All alerts")
alerts = (df[df["is_spike"]].sort_values("date", ascending=False)
          .assign(excess=lambda d: (d["actual"] - d["upper_bound"]).round(1))
          [["date", "product", "actual", "forecast", "upper_bound", "excess"]])
st.dataframe(alerts.round(1), hide_index=True, width="stretch")