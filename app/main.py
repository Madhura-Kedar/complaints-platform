import os
import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Complaint Intelligence", page_icon="📊",
                   layout="wide", initial_sidebar_state="collapsed")

PALETTE = ["#1D4ED8", "#06B6D4", "#F59E0B", "#10B981", "#EF4444",
           "#8B5CF6", "#EC4899", "#64748B"]
px.defaults.template = "plotly_white" # gives white background
px.defaults.color_discrete_sequence = PALETTE # when showing categories use this colors
CHART_MARGIN = dict(l=10, r=10, t=50, b=10)

# Styling 
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1300px;}
.hero {background: linear-gradient(120deg, #0B1F4B, #1E3A8A 55%, #2563EB);
       padding: 1.6rem 2rem; border-radius: 16px; color: white; margin-bottom: 1.2rem;}
.hero h1 {margin: 0; font-size: 2rem; color: white;}
.hero p {margin: .3rem 0 0 0; opacity: .9;}
.kpi {background: white; border-radius: 14px; padding: 1rem 1.2rem;
      border: 1px solid #E2E8F0; box-shadow: 0 1px 3px rgba(0,0,0,.05); height: 100%;}
.kpi .label {color: #64748B; font-size: .8rem; text-transform: uppercase; letter-spacing: .05em;}
.kpi .value {font-size: 1.5rem; font-weight: 700; color: #0F172A; line-height: 1.3;
             word-wrap: break-word;}
.kpi .sub {font-size: .8rem; color: #64748B;}
.up {color: #EF4444;} .down {color: #10B981;}
div[data-testid="stTabs"] button {font-weight: 600;}
@media (max-width: 768px) {
  .block-container {padding: 1rem 0.8rem !important;}
  .hero {padding: 1rem 1.1rem; border-radius: 12px;}
  .hero h1 {font-size: 1.3rem;}
  .hero p {font-size: .85rem;}
  .kpi {padding: .7rem .9rem; margin-bottom: .6rem;}
  .kpi .value {font-size: 1.15rem;}
  div[data-testid="stTabs"] button {padding: .4rem .5rem; font-size: .85rem;}
  div[data-testid="stHorizontalBlock"] {flex-wrap: wrap; gap: .5rem;}
  div[data-testid="stColumn"] {min-width: 45% !important;}
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>📊 Customer Complaint Intelligence Platform</h1>
  <p>Monitor complaint volume, products, companies and monetary relief outcomes.</p>
</div>
""", unsafe_allow_html=True)


def kpi(col, label, value, sub=""):
    col.markdown(
        f'<div class="kpi"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="sub">{sub}</div></div>',
        unsafe_allow_html=True)


# ---------- Data ----------
@st.cache_resource
def get_engine():
    return create_engine(os.getenv("DATABASE_URL"), pool_pre_ping=True)


@st.cache_data(ttl=3600)
def load_data():
    q = """SELECT complaint_id, date_received, product, company, state,
                  submitted_via, company_response, timely_response, got_relief
           FROM complaints"""
    df = pd.read_sql(text(q), get_engine())
    df["date_received"] = pd.to_datetime(df["date_received"])
    return df


df = load_data()

# ---------- Sidebar ----------
st.sidebar.markdown("## 🔎 Filters")
min_d, max_d = df["date_received"].min().date(), df["date_received"].max().date()
date_range = st.sidebar.date_input("Date range", (min_d, max_d),
                                   min_value=min_d, max_value=max_d)
products = st.sidebar.multiselect("Product", sorted(df["product"].dropna().unique()))
companies = st.sidebar.multiselect("Company", sorted(df["company"].dropna().unique()))
states = st.sidebar.multiselect("State", sorted(df["state"].dropna().unique()))
st.sidebar.caption("Sample of CFPB complaints, May 2018 to Apr 2021. "
                   "Counts are not national totals.")

# filtering in sidebar
f = df.copy()
if len(date_range) == 2:
    f = f[(f["date_received"] >= pd.Timestamp(date_range[0])) &
          (f["date_received"] <= pd.Timestamp(date_range[1]))]
if products:
    f = f[f["product"].isin(products)]
if companies:
    f = f[f["company"].isin(companies)]
if states:
    f = f[f["state"].isin(states)]

if f.empty:
    st.warning("No complaints match these filters.")
    st.stop()

# ---------- KPI cards ----------
monthly = (f.set_index("date_received").resample("MS").size()
           .reset_index(name="complaints"))
if len(monthly) >= 2 and monthly["complaints"].iloc[-2] > 0:
    chg = monthly["complaints"].iloc[-1] / monthly["complaints"].iloc[-2] - 1
    cls = "up" if chg > 0 else "down"
    sub = f'<span class="{cls}">{chg:+.1%}</span> vs previous month'
else:
    sub = "&nbsp;"

top_product = f["product"].value_counts()
top_company = f["company"].value_counts()

k1, k2, k3, k4 = st.columns(4)
kpi(k1, "Total complaints", f"{len(f):,}", sub)
kpi(k2, "Top product", top_product.idxmax(),
    f"{top_product.max() / len(f):.0%} of complaints")
kpi(k3, "Top company", top_company.idxmax().title(),
    f"{top_company.max():,} complaints")
kpi(k4, "Monetary relief rate", f"{f['got_relief'].mean():.1%}",
    f"{int(f['got_relief'].sum()):,} complaints")

st.write("")

# ---------- Tabs ----------
tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Companies", "Geography", "Data"])

with tab1:
    monthly["3-month avg"] = monthly["complaints"].rolling(3, min_periods=1).mean()
    fig = px.area(monthly, x="date_received", y="complaints",
                  title="Complaints per month")
    fig.add_scatter(x=monthly["date_received"], y=monthly["3-month avg"],
                    mode="lines", name="3-month avg",
                    line=dict(color="#F59E0B", width=3))
    fig.update_layout(legend=dict(orientation="h", y=1.15), xaxis_title=None,
                      height=340, margin=CHART_MARGIN)
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    by_product = f["product"].value_counts().reset_index()
    by_product.columns = ["product", "complaints"]
    donut = px.pie(by_product, names="product", values="complaints", hole=0.55,
                   title="Share by product")
    donut.update_layout(legend=dict(orientation="h", y=-0.2, font=dict(size=10)),
                        height=420, margin=CHART_MARGIN)
    c1.plotly_chart(donut, width="stretch")

    relief = (f.groupby("product")["got_relief"].mean().sort_values()
              .reset_index())
    bar = px.bar(relief, x="got_relief", y="product", orientation="h",
                 title="Monetary relief rate by product",
                 labels={"got_relief": "Relief rate", "product": ""})
    bar.update_xaxes(tickformat=".0%")
    bar.update_layout(height=420, margin=CHART_MARGIN)
    c2.plotly_chart(bar, width="stretch")

with tab2:
    top_co = f["company"].value_counts().head(10).reset_index()
    top_co.columns = ["company", "complaints"]
    fig = px.bar(top_co, x="complaints", y="company", orientation="h",
                 title="Top 10 companies by complaints",
                 labels={"company": ""})
    fig.update_layout(yaxis={"categoryorder": "total ascending"},
                      height=400, margin=CHART_MARGIN)
    st.plotly_chart(fig, width="stretch")

    st.subheader("Company scorecard")
    tbl = (f.groupby("company")
           .agg(complaints=("complaint_id", "count"),
                relief_rate=("got_relief", "mean"))
           .query("complaints >= 30")
           .sort_values("complaints", ascending=False)
           .head(25).reset_index())
    if tbl.empty:
        st.info("No company has 30 or more complaints for the current filters.")
    else:
        st.dataframe(
            tbl, hide_index=True, width="stretch", height=420,
            column_config={
                "company": "Company",
                "complaints": st.column_config.ProgressColumn(
                    "Complaints", min_value=0,
                    max_value=int(tbl["complaints"].max()),
                    format="%d"),
                "relief_rate": st.column_config.NumberColumn(
                    "Relief rate", format="percent"),
            })
        st.caption("Only companies with at least 30 complaints are shown.")

with tab3:
    by_state = f[f["state"] != "Unknown"]["state"].value_counts().reset_index()
    by_state.columns = ["state", "complaints"]
    m1, m2 = st.columns([2, 1])
    map_fig = px.choropleth(by_state, locations="state", locationmode="USA-states",
                            color="complaints", scope="usa",
                            color_continuous_scale="Blues",
                            title="Complaints by state")
    map_fig.update_layout(height=380, margin=CHART_MARGIN)
    m1.plotly_chart(map_fig, width="stretch")
    top_states = by_state.head(10)
    m2.plotly_chart(
        px.bar(top_states, x="complaints", y="state", orientation="h",
               title="Top 10 states", labels={"state": ""})
        .update_layout(yaxis={"categoryorder": "total ascending"},
                       height=380, margin=CHART_MARGIN),
        width="stretch")

with tab4:
    st.dataframe(f.sort_values("date_received", ascending=False).head(500),
                 hide_index=True, width="stretch", height=450)
    st.download_button("Download filtered data (CSV)",
                       f.to_csv(index=False).encode("utf-8"),
                       "complaints_filtered.csv", "text/csv")