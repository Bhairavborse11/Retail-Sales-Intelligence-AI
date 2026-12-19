import plotly.express as px
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Retail Sales Intelligence AI",
    page_icon="📊",
    layout="wide"
)
# ---------------- PROFESSIONAL DARK THEME ----------------
st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #0f172a, #111827);
    color: #f8fafc;
}

[data-testid="stSidebar"] {
    background-color: #172033;
}

h1, h2, h3, p, label {
    color: #f8fafc !important;
}

[data-testid="stMetric"] {
    background: linear-gradient(135deg, #1e293b, #334155);
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #475569;
    box-shadow: 0 4px 15px rgba(0,0,0,0.25);
}

[data-testid="stMetricLabel"] {
    color: #cbd5e1 !important;
}

[data-testid="stMetricValue"] {
    color: #38bdf8 !important;
    font-weight: bold;
}

[data-testid="stDataFrame"] {
    border: 1px solid #475569;
    border-radius: 12px;
}

hr {
    border-color: #475569;
}

</style>
""", unsafe_allow_html=True)
# ---------------- FILE PATHS ----------------
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "cleaned_superstore.csv"
FORECAST_PATH = BASE_DIR / "reports" / "sales_forecast.csv"

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, parse_dates=["Order Date"])

@st.cache_data
def load_forecast():
    if FORECAST_PATH.exists():
        return pd.read_csv(FORECAST_PATH)
    return pd.DataFrame()

if not DATA_PATH.exists():
    st.error("Cleaned dataset not found. Please run data_cleaning.py first.")
    st.stop()

df = load_data()
forecast_df = load_forecast()

# ---------------- TITLE ----------------
st.title("📊 Retail Sales Intelligence AI")
st.markdown("### Advanced Data Science & Business Analytics Dashboard")
st.divider()

# ---------------- SIDEBAR FILTERS ----------------
st.sidebar.title("🔍 Dashboard Filters")

regions = ["All"] + sorted(df["Region"].dropna().unique().tolist())
categories = ["All"] + sorted(df["Category"].dropna().unique().tolist())

selected_region = st.sidebar.selectbox("Select Region", regions)
selected_category = st.sidebar.selectbox("Select Category", categories)
# ---------------- DATE FILTER ----------------
st.sidebar.subheader("📅 Date Range Filter")

min_date = df["Order Date"].min().date()
max_date = df["Order Date"].max().date()

selected_dates = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)
filtered_df = df.copy()

if selected_region != "All":
    filtered_df = filtered_df[filtered_df["Region"] == selected_region]

if selected_category != "All":
    filtered_df = filtered_df[filtered_df["Category"] == selected_category]
if len(selected_dates) == 2:
    start_date, end_date = selected_dates

    filtered_df = filtered_df[
        (filtered_df["Order Date"].dt.date >= start_date) &
        (filtered_df["Order Date"].dt.date <= end_date)
    ]
# ---------------- KPI CARDS ----------------
total_sales = filtered_df["Sales"].sum()
total_profit = filtered_df["Profit"].sum()
total_quantity = filtered_df["Quantity"].sum()
total_orders = filtered_df["Order ID"].nunique()

col1, col2, col3, col4 = st.columns(4)

col1.metric("💰 Total Sales", f"${total_sales:,.2f}")
col2.metric("📈 Total Profit", f"${total_profit:,.2f}")
col3.metric("📦 Total Quantity", f"{total_quantity:,}")
col4.metric("🧾 Total Orders", f"{total_orders:,}")

st.divider()

# ---------------- INTERACTIVE MONTHLY SALES ----------------
st.subheader("📅 Monthly Sales Trend")

monthly_sales = (
    filtered_df.groupby(pd.Grouper(key="Order Date", freq="MS"))["Sales"]
    .sum()
    .reset_index()
)

fig1 = px.line(
    monthly_sales,
    x="Order Date",
    y="Sales",
    title="Monthly Sales Performance",
    markers=True,
    template="plotly_dark"
)
# ---------------- CHART DESIGN ----------------
def professional_chart(fig):
    fig.update_layout(
        template="plotly_dark",
        font=dict(color="#FFFFFF", size=13),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title_font=dict(color="#FFFFFF", size=20),
        legend_font=dict(color="#FFFFFF")
    )

    fig.update_xaxes(
        title_font=dict(color="#FFFFFF"),
        tickfont=dict(color="#FFFFFF"),
        gridcolor="#334155"
    )

    fig.update_yaxes(
        title_font=dict(color="#FFFFFF"),
        tickfont=dict(color="#FFFFFF"),
        gridcolor="#334155"
    )

    return fig
fig1.update_traces(line=dict(color="#38bdf8", width=3))
fig1.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
fig1 = professional_chart(fig1)
st.plotly_chart(fig1, use_container_width=True)


# ---------------- CATEGORY SALES ----------------
st.subheader("🛒 Category-wise Sales")

category_sales = (
    filtered_df.groupby("Category")["Sales"]
    .sum()
    .reset_index()
)

fig2 = px.bar(
    category_sales,
    x="Category",
    y="Sales",
    color="Category",
    title="Sales by Category",
    template="plotly_dark"
)

fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
fig2 = professional_chart(fig2)
st.plotly_chart(fig2, use_container_width=True)


# ---------------- REGION PROFIT ----------------
st.subheader("🌍 Region-wise Profit")

region_profit = (
    filtered_df.groupby("Region")["Profit"]
    .sum()
    .reset_index()
)

fig3 = px.bar(
    region_profit,
    x="Region",
    y="Profit",
    color="Region",
    title="Profit by Region",
    template="plotly_dark"
)

fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
fig3 = professional_chart(fig3)
st.plotly_chart(fig3, use_container_width=True)


# ---------------- TOP PRODUCTS ----------------
st.subheader("🏆 Top 10 Products")

top_products = (
    filtered_df.groupby("Product Name")["Sales"]
    .sum()
    .reset_index()
    .sort_values("Sales", ascending=False)
    .head(10)
)

fig4 = px.bar(
    top_products,
    x="Sales",
    y="Product Name",
    orientation="h",
    title="Top 10 Products by Sales",
    template="plotly_dark"
)

fig4.update_layout(
    yaxis={"categoryorder": "total ascending"},
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)"
)
fig4 = professional_chart(fig4)
st.plotly_chart(fig4, use_container_width=True)


# ---------------- SALES FORECAST ----------------
st.subheader("🤖 Future Sales Forecast")

if not forecast_df.empty:
    forecast_df["Date"] = pd.to_datetime(forecast_df["Date"])

    fig5 = px.line(
        forecast_df,
        x="Date",
        y="Forecasted_Sales",
        markers=True,
        title="Next 6 Months Sales Forecast",
        template="plotly_dark"
    )

    fig5.update_traces(line=dict(color="#a78bfa", width=3))
    fig5.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    fig5 = professional_chart(fig5)
    st.plotly_chart(fig5, use_container_width=True)
else:
    st.warning("Forecast data not found. Run sales_forecasting.py first.")
# ---------------- DOWNLOAD REPORT ----------------
st.subheader("📥 Download Sales Report")

csv_data = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="⬇️ Download Filtered Sales CSV",
    data=csv_data,
    file_name="retail_sales_report.csv",
    mime="text/csv"
)
# ---------------- DATA TABLE ----------------
st.divider()
st.subheader("📋 Retail Sales Dataset")

st.dataframe(filtered_df, use_container_width=True)

# ---------------- FOOTER ----------------
st.divider()
st.caption("Retail Sales Intelligence AI | Data Science & Machine Learning Project")