
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ---------------- PROJECT PATHS ----------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "cleaned_superstore.csv"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

# ---------------- LOAD DATA ----------------

df = pd.read_csv(DATA_PATH, parse_dates=["Order Date"])

sns.set_theme(style="whitegrid")

print("\n========== RETAIL SALES EDA ==========")

# ---------------- BUSINESS SUMMARY ----------------

print("\nTotal Sales:", round(df["Sales"].sum(), 2))
print("Total Profit:", round(df["Profit"].sum(), 2))
print("Total Quantity:", df["Quantity"].sum())
print("Total Orders:", df["Order ID"].nunique())

# ---------------- MONTHLY SALES TREND ----------------

df["Year-Month"] = df["Order Date"].dt.to_period("M").astype(str)

monthly_sales = (
    df.groupby("Year-Month")["Sales"]
    .sum()
    .reset_index()
)

plt.figure(figsize=(12, 5))
sns.lineplot(
    data=monthly_sales,
    x="Year-Month",
    y="Sales",
    marker="o"
)
plt.title("Monthly Sales Trend")
plt.xlabel("Year-Month")
plt.ylabel("Total Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(REPORT_DIR / "monthly_sales.png")
plt.close()

# ---------------- CATEGORY ANALYSIS ----------------

category_sales = (
    df.groupby("Category")["Sales"]
    .sum()
    .sort_values(ascending=False)
)

plt.figure(figsize=(8, 5))
category_sales.plot(kind="bar")
plt.title("Sales by Category")
plt.xlabel("Category")
plt.ylabel("Total Sales")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(REPORT_DIR / "category_sales.png")
plt.close()

# ---------------- REGION PROFIT ANALYSIS ----------------

region_profit = (
    df.groupby("Region")["Profit"]
    .sum()
    .sort_values(ascending=False)
)

plt.figure(figsize=(8, 5))
region_profit.plot(kind="bar")
plt.title("Profit by Region")
plt.xlabel("Region")
plt.ylabel("Total Profit")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(REPORT_DIR / "region_profit.png")
plt.close()

# ---------------- TOP 10 PRODUCTS ----------------

top_products = (
    df.groupby("Product Name")["Sales"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(10, 6))
top_products.sort_values().plot(kind="barh")
plt.title("Top 10 Products by Sales")
plt.xlabel("Total Sales")
plt.ylabel("Product")
plt.tight_layout()
plt.savefig(REPORT_DIR / "top_products.png")
plt.close()

# ---------------- FINAL INSIGHTS ----------------

print("\nSales by Category:")
print(category_sales)

print("\nProfit by Region:")
print(region_profit)

print("\nTop 10 Products:")
print(top_products)

print("\nEDA Completed Successfully!")
print("Charts saved in:", REPORT_DIR)
