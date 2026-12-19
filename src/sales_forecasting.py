
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "cleaned_superstore.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH, parse_dates=["Order Date"])

# Monthly sales aggregation
monthly = (
    df.groupby(pd.Grouper(key="Order Date", freq="MS"))["Sales"]
    .sum()
    .reset_index()
)

monthly.columns = ["Date", "Sales"]

# Create time-based features
monthly["Month"] = monthly["Date"].dt.month
monthly["Year"] = monthly["Date"].dt.year
monthly["Time_Index"] = np.arange(len(monthly))

# Previous month sales
monthly["Lag_1"] = monthly["Sales"].shift(1)
monthly["Lag_2"] = monthly["Sales"].shift(2)
monthly["Lag_3"] = monthly["Sales"].shift(3)

monthly = monthly.dropna().reset_index(drop=True)

FEATURES = ["Month", "Year", "Time_Index", "Lag_1", "Lag_2", "Lag_3"]

X = monthly[FEATURES]
y = monthly["Sales"]

# Chronological train-test split
split = int(len(monthly) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]
y_train = y.iloc[:split]
y_test = y.iloc[split:]

# Train Random Forest model
model = RandomForestRegressor(
    n_estimators=300,
    max_depth=5,
    random_state=42
)

model.fit(X_train, y_train)

# Model evaluation
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n===== SALES FORECAST MODEL RESULTS =====")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# Save model
joblib.dump(model, MODEL_DIR / "sales_forecast_model.pkl")

# Future 6-month forecast
history = monthly["Sales"].tolist()
last_date = monthly["Date"].max()

future_results = []

for i in range(1, 7):
    future_date = last_date + pd.DateOffset(months=i)

    row = pd.DataFrame([{
        "Month": future_date.month,
        "Year": future_date.year,
        "Time_Index": len(monthly) + i - 1,
        "Lag_1": history[-1],
        "Lag_2": history[-2],
        "Lag_3": history[-3]
    }])

    forecast = max(0, model.predict(row[FEATURES])[0])
    history.append(forecast)

    future_results.append({
        "Date": future_date,
        "Forecasted_Sales": forecast
    })

future_df = pd.DataFrame(future_results)

future_df.to_csv(
    REPORT_DIR / "sales_forecast.csv",
    index=False
)

# Plot forecast
plt.figure(figsize=(12, 5))

plt.plot(
    monthly["Date"],
    monthly["Sales"],
    label="Historical Sales",
    marker="o"
)

plt.plot(
    future_df["Date"],
    future_df["Forecasted_Sales"],
    label="Forecasted Sales",
    marker="o",
    linestyle="--"
)

plt.title("Retail Sales - 6 Month Forecast")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(REPORT_DIR / "sales_forecast.png")
plt.close()

print("\nFuture 6 Month Sales Forecast:")
print(future_df)

print("\nModel Saved Successfully!")
print("Forecast CSV and Chart Saved Successfully!")
