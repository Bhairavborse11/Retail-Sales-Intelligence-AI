
import pandas as pd
from pathlib import Path

# Project path
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Find dataset
files = (
    list(DATA_DIR.glob("*.csv"))
    + list(DATA_DIR.glob("*.xlsx"))
    + list(DATA_DIR.glob("*.xls"))
)

if not files:
    raise FileNotFoundError(
        "Dataset not found! Please check the data folder."
    )

file_path = files[0]
print("Dataset:", file_path.name)

# Load dataset
if file_path.suffix == ".csv":
    df = pd.read_csv(file_path)
else:
    df = pd.read_excel(file_path)

# Data inspection
print("\nDataset Loaded Successfully!")
print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nData Information:")
df.info()

# ---------------- DATA CLEANING ----------------

# Remove duplicate records
df = df.drop_duplicates()

# Convert date columns
df["Order Date"] = pd.to_datetime(df["Order Date"])
df["Ship Date"] = pd.to_datetime(df["Ship Date"])

# Keep Postal Code as text
df["Postal Code"] = df["Postal Code"].astype(str)

# Create useful date features
df["Order Year"] = df["Order Date"].dt.year
df["Order Month"] = df["Order Date"].dt.month
df["Order Month Name"] = df["Order Date"].dt.month_name()

# Save cleaned dataset
output_path = DATA_DIR / "cleaned_superstore.csv"

df.to_csv(output_path, index=False)

print("\nData Cleaning Completed Successfully!")
print("Cleaned Dataset Saved:", output_path)
print("Final Dataset Shape:", df.shape)
