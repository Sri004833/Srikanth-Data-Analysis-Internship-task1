import pandas as pd
import numpy as np

# -------------------------------
# Step 1: Load Dataset
# -------------------------------
df = pd.read_csv("sales_data_raw.csv")

print("Initial Dataset Shape:", df.shape)
print(df.head())

# -------------------------------
# Step 2: Data Quality Assessment
# -------------------------------

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicates
duplicates = df.duplicated().sum()
print("\nDuplicate Rows:", duplicates)

# -------------------------------
# Step 3: Data Cleaning
# -------------------------------

# Remove duplicate rows
df.drop_duplicates(inplace=True)

# Standardize Gender column
df["Gender"] = df["Gender"].replace({
    "M": "Male",
    "F": "Female"
})

# Convert date columns to datetime
df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
df["Date_of_Birth"] = pd.to_datetime(df["Date_of_Birth"], errors="coerce")

# Fill missing Quantity with median
df["Quantity"].fillna(df["Quantity"].median(), inplace=True)

# Fill missing Date_of_Birth using mean DOB (approximation)
mean_dob = df["Date_of_Birth"].dropna().mean()
df["Date_of_Birth"].fillna(mean_dob, inplace=True)

# -------------------------------
# Step 4: Feature Engineering
# -------------------------------

# Calculate Customer Age
df["Customer_Age"] = (pd.Timestamp("today") - df["Date_of_Birth"]).dt.days // 365

# Calculate Total Sales
df["Total_Sales"] = df["Quantity"] * df["Price"]

# Extract Order Month and Year
df["Order_Month"] = df["Order_Date"].dt.month
df["Order_Year"] = df["Order_Date"].dt.year

# -------------------------------
# Step 5: Final Clean Dataset
# -------------------------------
print("\nCleaned Dataset Shape:", df.shape)
print(df.head())

# Save cleaned dataset
df.to_csv("sales_data_cleaned.csv", index=False)

print("\nData cleaning completed. Cleaned dataset saved as sales_data_cleaned.csv")
