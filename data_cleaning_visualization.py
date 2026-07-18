"""
Data Cleaning & Visualization Project
======================================
Goal: Clean a raw retail sales dataset (handle missing values, duplicates,
outliers) and visualize key insights using Pandas, Matplotlib, and Seaborn.

Author: [Your Name]
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

# ---------------------------------------------------------
# 1. LOAD RAW DATA
# ---------------------------------------------------------
df = pd.read_csv("raw_sales_data.csv", parse_dates=["Date"])

print("Initial shape:", df.shape)
print("\nMissing values per column:\n", df.isna().sum())
print("\nDuplicate rows:", df.duplicated(subset=["OrderID"]).sum() +
      df.drop(columns=["OrderID"]).duplicated().sum())

# ---------------------------------------------------------
# 2. HANDLE DUPLICATES
# ---------------------------------------------------------
before = len(df)
df = df.drop_duplicates()
print(f"\nRemoved {before - len(df)} exact duplicate rows.")

# ---------------------------------------------------------
# 3. HANDLE MISSING VALUES
# ---------------------------------------------------------
# Numeric columns -> fill with median (robust to outliers)
for col in ["Quantity", "UnitPrice", "CustomerAge"]:
    median_val = df[col].median()
    df[col] = df[col].fillna(median_val)

# Categorical column -> fill with mode
df["Region"] = df["Region"].fillna(df["Region"].mode()[0])

# Recompute Sales wherever it was missing or inconsistent
df["Sales"] = df["Quantity"] * df["UnitPrice"]

print("\nMissing values after cleaning:\n", df.isna().sum())

# ---------------------------------------------------------
# 4. HANDLE OUTLIERS (IQR method)
# ---------------------------------------------------------
def remove_outliers_iqr(frame, col):
    q1, q3 = frame[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return frame[(frame[col] >= lower) & (frame[col] <= upper)]

before = len(df)
df = remove_outliers_iqr(df, "UnitPrice")
df = df[(df["CustomerAge"] >= 15) & (df["CustomerAge"] <= 90)]  # sanity bounds
print(f"\nRemoved {before - len(df)} outlier rows (UnitPrice / CustomerAge).")

df["Sales"] = df["Quantity"] * df["UnitPrice"]
df["Quantity"] = df["Quantity"].astype(int)

print("\nFinal cleaned shape:", df.shape)

# Save cleaned dataset
df.to_csv("cleaned_sales_data.csv", index=False)

# ---------------------------------------------------------
# 5. EXPLORATORY VISUALIZATIONS
# ---------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
fig.suptitle("Sales Data — Key Insights", fontsize=16, fontweight="bold")

# 5a. Total sales by product
sales_by_product = df.groupby("Product")["Sales"].sum().sort_values(ascending=False)
sns.barplot(x=sales_by_product.values, y=sales_by_product.index, ax=axes[0, 0], palette="viridis")
axes[0, 0].set_title("Total Sales by Product")
axes[0, 0].set_xlabel("Sales ($)")
axes[0, 0].set_ylabel("")

# 5b. Sales distribution by region
sns.boxplot(data=df, x="Region", y="Sales", ax=axes[0, 1], palette="Set2")
axes[0, 1].set_title("Sales Distribution by Region")

# 5c. Customer age distribution
sns.histplot(df["CustomerAge"], bins=15, kde=True, ax=axes[1, 0], color="teal")
axes[1, 0].set_title("Customer Age Distribution")

# 5d. Daily sales trend
daily_sales = df.groupby(df["Date"].dt.date)["Sales"].sum()
axes[1, 1].plot(daily_sales.index, daily_sales.values, color="darkorange", linewidth=1)
axes[1, 1].set_title("Daily Sales Trend")
axes[1, 1].tick_params(axis='x', rotation=45)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("dashboard_overview.png", bbox_inches="tight")
plt.close()

# Correlation heatmap
plt.figure(figsize=(6, 5))
corr = df[["Quantity", "UnitPrice", "CustomerAge", "Sales"]].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", bbox_inches="tight")
plt.close()

print("\nSaved: cleaned_sales_data.csv, dashboard_overview.png, correlation_heatmap.png")
