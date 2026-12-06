"""
ISM2411 Capstone — Retail Store Sales Analysis
Author: Pedro Mortari
Date: December 6, 2026

Business Questions:
1. Which product category drove the most revenue, and was that consistent across all four regions?
2. Are there product categories with a disproportionately high share of returns?
3. Which region has the highest average order value, and what is driving it — more orders or higher per-order spend?

AI Disclosure: Used Claude for pandas/matplotlib syntax and debugging help.
"""

# ── 1. LOAD ───────────────────────────────
import pandas as pd
import matplotlib.pyplot as plt

# DATA ISSUES I FOUND:
# 1. Order Date has 17 blank values
# 2. Region has 134 blank values
# 3. Quantity Sold has 107 blank values
# 4. Quantity Sold has impossible value 9999 (placeholder, not real)
# 5. Unit Price is stored as text with "$" and "," (needs converting to numbers)
# 6. Some Unit Prices are negative (these are returns)
# 7. Product Category has wrong capitals and extra spaces (toys, TOYS, " Toys")
# 8. Two misspellings: "Electronix" and "furnitu re"
# 9. 40 exact duplicate rows
# 10. Order Date has mixed formats (01/14/2025, January 5 2025)
# 11. Order Date has junk values (pending, unknown, TBD, 00/00/0000)
# 12. Order Date has impossible dates (2025-13-01, 2025-02-30)

df = pd.read_csv("data/capstone_retail.csv")
print(df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())
print(df["Product Category"].value_counts())
print("Duplicates:", df.duplicated().sum())
bad = pd.to_datetime(df["Order Date"], format="%Y-%m-%d", errors="coerce").isna() & df["Order Date"].notna()
print("Bad dates:", df.loc[bad, "Order Date"].unique())

# ── 2. CLEAN ──────────────────────────────
# Standardize column names: lowercase, underscores instead of spaces
# Reason: easier and safer to type in code
df.columns = df.columns.str.lower().str.replace(" ", "_")
print(df.columns)
# Remove exact duplicate rows
# Reason: the same order entered twice would double-count revenue
df = df.drop_duplicates()
print("Rows after removing duplicates:", len(df))
# Fix category typos: remove extra spaces and fix capitals first
# Reason: "toys", "TOYS", " Toys" are the same category and must be counted together
df["product_category"] = df["product_category"].str.strip().str.title()
# Then fix the two misspellings that strip/title can't fix
df["product_category"] = df["product_category"].replace(
    {"Electronix": "Electronics", "Furnitu Re": "Furniture"}
)
print(df["product_category"].value_counts())
# Convert unit_price from text ("$1,299.00") to a number (1299.00)
# Reason: we can't calculate revenue on text
df["unit_price"] = df["unit_price"].str.replace("$", "", regex=False)
df["unit_price"] = df["unit_price"].str.replace(",", "", regex=False).astype(float)
print(df["unit_price"].describe())
# Separate returns (negative unit_price) from sales
# Reason: returns are not sales; keeping them would lower revenue totals.
# Saved separately so returns can still be analyzed later.
returns = df[df["unit_price"] < 0].copy()
df = df[df["unit_price"] >= 0]
print("Returns:", len(returns), "| Sales rows left:", len(df))
# Remove impossible quantities: 9999 is a placeholder, 0 means nothing was sold
# Reason: these are not real orders and would distort averages and revenue
df = df[(df["quantity_sold"] != 9999) & (df["quantity_sold"] != 0)]

# Fill blank quantity_sold with the median
# Reason: only ~2% of rows; median (2) is typical and isn't pulled up by big orders
df["quantity_sold"] = df["quantity_sold"].fillna(df["quantity_sold"].median())
print(df["quantity_sold"].describe())
print("Rows left:", len(df))
# Parse order_date: format="mixed" reads 2025-01-05, 01/14/2025 and "January 5 2025"
# errors="coerce" turns junk (TBD, pending, unknown, 00/00/0000) and
# impossible dates (2025-13-01, 2025-02-30) into NaT (blank)
df["order_date"] = pd.to_datetime(df["order_date"], format="mixed", errors="coerce")
print("Unusable dates:", df["order_date"].isna().sum())

# Drop rows with no usable date
# Reason: we can't place these orders in a month or quarter for time analysis
df = df.dropna(subset=["order_date"])
print("Rows left:", len(df))
# Fill blank region with "Unknown"
# Reason: these are real sales; dropping them would undercount revenue.
# Labeling them keeps the totals right without guessing a region.
df["region"] = df["region"].fillna("Unknown")
print(df["region"].value_counts())

print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────
# revenue = price x quantity; month/quarter for time patterns
df["revenue"] = df["unit_price"] * df["quantity_sold"]
df["month"] = df["order_date"].dt.month
df["quarter"] = df["order_date"].dt.quarter
print("Total revenue:", round(df["revenue"].sum(), 2))

# ── 4. DESCRIPTIVE SUMMARY ────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nRevenue by region:")
print(df.groupby("region")["revenue"].sum().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ────────────────
# Q1: Which product category drove the most revenue,
# and was that consistent across all four regions?
cat_rev = df.groupby("product_category")["revenue"].sum().sort_values(ascending=False)
print(cat_rev.round(2))
print("Share of revenue (%):")
print((cat_rev / cat_rev.sum() * 100).round(1))

# Top category in each region ("Unknown" left out since it isn't a real region)
by_region = df[df["region"] != "Unknown"].pivot_table(
    index="region", columns="product_category", values="revenue", aggfunc="sum")
print("Top category per region:")
print(by_region.idxmax(axis=1))

# Chart
cat_rev.plot(kind="bar")
plt.title("Total Revenue by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Revenue ($)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("charts/q1_revenue_by_category.png", dpi=150, bbox_inches="tight")
plt.close()
# FINDING: The product category that drove the most revenue is Electronics with a revenue of $830,518 and 41% of revenue (more than double of Furniture which was 17.1%), and it was consistent across all four regions.

# ── 6. BUSINESS QUESTION 2 ────────────────
# Q2: Are there product categories with a disproportionately
# high share of returns (negative unit_price rows)?
return_counts = returns["product_category"].value_counts()
sale_counts = df["product_category"].value_counts()
return_rate = (return_counts / (return_counts + sale_counts) * 100).round(1)
return_rate = return_rate.sort_values(ascending=False)
print("Return rate by category (%):")
print(return_rate)
print("Overall return rate (%):",
      round(len(returns) / (len(returns) + len(df)) * 100, 1))

# Chart
return_rate.plot(kind="bar")
plt.title("Return Rate by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Return Rate (% of orders)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("charts/q2_return_rate_by_category.png", dpi=150, bbox_inches="tight")
plt.close()
# FINDING: A product category with a disproportionately high share of returns is Furniture with 10.7%. The overall average is 3.0% which makes Furniture 3.6 times higher, and the next highest is Sporting Goods at 2.7%, clearly showing how Furniture is an outlier.

# ── 7. BUSINESS QUESTION 3 ────────────────
# Q3: Which region has the highest average order value (AOV),
# and what is driving it — more orders or higher per-order spend?
# ("Unknown" left out since it isn't a real region)
known = df[df["region"] != "Unknown"]
region_stats = known.groupby("region").agg(
    orders=("revenue", "count"),
    total_revenue=("revenue", "sum"),
    avg_order_value=("revenue", "mean"),
).sort_values("avg_order_value", ascending=False).round(2)
print(region_stats)
print("Overall AOV:", round(known["revenue"].mean(), 2))

# Chart
region_stats["avg_order_value"].plot(kind="bar")
plt.title("Average Order Value by Region")
plt.xlabel("Region")
plt.ylabel("Average Order Value ($)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("charts/q3_aov_by_region.png", dpi=150, bbox_inches="tight")
plt.close()
# FINDING: The region with the highest average order value is West, with $482.75. What is driving it is a higher order spend, because South has more orders (1,413) but a lower average order value of $437.46.

# ── 8. SAVE CLEAN DATA ────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")