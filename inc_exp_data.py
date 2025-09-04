import pandas as pd
import numpy as np
from scipy import stats

# Load dataset
df = pd.read_csv("Inc_Exp_Data.csv")

# -----------------------------
# 1. Income & Expenditure
# -----------------------------

# Mean, Median, Mode of Income
income_mean = df["Mthly_HH_Income"].mean()
income_median = df["Mthly_HH_Income"].median()
income_mode = df["Mthly_HH_Income"].mode()[0]

# Mean vs Median of Expense
expense_mean = df["Mthly_HH_Expense"].mean()
expense_median = df["Mthly_HH_Expense"].median()

# Range of Income
income_range = df["Mthly_HH_Income"].max() - df["Mthly_HH_Income"].min()

# Highest Income-to-Expense Ratio
df["Income_Expense_Ratio"] = df["Mthly_HH_Income"] / df["Mthly_HH_Expense"]
highest_ratio_household = df.loc[df["Income_Expense_Ratio"].idxmax()]

# -----------------------------
# 2. Family Structure
# -----------------------------

# Average number of family members
avg_family_members = df["No_of_Fly_Members"].mean()

# Standard deviation of family size
std_family_members = df["No_of_Fly_Members"].std()

# Dependency ratio = Non-earning / Total members
df["Dependency_Ratio"] = (df["No_of_Fly_Members"] - df["No_of_Earning_Members"]) / df["No_of_Fly_Members"]
highest_dependency = df.loc[df["Dependency_Ratio"].idxmax()]

# -----------------------------
# 3. Housing & EMI
# -----------------------------

# Average EMI or Rent % of Income
avg_emi_pct = (df["Emi_or_Rent_Amt"] / df["Mthly_HH_Income"]).mean() * 100

# Households with EMI > 40% of Income
emi_above_40 = df[df["Emi_or_Rent_Amt"] > 0.4 * df["Mthly_HH_Income"]]

# Lowest Disposable Income (Income - Expense - EMI)
df["Disposable_Income"] = df["Mthly_HH_Income"] - df["Mthly_HH_Expense"] - df["Emi_or_Rent_Amt"]
lowest_disposable = df.loc[df["Disposable_Income"].idxmin()]

# -----------------------------
# 4. Annual Income & Qualification
# -----------------------------

# Check consistency of Annual Income
df["Expected_Annual"] = df["Mthly_HH_Income"] * 12
df["Annual_Discrepancy"] = df["Annual_HH_Income"] - df["Expected_Annual"]
discrepancies = df[df["Annual_Discrepancy"] != 0]

# Group by Qualification - Avg Monthly Income
income_by_qualification = df.groupby("Highest_Qualified_Member")["Mthly_HH_Income"].agg(["mean", "median"])

# -----------------------------
# 5. Outliers & Correlation
# -----------------------------

# Outliers in Income using Z-score
z_scores = np.abs(stats.zscore(df["Mthly_HH_Income"]))
outliers = df[z_scores > 3]

# Correlation between Income and Expense
corr_income_expense = df["Mthly_HH_Income"].corr(df["Mthly_HH_Expense"])

# Correlation between No_of_Earning_Members and Income
corr_earning_income = df["No_of_Earning_Members"].corr(df["Mthly_HH_Income"])

# -----------------------------
# Display Results
# -----------------------------
print("\n--- Income & Expenditure ---")
print("Income → Mean:", income_mean, " Median:", income_median, " Mode:", income_mode)
print("Expense → Mean:", expense_mean, " Median:", expense_median)
print("Income Range:", income_range)
print("Household with Highest Income-to-Expense Ratio:\n", highest_ratio_household)

print("\n--- Family Structure ---")
print("Average Family Members:", avg_family_members)
print("Std Dev of Family Members:", std_family_members)
print("Household with Highest Dependency Ratio:\n", highest_dependency)

print("\n--- Housing & EMI ---")
print("Average EMI% of Income:", avg_emi_pct)
print("Households where EMI > 40% Income:\n", emi_above_40)
print("Household with Lowest Disposable Income:\n", lowest_disposable)

print("\n--- Annual Income & Qualification ---")
print("Discrepancies in Annual Income:\n", discrepancies)
print("Income by Qualification:\n", income_by_qualification)

print("\n--- Outliers & Correlation ---")
print("Outliers in Income:\n", outliers)
print("Correlation (Income vs Expense):", corr_income_expense)
print("Correlation (Earning Members vs Income):", corr_earning_income)
