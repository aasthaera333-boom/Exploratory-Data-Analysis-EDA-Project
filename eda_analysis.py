"""
Exploratory Data Analysis (EDA) — Titanic Dataset
====================================================
Generates summary statistics, correlation analysis, and visualizations
that feed into the structured EDA report.

Run with: python3 eda_analysis.py
Outputs: PNG charts + printed statistics used to write eda_report.docx
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 150

# ----------------------------------------------------------------------
# 1. LOAD DATA
# ----------------------------------------------------------------------
df = pd.read_csv("titanic.csv")
print("Shape:", df.shape)
print("\nColumn types:\n", df.dtypes)

# ----------------------------------------------------------------------
# 2. STATISTICAL SUMMARY
# ----------------------------------------------------------------------
print("\n--- Numeric summary ---")
numeric_summary = df[["age", "fare", "sibsp", "parch", "pclass"]].describe().round(2)
print(numeric_summary)

print("\n--- Missing values ---")
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(1)
missing_table = pd.DataFrame({"missing_count": missing, "missing_pct": missing_pct})
print(missing_table[missing_table["missing_count"] > 0])

print("\n--- Survival rate overall ---")
overall_rate = df["survived"].mean()
print(f"{overall_rate:.1%}")

print("\n--- Survival rate by sex ---")
by_sex = df.groupby("sex")["survived"].mean().round(3)
print(by_sex)

print("\n--- Survival rate by class ---")
by_class = df.groupby("pclass")["survived"].mean().round(3)
print(by_class)

print("\n--- Survival rate by embarkation port ---")
by_port = df.groupby("embark_town")["survived"].mean().round(3)
print(by_port)

# ----------------------------------------------------------------------
# 3. CORRELATION ANALYSIS
# ----------------------------------------------------------------------
df_corr = df.copy()
df_corr["sex_num"] = df_corr["sex"].map({"male": 0, "female": 1})
corr_cols = ["survived", "pclass", "sex_num", "age", "sibsp", "parch", "fare"]
corr_matrix = df_corr[corr_cols].corr().round(2)
print("\n--- Correlation matrix ---")
print(corr_matrix)

print("\n--- Correlation with survival, sorted ---")
print(corr_matrix["survived"].drop("survived").sort_values(key=abs, ascending=False))

# ----------------------------------------------------------------------
# 4. VISUALIZATIONS
# ----------------------------------------------------------------------

# 4a. Correlation heatmap
plt.figure(figsize=(7, 6))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", center=0, fmt=".2f", square=True)
plt.title("Correlation Heatmap of Key Variables")
plt.tight_layout()
plt.savefig("eda_correlation_heatmap.png")
plt.close()

# 4b. Survival rate by sex and class (grouped bar)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.barplot(data=df, x="sex", y="survived", ax=axes[0], palette="Set2", errorbar=None)
axes[0].set_title("Survival Rate by Sex")
axes[0].set_ylabel("Survival Rate")
axes[0].set_ylim(0, 1)

sns.barplot(data=df, x="pclass", y="survived", ax=axes[1], palette="Set2", errorbar=None)
axes[1].set_title("Survival Rate by Passenger Class")
axes[1].set_ylabel("Survival Rate")
axes[1].set_xlabel("Passenger Class")
axes[1].set_ylim(0, 1)
plt.tight_layout()
plt.savefig("eda_survival_by_sex_class.png")
plt.close()

# 4c. Age distribution by survival
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="age", hue="survived", multiple="stack", bins=30,
             palette={0: "#d62728", 1: "#2ca02c"})
plt.title("Age Distribution by Survival Outcome")
plt.xlabel("Age")
plt.legend(title="Survived", labels=["Survived", "Died"])
plt.tight_layout()
plt.savefig("eda_age_distribution.png")
plt.close()

# 4d. Fare distribution by class (boxplot)
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="pclass", y="fare", palette="Set3")
plt.title("Fare Distribution by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Fare")
plt.tight_layout()
plt.savefig("eda_fare_by_class.png")
plt.close()

# 4e. Survival count by class & sex combined (faceted bar)
plt.figure(figsize=(8, 5))
sns.barplot(data=df, x="pclass", y="survived", hue="sex", palette="Set1", errorbar=None)
plt.title("Survival Rate by Class and Sex")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate")
plt.legend(title="Sex")
plt.tight_layout()
plt.savefig("eda_survival_class_sex.png")
plt.close()

# 4f. Family size feature engineering + survival relationship
df["family_size"] = df["sibsp"] + df["parch"] + 1
plt.figure(figsize=(8, 5))
family_surv = df.groupby("family_size")["survived"].mean()
sns.barplot(x=family_surv.index, y=family_surv.values, palette="viridis")
plt.title("Survival Rate by Family Size")
plt.xlabel("Family Size (including self)")
plt.ylabel("Survival Rate")
plt.tight_layout()
plt.savefig("eda_family_size.png")
plt.close()

print("\nAll charts saved.")
