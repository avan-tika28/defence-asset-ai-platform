
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"

REPORTS.mkdir(exist_ok=True)

df = pd.read_csv(RAW / "equipment.csv")

sns.set_theme(style="whitegrid")

print("Starting Exploratory Data Analysis...")

# Chart 1: Equipment type distribution
plt.figure(figsize=(9, 5))
sns.countplot(data=df, x="equipment_type")
plt.title("Distribution of Equipment Types")
plt.xlabel("Equipment Type")
plt.ylabel("Number of Equipment Records")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(REPORTS / "chart_1_equipment_types.png")
plt.close()

# Chart 2: Readiness status distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="readiness_status")
plt.title("Equipment Readiness Status")
plt.xlabel("Readiness Status")
plt.ylabel("Number of Equipment Records")
plt.tight_layout()
plt.savefig(REPORTS / "chart_2_readiness_status.png")
plt.close()

# Chart 3: Equipment age distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="age_years", bins=15, kde=True)
plt.title("Distribution of Equipment Age")
plt.xlabel("Equipment Age (Years)")
plt.ylabel("Number of Equipment Records")
plt.tight_layout()
plt.savefig(REPORTS / "chart_3_equipment_age.png")
plt.close()

# Chart 4: Operating hours vs inspection score
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="operating_hours",
    y="inspection_score",
    hue="readiness_status"
)
plt.title("Operating Hours vs Inspection Score")
plt.xlabel("Operating Hours (Hours)")
plt.ylabel("Inspection Score (Points)")
plt.legend(title="Readiness Status")
plt.tight_layout()
plt.savefig(REPORTS / "chart_4_operating_inspection.png")
plt.close()

# Chart 5: Temperature distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="temperature_c", bins=20, kde=True)
plt.title("Equipment Temperature Distribution")
plt.xlabel("Temperature (°C)")
plt.ylabel("Number of Equipment Records")
plt.tight_layout()
plt.savefig(REPORTS / "chart_5_temperature.png")
plt.close()

# Chart 6: Correlation heatmap
numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(10, 7))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Equipment Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(REPORTS / "chart_6_correlation.png")
plt.close()

# Written operational insights
insights = []

insights.append(
    "Chart 1: Shows the distribution of equipment categories. "
    "It helps identify which categories have more records."
)

insights.append(
    "Chart 2: Shows how equipment is distributed across readiness "
    "statuses. It helps understand overall synthetic readiness."
)

insights.append(
    "Chart 3: Shows equipment age distribution and helps identify "
    "the most common age ranges."
)

insights.append(
    "Chart 4: Compares operating hours and inspection scores. "
    "It helps explore possible relationships with readiness."
)

insights.append(
    "Chart 5: Shows the distribution of operating temperatures "
    "and helps identify common temperature ranges."
)

insights.append(
    "Chart 6: Displays correlations between numerical features. "
    "Correlation does not prove causation."
)

with open(REPORTS / "eda_insights.txt", "w") as f:
    f.write("\n\n".join(insights))

print("\nEDA COMPLETED SUCCESSFULLY!")
print("Six charts saved in reports folder.")
print("Written insights saved.")
print("Output:", REPORTS)
