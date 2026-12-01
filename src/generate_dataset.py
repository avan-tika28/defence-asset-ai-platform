
from pathlib import Path
import json
import numpy as np
import pandas as pd

# Reproducible synthetic data
np.random.seed(42)

# Project folders
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
RAW.mkdir(parents=True, exist_ok=True)

N = 1200

# 1. EQUIPMENT DATASET
equipment_types = [
    "Generator",
    "Transport Vehicle",
    "Communication Unit",
    "Power System",
    "Support Equipment"
]

equipment = pd.DataFrame({
    "asset_id": [f"AST{i:04d}" for i in range(1, N + 1)],
    "equipment_type": np.random.choice(equipment_types, N),
    "age_years": np.random.randint(1, 21, N),
    "operating_hours": np.random.randint(100, 15001, N),
    "temperature_c": np.round(np.random.uniform(20, 90, N), 2),
    "maintenance_count": np.random.randint(0, 16, N),
    "days_since_maintenance": np.random.randint(1, 731, N),
    "failure_count": np.random.randint(0, 8, N),
    "inspection_score": np.random.randint(30, 101, N)
})

# Create a synthetic readiness label
risk_score = (
    equipment["age_years"] * 0.8
    + equipment["operating_hours"] / 1000 * 0.7
    + equipment["temperature_c"] * 0.15
    + equipment["days_since_maintenance"] * 0.025
    + equipment["failure_count"] * 4
    - equipment["inspection_score"] * 0.25
)

equipment["readiness_status"] = np.where(
    risk_score < 28, "Ready",
    np.where(risk_score < 43, "Needs_Maintenance", "Unavailable")
)

# 2. MAINTENANCE DATASET
maintenance_rows = []

for asset_id in equipment["asset_id"]:
    for _ in range(np.random.randint(1, 4)):
        maintenance_rows.append({
            "maintenance_id": f"MNT{len(maintenance_rows)+1:05d}",
            "asset_id": asset_id,
            "maintenance_type": np.random.choice(
                ["Routine", "Preventive", "Corrective"]
            ),
            "maintenance_date": (
                pd.Timestamp("2026-01-01")
                - pd.Timedelta(days=int(np.random.randint(1, 700)))
            ).strftime("%Y-%m-%d"),
            "cost_units": round(float(np.random.uniform(100, 5000)), 2),
            "duration_hours": int(np.random.randint(1, 49))
        })

maintenance = pd.DataFrame(maintenance_rows)

# 3. SPARE PARTS INVENTORY DATASET
inventory_rows = []

for asset_id in equipment["asset_id"]:
    for _ in range(np.random.randint(1, 4)):
        inventory_rows.append({
            "part_id": f"PRT{len(inventory_rows)+1:05d}",
            "asset_id": asset_id,
            "part_category": np.random.choice(
                ["Electrical", "Mechanical", "Cooling", "General"]
            ),
            "quantity_available": int(np.random.randint(0, 101)),
            "reorder_level": int(np.random.randint(5, 21)),
            "unit_cost": round(float(np.random.uniform(50, 2000)), 2)
        })

inventory = pd.DataFrame(inventory_rows)

# 4. INCIDENT DATASET
incident_rows = []

for asset_id in equipment["asset_id"]:
    for _ in range(np.random.choice([0, 1, 2], p=[0.5, 0.35, 0.15])):
        incident_rows.append({
            "incident_id": f"INC{len(incident_rows)+1:05d}",
            "asset_id": asset_id,
            "incident_category": np.random.choice(
                ["Overheating", "Electrical", "Mechanical", "Other"]
            ),
            "severity": np.random.choice(["Low", "Medium", "High"]),
            "resolved": np.random.choice(["Yes", "No"])
        })

incidents = pd.DataFrame(
    incident_rows,
    columns=[
        "incident_id", "asset_id", "incident_category",
        "severity", "resolved"
    ]
)

# Save datasets
datasets = {
    "equipment.csv": equipment,
    "maintenance.csv": maintenance,
    "inventory.csv": inventory,
    "incidents.csv": incidents
}

for filename, df in datasets.items():
    df.to_csv(RAW / filename, index=False)

# 5. DATA DICTIONARY
data_dictionary = {
    "equipment": {
        "asset_id": "Unique synthetic equipment identifier",
        "equipment_type": "Category of equipment",
        "age_years": "Age in years",
        "operating_hours": "Cumulative operating hours",
        "temperature_c": "Synthetic operating temperature in Celsius",
        "maintenance_count": "Number of maintenance activities",
        "days_since_maintenance": "Days since last maintenance",
        "failure_count": "Recorded synthetic failure count",
        "inspection_score": "Inspection score from 30 to 100",
        "readiness_status": "Synthetic target: Ready, Needs_Maintenance or Unavailable"
    },
    "maintenance": {
        "maintenance_id": "Unique maintenance record identifier",
        "asset_id": "Equipment identifier linking to equipment.csv",
        "maintenance_type": "Routine, Preventive or Corrective",
        "maintenance_date": "Synthetic maintenance date",
        "cost_units": "Synthetic maintenance cost",
        "duration_hours": "Maintenance duration in hours"
    },
    "inventory": {
        "part_id": "Unique spare part record identifier",
        "asset_id": "Equipment identifier linking to equipment.csv",
        "part_category": "Spare part category",
        "quantity_available": "Available quantity",
        "reorder_level": "Minimum stock threshold",
        "unit_cost": "Synthetic cost per item"
    },
    "incidents": {
        "incident_id": "Unique incident identifier",
        "asset_id": "Equipment identifier linking to equipment.csv",
        "incident_category": "Synthetic incident category",
        "severity": "Low, Medium or High",
        "resolved": "Whether the incident is resolved"
    }
}

with open(DATA / "data_dictionary.json", "w") as f:
    json.dump(data_dictionary, f, indent=4)

# 6. AUTOMATED DATA VALIDATION
checks = {}

for name, df in datasets.items():
    checks[name] = {
        "row_count": int(len(df)),
        "null_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "invalid_asset_links": 0
    }

    if "asset_id" in df.columns and name != "equipment.csv":
        checks[name]["invalid_asset_links"] = int(
            (~df["asset_id"].isin(equipment["asset_id"])).sum()
        )

checks["equipment.csv"]["invalid_ranges"] = int(
    (
        (equipment["age_years"] < 1)
        | (equipment["age_years"] > 20)
        | (equipment["temperature_c"] < 20)
        | (equipment["temperature_c"] > 90)
        | (~equipment["readiness_status"].isin(
            ["Ready", "Needs_Maintenance", "Unavailable"]
        ))
    ).sum()
)

with open(DATA / "validation_report.json", "w") as f:
    json.dump(checks, f, indent=4)

# 7. FINAL SUMMARY
print("\nDATASET GENERATION COMPLETED!")
print("=" * 45)

for filename, df in datasets.items():
    print(f"{filename}: {len(df)} records")

print("\nEquipment records:", len(equipment))
print("Data dictionary saved.")
print("Validation report saved.")
print("Output folder:", RAW)
print("\nAll data is synthetic and fictional.")
