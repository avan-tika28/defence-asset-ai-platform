
from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

PROCESSED.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

equipment = pd.read_csv(RAW / "equipment.csv")
maintenance = pd.read_csv(RAW / "maintenance.csv")
inventory = pd.read_csv(RAW / "inventory.csv")
incidents = pd.read_csv(RAW / "incidents.csv")

print("All four datasets loaded successfully.")

# --------------------------------------------------
# 3. DATA VALIDATION
# --------------------------------------------------

valid_equipment_types = [
    "Generator",
    "Transport Vehicle",
    "Communication Unit",
    "Power System",
    "Support Equipment"
]

valid_statuses = [
    "Ready",
    "Needs_Maintenance",
    "Unavailable"
]

validation = {}

for name, df in {
    "equipment": equipment,
    "maintenance": maintenance,
    "inventory": inventory,
    "incidents": incidents
}.items():

    validation[name] = {
        "records": int(len(df)),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum())
    }

# Equipment-specific checks
validation["equipment"]["duplicate_asset_ids"] = int(
    equipment["asset_id"].duplicated().sum()
)

validation["equipment"]["invalid_equipment_types"] = int(
    (~equipment["equipment_type"].isin(valid_equipment_types)).sum()
)

validation["equipment"]["invalid_statuses"] = int(
    (~equipment["readiness_status"].isin(valid_statuses)).sum()
)

validation["equipment"]["invalid_ranges"] = int((
    (equipment["age_years"] < 1)
    | (equipment["age_years"] > 20)
    | (equipment["operating_hours"] < 0)
    | (equipment["temperature_c"] < 20)
    | (equipment["temperature_c"] > 90)
    | (equipment["inspection_score"] < 30)
    | (equipment["inspection_score"] > 100)
).sum())

# Check linked records
valid_asset_ids = set(equipment["asset_id"])

for name, df in {
    "maintenance": maintenance,
    "inventory": inventory,
    "incidents": incidents
}.items():

    validation[name]["invalid_asset_links"] = int(
        (~df["asset_id"].isin(valid_asset_ids)).sum()
    )

with open(REPORTS / "data_quality_report.json", "w") as f:
    json.dump(validation, f, indent=4)

print("\nDATA VALIDATION REPORT")
print(json.dumps(validation, indent=4))

# --------------------------------------------------
# 4. CLEAN DATA
# --------------------------------------------------

equipment = equipment.drop_duplicates(
    subset=["asset_id"]
).copy()

# Remove rows with invalid target labels
equipment = equipment[
    equipment["readiness_status"].isin(valid_statuses)
].copy()

# Save cleaned equipment data
equipment.to_csv(
    PROCESSED / "cleaned_equipment.csv",
    index=False
)

# --------------------------------------------------
# 5. PREPARE MACHINE LEARNING DATA
# --------------------------------------------------

target = "readiness_status"
identifier = "asset_id"

numeric_features = [
    "age_years",
    "operating_hours",
    "temperature_c",
    "maintenance_count",
    "days_since_maintenance",
    "failure_count",
    "inspection_score"
]

categorical_features = ["equipment_type"]

X = equipment[numeric_features + categorical_features]
y = equipment[target]
asset_ids = equipment[identifier]

# --------------------------------------------------
# 6. TRAIN-TEST SPLIT
# Split BEFORE fitting preprocessing.
# --------------------------------------------------

X_train, X_test, y_train, y_test, id_train, id_test = (
    train_test_split(
        X,
        y,
        asset_ids,
        test_size=0.20,
        random_state=42,
        stratify=y
    )
)

# --------------------------------------------------
# 7. PREPROCESSING PIPELINE
# --------------------------------------------------

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# Fit ONLY on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Test data is only transformed, never fitted
X_test_processed = preprocessor.transform(X_test)

# --------------------------------------------------
# 8. SAVE PROCESSED DATA
# --------------------------------------------------

feature_names = preprocessor.get_feature_names_out()

train_df = pd.DataFrame(
    X_train_processed,
    columns=feature_names
)
train_df.insert(0, "asset_id", id_train.reset_index(drop=True))
train_df["readiness_status"] = y_train.reset_index(drop=True)

test_df = pd.DataFrame(
    X_test_processed,
    columns=feature_names
)
test_df.insert(0, "asset_id", id_test.reset_index(drop=True))
test_df["readiness_status"] = y_test.reset_index(drop=True)

train_df.to_csv(
    PROCESSED / "train_processed.csv",
    index=False
)

test_df.to_csv(
    PROCESSED / "test_processed.csv",
    index=False
)

# Save the fitted preprocessing pipeline
joblib.dump(
    preprocessor,
    MODELS / "preprocessor.joblib"
)

# --------------------------------------------------
# 9. SAVE PREPROCESSING SUMMARY
# --------------------------------------------------

summary = {
    "original_records": int(len(X)),
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test)),
    "test_size": 0.20,
    "random_state": 42,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "target": target,
    "fitted_on_training_data_only": True,
    "feature_count_after_encoding": len(feature_names)
}

with open(REPORTS / "preprocessing_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print("\nPREPROCESSING COMPLETED!")
print("----------------------------------")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Processed features:", len(feature_names))
print("Training and test data saved.")
print("Preprocessing pipeline saved.")
print("No training-test preprocessing leakage.")
