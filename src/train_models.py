
from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# -----------------------------------------
# 1. PROJECT PATHS
# -----------------------------------------

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

MODELS.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)

# -----------------------------------------
# 2. LOAD DATA
# -----------------------------------------

df = pd.read_csv(RAW / "equipment.csv")

target = "readiness_status"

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

X = df[numeric_features + categorical_features]
y = df[target]

# -----------------------------------------
# 3. TRAIN-TEST SPLIT
# -----------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# -----------------------------------------
# 4. PREPROCESSING PIPELINE
# -----------------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# -----------------------------------------
# 5. FOUR ML MODELS
# -----------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=8,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    )
}

# -----------------------------------------
# 6. CROSS VALIDATION
# -----------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision_macro",
    "recall": "recall_macro",
    "f1": "f1_macro"
}

results = []
trained_pipelines = {}

print("\nSTARTING MODEL TRAINING...")
print("=" * 60)

for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    metrics = {
        "model": name,
        "cv_accuracy": round(cv_results["test_accuracy"].mean(), 4),
        "cv_precision_macro": round(cv_results["test_precision"].mean(), 4),
        "cv_recall_macro": round(cv_results["test_recall"].mean(), 4),
        "cv_f1_macro": round(cv_results["test_f1"].mean(), 4),
        "test_accuracy": round(accuracy_score(y_test, predictions), 4),
        "test_precision_macro": round(
            precision_score(y_test, predictions, average="macro", zero_division=0), 4
        ),
        "test_recall_macro": round(
            recall_score(y_test, predictions, average="macro", zero_division=0), 4
        ),
        "test_f1_macro": round(
            f1_score(y_test, predictions, average="macro", zero_division=0), 4
        )
    }

    results.append(metrics)
    trained_pipelines[name] = pipeline

    print(f"\n{name}")
    print("-" * 40)

    for key, value in metrics.items():
        if key != "model":
            print(f"{key}: {value}")

    # Classification report
    report = classification_report(
        y_test,
        predictions,
        zero_division=0
    )

    filename = name.lower().replace(" ", "_")

    with open(REPORTS / f"{filename}_report.txt", "w") as f:
        f.write(report)

    # Confusion matrix
    labels = pipeline.named_steps["classifier"].classes_

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )

    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted Status")
    plt.ylabel("Actual Status")
    plt.tight_layout()

    plt.savefig(REPORTS / f"{filename}_confusion_matrix.png")
    plt.close()

# -----------------------------------------
# 7. COMPARE MODELS
# -----------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    REPORTS / "model_comparison.csv",
    index=False
)

# Select best model using cross-validation macro F1
best_model_name = max(
    results,
    key=lambda item: item["cv_f1_macro"]
)["model"]

best_pipeline = trained_pipelines[best_model_name]

joblib.dump(
    best_pipeline,
    MODELS / "best_model.joblib"
)

# -----------------------------------------
# 8. SAVE FINAL RESULTS
# -----------------------------------------

final_results = {
    "best_model": best_model_name,
    "selection_metric": "5-fold cross-validation macro F1",
    "models_compared": results,
    "training_records": len(X_train),
    "testing_records": len(X_test),
    "random_state": 42,
    "synthetic_data_only": True
}

with open(REPORTS / "model_results.json", "w") as f:
    json.dump(final_results, f, indent=4)

print("\n" + "=" * 60)
print("MODEL COMPARISON COMPLETED!")
print("=" * 60)

print("\nMODEL COMPARISON:")
print(results_df.to_string(index=False))

print("\nBEST MODEL:", best_model_name)
print("Saved to:", MODELS / "best_model.joblib")
print("\nAll reports and confusion matrices saved.")
