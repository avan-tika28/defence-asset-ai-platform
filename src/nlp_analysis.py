
import json
from pathlib import Path
from transformers import pipeline

# Project path
BASE_DIR = Path(__file__).resolve().parent.parent

# Create NLP text classification pipeline
print("Loading NLP model...")

classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)

# Sample maintenance reports
maintenance_reports = [
    "The vehicle engine is overheating and needs urgent repair.",
    "The radar system is working normally after inspection.",
    "The communication unit has a battery failure.",
    "Routine maintenance completed successfully."
]

# Possible categories
categories = [
    "Critical maintenance issue",
    "Routine maintenance",
    "Equipment working normally",
    "Battery or electrical failure"
]

results = []

print("\nAnalysing maintenance reports...\n")

for report in maintenance_reports:
    result = classifier(report, categories)

    analysis = {
        "report": report,
        "predicted_category": result["labels"][0],
        "confidence": round(float(result["scores"][0]), 4)
    }

    results.append(analysis)

    print("Report:", report)
    print("Category:", analysis["predicted_category"])
    print("Confidence:", analysis["confidence"])
    print("-" * 50)

# Save results
output_path = BASE_DIR / "reports/nlp_analysis.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)

print("\nNLP analysis completed!")
print("Results saved to:", output_path)
