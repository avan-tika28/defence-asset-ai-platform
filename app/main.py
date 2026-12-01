
from pathlib import Path
from functools import lru_cache
import uuid

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from transformers import pipeline

from src.rag_assistant import RAGAssistant


# =========================================================
# APPLICATION CONFIGURATION
# =========================================================

app = FastAPI(
    title="Defence Asset AI Platform",
    description=(
        "Educational prototype for synthetic equipment "
        "readiness prediction, incident classification "
        "and document-based knowledge assistance."
    ),
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Development only
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "raw"
MODEL_PATH = ROOT / "models"

PREDICTION_MODEL_PATH = MODEL_PATH / "best_model.joblib"

PYTORCH_MODEL_PATH = MODEL_PATH / "pytorch_model.pth"
TENSORFLOW_MODEL_PATH = MODEL_PATH / "deep_learning_model.keras"

assistant = None
prediction_model = None
incident_classifier = None


# =========================================================
# REQUEST MODELS
# =========================================================

class QuestionRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class EquipmentRequest(BaseModel):
    age_years: float = Field(ge=0)
    operating_hours: float = Field(ge=0)
    temperature_c: float
    maintenance_count: int = Field(ge=0)
    days_since_maintenance: int = Field(ge=0)
    failure_count: int = Field(ge=0)
    inspection_score: float = Field(ge=0, le=100)
    equipment_type: str = Field(min_length=1, max_length=100)


class IncidentRequest(BaseModel):
    incident_text: str = Field(min_length=3, max_length=2000)


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def load_csv(filename: str):
    file_path = DATA_PATH / filename

    if not file_path.exists():
        raise HTTPException(
            status_code=503,
            detail=f"Dataset not found: {filename}"
        )

    try:
        return pd.read_csv(file_path)

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to read {filename}: {str(error)}"
        )


def get_prediction_model():
    global prediction_model

    if prediction_model is None:
        if not PREDICTION_MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Trained scikit-learn model not found. Train the model first."
            )

        try:
            prediction_model = joblib.load(
                PREDICTION_MODEL_PATH
            )

        except Exception as error:
            raise HTTPException(
                status_code=500,
                detail=f"Unable to load prediction model: {str(error)}"
            )

    return prediction_model


def get_rag_assistant():
    global assistant

    if assistant is None:
        try:
            assistant = RAGAssistant()

        except Exception as error:
            raise HTTPException(
                status_code=503,
                detail=f"Knowledge assistant unavailable: {str(error)}"
            )

    return assistant


def get_incident_classifier():
    global incident_classifier

    if incident_classifier is None:
        try:
            incident_classifier = pipeline(
                task="zero-shot-classification",
                model="facebook/bart-large-mnli"
            )

        except Exception as error:
            raise HTTPException(
                status_code=503,
                detail=f"Incident classifier unavailable: {str(error)}"
            )

    return incident_classifier


# =========================================================
# HOME AND HEALTH
# =========================================================

@app.get("/")
def home():
    return {
        "message": "Defence Asset AI Platform API is running!",
        "status": "success",
        "version": "1.0.0"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "Defence Asset AI Platform"
    }


# =========================================================
# MODEL INFORMATION
# =========================================================

@app.get("/models-info")
def models_info():

    model_files = {
        "scikit_learn": PREDICTION_MODEL_PATH,
        "pytorch": PYTORCH_MODEL_PATH,
        "tensorflow": TENSORFLOW_MODEL_PATH
    }

    return {
        "platform": "Defence Asset AI Platform",
        "version": "1.0.0",
        "models": {
            name: {
                "available": path.exists(),
                "file": path.name
            }
            for name, path in model_files.items()
        }
    }


# =========================================================
# DASHBOARD STATISTICS
# =========================================================

@app.get("/stats")
def dashboard_stats():

    equipment = load_csv("equipment.csv")
    maintenance = load_csv("maintenance.csv")
    inventory = load_csv("inventory.csv")

    status_counts = (
        equipment["readiness_status"]
        .value_counts()
        .to_dict()
    )

    return {
        "total_equipment": int(len(equipment)),

        "ready": int(
            status_counts.get("Ready", 0)
        ),

        "needs_maintenance": int(
            status_counts.get("Needs_Maintenance", 0)
        ),

        "unavailable": int(
            status_counts.get("Unavailable", 0)
        ),

        "total_maintenance_records": int(
            len(maintenance)
        ),

        "total_inventory_records": int(
            len(inventory)
        ),

        "total_available_parts": int(
            inventory["quantity_available"].sum()
        )
    }


# =========================================================
# MAINTENANCE MANAGEMENT
# =========================================================

@app.get("/maintenance")
def get_maintenance_records():

    maintenance = load_csv("maintenance.csv")

    records = maintenance.tail(20).copy()
    records = records.fillna("")

    return {
        "total_records": int(len(maintenance)),
        "displayed_records": int(len(records)),
        "maintenance_records": records.to_dict(
            orient="records"
        )
    }


# =========================================================
# INVENTORY MANAGEMENT
# =========================================================

@app.get("/inventory")
def get_inventory_records():

    inventory = load_csv("inventory.csv")

    required_columns = [
        "quantity_available",
        "reorder_level"
    ]

    for column in required_columns:
        if column not in inventory.columns:
            raise HTTPException(
                status_code=500,
                detail=f"Inventory column missing: {column}"
            )

    records = inventory.tail(20).copy()
    records = records.fillna("")

    low_stock = inventory[
        inventory["quantity_available"]
        <= inventory["reorder_level"]
    ]

    return {
        "total_records": int(len(inventory)),

        "total_available_parts": int(
            inventory["quantity_available"].sum()
        ),

        "low_stock_count": int(len(low_stock)),

        "inventory_records": records.to_dict(
            orient="records"
        )
    }


# =========================================================
# INCIDENT MANAGEMENT
# =========================================================

@app.get("/incidents")
def get_incident_records():

    incidents = load_csv("incidents.csv")

    records = incidents.tail(20).copy()
    records = records.fillna("")

    return {
        "total_records": int(len(incidents)),
        "displayed_records": int(len(records)),
        "incident_records": records.to_dict(
            orient="records"
        )
    }



# =========================================================
# READINESS PREDICTION
# =========================================================

@app.post("/predict")
@app.post("/predict-readiness")
def predict_readiness(request: EquipmentRequest):

    model = get_prediction_model()

    try:
        input_data = request.model_dump()
        input_df = pd.DataFrame([input_data])

        prediction = str(model.predict(input_df)[0])

        # Determine readiness risk level
        status = prediction.strip().lower()

        if status == "ready":
            risk_level = "Low"
            recommendation = "Equipment is ready. Continue routine monitoring."

        elif status in ["needs maintenance", "needs_maintenance"]:
            risk_level = "Medium"
            recommendation = "Schedule maintenance and inspect the equipment."

        elif status == "unavailable":
            risk_level = "High"
            recommendation = "Equipment is unavailable. Arrange urgent technical inspection."

        else:
            risk_level = "Unknown"
            recommendation = "Review the predicted status with a qualified technician."

        response = {
            "request_id": str(uuid.uuid4()),
            "predicted_readiness_status": prediction,
            "risk_level": risk_level,
            "recommendation": recommendation,
            "message": "Readiness prediction completed successfully.",
            "educational_prototype": True
        }

        # Include model probabilities
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_df)[0]

            classifier = model.named_steps["classifier"]
            classes = classifier.classes_

            response["class_probabilities"] = {
                str(label): round(float(probability), 4)
                for label, probability in zip(classes, probabilities)
            }

        return response

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Readiness prediction failed: {str(error)}"
        )


# =========================================================
# INCIDENT NLP CLASSIFICATION
# =========================================================

@app.post("/classify-incident")
def classify_incident(request: IncidentRequest):

    classifier = get_incident_classifier()

    candidate_labels = [
        "Critical maintenance issue",
        "Routine maintenance",
        "Equipment working normally",
        "Battery or electrical failure"
    ]

    try:
        result = classifier(
            request.incident_text,
            candidate_labels=candidate_labels
        )

        return {
            "request_id": str(uuid.uuid4()),
            "incident_text": request.incident_text,
            "predicted_category": result["labels"][0],
            "confidence_score": round(
                float(result["scores"][0]),
                4
            ),
            "all_category_scores": {
                label: round(float(score), 4)
                for label, score in zip(
                    result["labels"],
                    result["scores"]
                )
            }
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Incident classification failed: {str(error)}"
        )


# =========================================================
# RETRIEVAL AUGMENTED GENERATION (RAG) ASSISTANT
# =========================================================

@app.post("/ask")
def ask_question(request: QuestionRequest):

    rag = get_rag_assistant()

    try:
        result = rag.ask_question(request.question)

        return result

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Knowledge assistant failed: {str(error)}"
        )
