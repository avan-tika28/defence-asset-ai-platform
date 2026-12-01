# Defence Asset AI Platform

### AI-Powered Equipment Readiness and Asset Intelligence System

## 1. Project Overview

The Defence Asset AI Platform is an educational AI and machine learning prototype designed to support equipment readiness assessment, maintenance monitoring, inventory management and incident analysis.

The platform combines machine learning, deep learning, natural language processing and Retrieval-Augmented Generation (RAG) to demonstrate how AI can assist with asset management and maintenance decision support.

**Note:** This project is developed for academic and educational demonstration using synthetic data. It is not intended for real-world defence operations.

## 2. Key Features

- **Equipment Readiness Prediction:** Predicts equipment readiness status using machine learning.
- **Risk Assessment:** Displays mapped risk levels and recommended actions.
- **AI Assistant:** Answers maintenance-related questions using a document knowledge base and RAG.
- **Maintenance Management:** Displays maintenance records and activities.
- **Inventory Management:** Tracks spare parts, quantities and availability.
- **Incident Management:** Displays incident records, severity and resolution status.
- **Dashboard Analytics:** Presents equipment and asset management statistics.
- **Login and Signup:** Provides a demonstration authentication interface.

## 3. Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python, JavaScript |
| Frontend | HTML, CSS, JavaScript |
| Backend | FastAPI |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, PyTorch |
| NLP | Hugging Face Transformers |
| RAG | FLAN-T5, Sentence Transformers |
| Vector Search | FAISS |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Development | Visual Studio Code |

## 4. Machine Learning Models

The project explores multiple machine learning and deep learning approaches:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- Artificial Neural Network
- PyTorch-based neural network

Models are evaluated using accuracy, precision, recall and F1-score.

## 5. AI Assistant and RAG

The AI Assistant uses a Retrieval-Augmented Generation pipeline.

1. Maintenance documents are collected.
2. Documents are divided into smaller text chunks.
3. Sentence Transformers generate vector embeddings.
4. FAISS retrieves relevant information.
5. FLAN-T5 generates a response using retrieved context.

The assistant displays the source document used for its response.

## 6. Application Architecture

The application contains three main layers:

- **Frontend:** User interface and dashboard.
- **Backend:** FastAPI endpoints and application logic.
- **AI/ML Layer:** Prediction models, NLP and RAG functionality.

## 7. Running the Project

### Requirements

- Python 3.13 or a compatible Python environment
- Visual Studio Code
- Required Python packages
- Live Server extension for VS Code

### Backend Setup

Activate the project's virtual environment and install dependencies if required.

```bash
pip install -r requirements.txt
```

Start the backend:

```bash
uvicorn app.main:app --reload
```

Backend address:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

### Frontend Setup

1. Open the `frontend` folder in Visual Studio Code.
2. Open `login.html`.
3. Start the page using Live Server.

## 8. API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Backend health check |
| GET | `/stats` | Dashboard statistics |
| GET | `/maintenance` | Maintenance records |
| GET | `/inventory` | Inventory records |
| GET | `/incidents` | Incident records |
| GET | `/models-info` | Model information |
| POST | `/predict` | Equipment prediction |
| POST | `/predict-readiness` | Readiness assessment |
| POST | `/classify-incident` | Incident classification |
| POST | `/ask` | AI Assistant query |

## 9. Project Objectives

- Demonstrate AI-based equipment readiness prediction.
- Explore predictive maintenance concepts.
- Improve visibility into asset and spare-part information.
- Demonstrate document-based AI question answering.
- Integrate machine learning models into a web application.

## 10. Future Enhancements

- Real-time IoT sensor integration.
- Advanced predictive maintenance.
- Improved model explainability.
- Secure production-grade authentication.
- Expanded knowledge base and RAG evaluation.
- Deployment to a cloud environment.

## 11. Disclaimer

This platform is an academic educational prototype developed using synthetic datasets. Predictions and recommendations are demonstrations of AI techniques and must not be used as operational decisions.

---

**Project:** Defence Asset AI Platform  
**Domain:** Artificial Intelligence and Data Science  
**Application Type:** Web-based AI/ML Prototype