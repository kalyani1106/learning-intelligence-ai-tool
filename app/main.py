import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from app.preprocess import preprocess_data

app = FastAPI(title="Learning Intelligence AI Tool")


# -------------------------
# Simple AI Inference Logic
# -------------------------
def simple_ai_model(avg_score: float, total_time: float):
    """
    Rule-based AI logic for prediction.
    This is used to ensure stable execution in all environments.
    """
    if avg_score >= 60 and total_time >= 60:
        return 1, 0.75  # Likely to complete
    else:
        return 0, 0.35  # At risk of dropout


# -------------------------
# Request Schema
# -------------------------
class StudentData(BaseModel):
    student_id: int
    course_id: int
    chapter_order: int
    time_spent: float
    score: float
    completion_status: int


# -------------------------
# Health Check (Optional)
# -------------------------
@app.get("/")
def root():
    return {"status": "Learning Intelligence AI Tool is running"}


# -------------------------
# Prediction Endpoint
# -------------------------
@app.post("/predict")
def predict_completion(data: StudentData):
    # Convert input to DataFrame
    df = pd.DataFrame([data.dict()])
    df = preprocess_data(df)

    # Extract engineered features
    avg_score = df["avg_score"].iloc[0]
    total_time = df["total_time"].iloc[0]

    # AI Prediction
    prediction, probability = simple_ai_model(avg_score, total_time)

    return {
        "prediction": int(prediction),
        "probability": float(probability),
        "insights": (
            "Likely to complete the course"
            if prediction == 1
            else "At risk of dropout"
        )
    }
