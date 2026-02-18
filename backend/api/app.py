import re
import string
import joblib
import numpy as np

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

# Load model and threshold
MODEL_PATH = "../saved/spam_model.pkl"
THRESHOLD_PATH = "../saved/threshold.pkl"

model = joblib.load(MODEL_PATH)
threshold = joblib.load(THRESHOLD_PATH)

app = FastAPI(title="Email Spam Detection API")

# CORS (important if frontend exists)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class EmailRequest(BaseModel):
    subject: str = ""
    message: str


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()

    return text


@app.get("/")
def home():
    return {"message": "Spam Detection API Running Successfully"}


@app.post("/predict")
def predict_email(data: EmailRequest):
    try:
        combined_text = f"{data.subject} {data.message}"
        cleaned_text = clean_text(combined_text)

        probs = model.predict_proba([cleaned_text])[0]
        spam_index = list(model.classes_).index("spam")
        spam_prob = float(probs[spam_index])

        prediction = "spam" if spam_prob >= threshold else "ham"

        return {
            "prediction": prediction,
            "spam_probability": round(spam_prob * 100, 2),
            "confidence_threshold": round(threshold * 100, 2)
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))