"""
app.py
------
FastAPI backend for the Fake Job Posting Detector.

Endpoints:
  GET  /           → health check
  POST /predict    → run inference and return prediction + probability
  GET  /model-info → metadata about the loaded model
"""

import os
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional

#from preprocess import preprocess_input, SimpleTokenizer
from backend.preprocess import preprocess_input, SimpleTokenizer
# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH    = os.path.join(BASE_DIR, "model.h5")
TOK_PATH      = os.path.join(BASE_DIR, "tokenizer.pkl")
FRONTEND_DIR  = os.path.join(BASE_DIR, "..", "frontend")

# ── App Setup ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Fake Job Posting Detector",
    description="Bidirectional LSTM model to detect fraudulent job advertisements.",
    version="1.0.0",
)

# Allow requests from the frontend (running on any origin during development)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static frontend files at /static
if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


# ── Global model + tokenizer (loaded once at startup) ─────────────────────────
model: Optional[tf.keras.Model] = None
tokenizer: Optional[SimpleTokenizer] = None


@app.on_event("startup")
def load_model():
    """Load the Keras model and tokenizer when the server starts."""
    global model, tokenizer

    if not os.path.exists(MODEL_PATH):
        print(
            "[WARNING] model.h5 not found. Run train_model.py first.\n"
            "          The /predict endpoint will return an error until the model is trained."
        )
        return

    if not os.path.exists(TOK_PATH):
        print("[WARNING] tokenizer.pkl not found. Run train_model.py first.")
        return

    print("[INFO] Loading model …")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("[INFO] Loading tokenizer …")
    tokenizer = SimpleTokenizer.load(TOK_PATH)
    print("[INFO] Model and tokenizer ready.")


# ── Request / Response Schemas ─────────────────────────────────────────────────
class JobPostingRequest(BaseModel):
    title:           Optional[str] = ""
    company_profile: Optional[str] = ""
    description:     Optional[str] = ""
    requirements:    Optional[str] = ""
    benefits:        Optional[str] = ""
    location:        Optional[str] = ""
    industry:        Optional[str] = ""
    salary_range:    Optional[str] = ""


class PredictionResponse(BaseModel):
    label:       str    # "FAKE" or "REAL"
    probability: float  # 0.0 – 1.0  (probability of being FAKE)
    confidence:  float  # same value expressed as percentage
    message:     str    # human-friendly verdict


# ── Endpoints ──────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    """Serve the frontend index page, or a health-check JSON if frontend is absent."""
    index = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index):
        return FileResponse(index)
    return {"status": "ok", "message": "Fake Job Detector API is running."}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "tokenizer_loaded": tokenizer is not None,
    }


@app.get("/model-info")
def model_info():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run train_model.py first.")
    return {
        "model_name": "FakeJobDetector_BiLSTM",
        "vocab_size": tokenizer.vocab_size() if tokenizer else "N/A",
        "input_shape": str(model.input_shape),
        "parameters": model.count_params(),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: JobPostingRequest):
    """
    Accepts job posting fields, runs the BiLSTM model, and returns
    a prediction label with probability score.
    """
    # Guard: model must be loaded
    if model is None or tokenizer is None:
        raise HTTPException(
            status_code=503,
            detail="Model not available. Please run train_model.py to train the model first."
        )

    # Convert pydantic model → plain dict for preprocessor
    raw = payload.dict()

    # Preprocess: clean + tokenize + pad → shape (1, MAX_LEN)
    X = preprocess_input(raw, tokenizer)

    # Run inference
    prob_fake = float(model.predict(X, verbose=0)[0][0])

    # Decision threshold: 0.5
    is_fake = prob_fake >= 0.5
    label = "FAKE" if is_fake else "REAL"

    # Build human-friendly message
    if is_fake:
        if prob_fake >= 0.85:
            msg = "⚠️ HIGH RISK: This job posting shows strong signs of being fraudulent. Do not apply or share personal information."
        elif prob_fake >= 0.65:
            msg = "⚠️ MODERATE RISK: This posting has several suspicious characteristics. Proceed with caution and verify the employer."
        else:
            msg = "⚠️ LOW-MODERATE RISK: Some suspicious patterns detected. We recommend verifying this posting before applying."
    else:
        if prob_fake <= 0.15:
            msg = "✅ VERY LIKELY REAL: This job posting appears genuine with high confidence."
        elif prob_fake <= 0.35:
            msg = "✅ LIKELY REAL: This posting looks legitimate. Standard caution is always advised."
        else:
            msg = "✅ PROBABLY REAL: The posting leans real, but a few uncertain signals were found. Verify the company before applying."

    return PredictionResponse(
        label=label,
        probability=round(prob_fake, 4),
        confidence=round(prob_fake * 100 if is_fake else (1 - prob_fake) * 100, 2),
        message=msg,
    )


# ── Run directly ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
