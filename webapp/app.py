"""
Cyberbullying Detection — Flask Web App
Author: Muhammad Umar Dayo (BAI-25S-056)
Course: Machine Learning
Loads a pre-trained Logistic Regression model and serves predictions.
"""

import os
import re
import string
import logging
from pathlib import Path

import joblib
import nltk
from nltk.corpus import stopwords
from flask import Flask, render_template, request, jsonify

# ---------- Configuration ----------
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR.parent / "models"

MODEL_PATH = MODEL_DIR / "logreg_baseline.pkl"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.pkl"

MAX_INPUT_LENGTH = 5000  # hard cap on input size
MIN_INPUT_LENGTH = 1     # reject empty

# ---------- Logging ----------
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s — %(message)s",
)
log = logging.getLogger(__name__)

# ---------- Flask app ----------
app = Flask(__name__)

# ---------- Text cleaning (MUST match training) ----------
nltk.download("stopwords", quiet=True)
STOP_WORDS = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    """Identical to the cleaning function used during training."""
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"rt\s+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    words = text.split()
    words = [w for w in words if w not in STOP_WORDS and len(w) > 2]
    return " ".join(words)


# ---------- Load model + vectorizer ONCE at startup ----------
log.info("Loading model from %s", MODEL_PATH)
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
if not VECTORIZER_PATH.exists():
    raise FileNotFoundError(f"Vectorizer file not found: {VECTORIZER_PATH}")

MODEL = joblib.load(MODEL_PATH)
VECTORIZER = joblib.load(VECTORIZER_PATH)
CLASSES = list(MODEL.classes_)

log.info("Model loaded. Classes: %s", CLASSES)


# ---------- Routes ----------
@app.route("/")
def home():
    """Serve the main page."""
    return render_template("index.html", classes=CLASSES)


@app.route("/health")
def health():
    """Health-check endpoint for monitoring."""
    return jsonify({
        "status": "healthy",
        "model_loaded": MODEL is not None,
        "vectorizer_loaded": VECTORIZER is not None,
        "classes": CLASSES,
    })


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accept JSON {text: str}, return prediction + probabilities.

    Error responses:
      400 — missing or invalid input
      500 — internal error (e.g. vectorizer failure)
    """
    # --- 1. Parse input ---
    if not request.is_json:
        return jsonify({"error": "Request must be JSON"}), 400

    data = request.get_json(silent=True)
    if data is None or "text" not in data:
        return jsonify({"error": "Missing 'text' field"}), 400

    text = data["text"]
    if not isinstance(text, str):
        return jsonify({"error": "'text' must be a string"}), 400

    text = text.strip()
    if len(text) < MIN_INPUT_LENGTH:
        return jsonify({"error": "Input is empty"}), 400
    if len(text) > MAX_INPUT_LENGTH:
        return jsonify({
            "error": f"Input too long (max {MAX_INPUT_LENGTH} chars)"
        }), 400

    # --- 2. Clean + vectorize ---
    try:
        cleaned = clean_text(text)
        if not cleaned:
            return jsonify({
                "error": "No meaningful words after cleaning "
                         "(try a longer sentence)"
            }), 400

        X = VECTORIZER.transform([cleaned])
    except Exception as e:
        log.exception("Vectorization failed")
        return jsonify({"error": f"Vectorization failed: {e}"}), 500

    # --- 3. Predict ---
    try:
        probs = MODEL.predict_proba(X)[0]
        pred_idx = int(probs.argmax())
        predicted_class = CLASSES[pred_idx]
        confidence = float(probs[pred_idx])
    except Exception as e:
        log.exception("Prediction failed")
        return jsonify({"error": f"Prediction failed: {e}"}), 500

    # --- 4. Build response ---
    all_probs = {
        cls: round(float(p), 4)
        for cls, p in zip(CLASSES, probs)
    }
    response = {
        "prediction": predicted_class,
        "confidence": round(confidence, 4),
        "all_probabilities": all_probs,
        "cleaned_text": cleaned,
        "input_length": len(text),
    }
    log.info("Predicted '%s' (%.2f%%) for input: %s",
             predicted_class, confidence * 100, text[:60])
    return jsonify(response)


# ---------- Run ----------
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)