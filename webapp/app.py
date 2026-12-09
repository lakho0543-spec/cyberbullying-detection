"""
Cyberbullying Detection — Flask Web App
========================================
Production-ready deployment on Render.

Author: Muhammad Umar Dayo (BAI-25S-056)
Course: Machine Learning — BS Artificial Intelligence
Model:  Logistic Regression (macro F1 = 0.806, accuracy = 81.95%)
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

# ============================================================
# Configuration
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR.parent / "models"

MODEL_PATH      = MODEL_DIR / "logreg_baseline.pkl"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.pkl"

MAX_INPUT_LENGTH = 5000
MIN_INPUT_LENGTH = 1
MAX_CONTENT_LENGTH = 64 * 1024          # 64 KB request body cap

ALLOWED_CLASSES = [
    "age", "ethnicity", "gender",
    "not_cyberbullying", "other_cyberbullying", "religion",
]

# ============================================================
# Logging (structured, production-friendly)
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s [%(name)s] — %(message)s",
)
log = logging.getLogger("cyberbullying")

# ============================================================
# NLTK stopwords (downloaded once at import time)
# ============================================================
try:
    nltk.download("stopwords", quiet=True)
    STOP_WORDS = set(stopwords.words("english"))
    log.info("NLTK stopwords loaded (%d words)", len(STOP_WORDS))
except Exception as e:
    log.warning("NLTK download failed: %s. Falling back to empty set.", e)
    STOP_WORDS = set()

# ============================================================
# Text cleaning (MUST match training — do not modify)
# ============================================================
def clean_text(text: str) -> str:
    """Identical to the cleaning function used during model training."""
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

# ============================================================
# Load model + vectorizer ONCE at startup
# ============================================================
def _load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    if not VECTORIZER_PATH.exists():
        raise FileNotFoundError(f"Vectorizer file not found: {VECTORIZER_PATH}")
    log.info("Loading model from %s", MODEL_PATH)
    model = joblib.load(MODEL_PATH)
    log.info("Loading vectorizer from %s", VECTORIZER_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    classes = list(model.classes_)
    if sorted(classes) != sorted(ALLOWED_CLASSES):
        log.warning("Model classes differ from expected: %s", classes)
    log.info("Model ready. Classes: %s", classes)
    return model, vectorizer, classes


try:
    MODEL, VECTORIZER, CLASSES = _load_artifacts()
    MODEL_READY = True
except Exception as e:
    log.exception("Failed to load model artifacts — app will start but /predict will fail")
    MODEL, VECTORIZER, CLASSES = None, None, ALLOWED_CLASSES
    MODEL_READY = False

# ============================================================
# Flask app
# ============================================================
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH


@app.after_request
def add_security_headers(resp):
    """Basic hardening headers — good practice for any public web app."""
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "no-referrer"
    return resp


# ============================================================
# Routes
# ============================================================
@app.route("/")
def home():
    return render_template("index.html", classes=CLASSES, model_ready=MODEL_READY)


@app.route("/health")
def health():
    """Health-check for Render / uptime monitors."""
    status = "healthy" if MODEL_READY else "degraded"
    code = 200 if MODEL_READY else 503
    return jsonify({
        "status": status,
        "model_loaded": MODEL is not None,
        "vectorizer_loaded": VECTORIZER is not None,
        "classes": CLASSES,
    }), code


@app.route("/predict", methods=["POST"])
def predict():
    """
    POST /predict
    Body: {"text": "..."}
    Returns: prediction, confidence, all_probabilities, cleaned_text
    """
    if not MODEL_READY:
        return jsonify({"error": "Model not loaded on server"}), 503

    # --- 1. Parse & validate input ---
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

    # --- 2. Clean & vectorize ---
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

    # --- 4. Response ---
    all_probs = {cls: round(float(p), 4) for cls, p in zip(CLASSES, probs)}
    log.info(
        "prediction=%s confidence=%.3f len=%d text='%s'",
        predicted_class, confidence, len(text), text[:60],
    )
    return jsonify({
        "prediction": predicted_class,
        "confidence": round(confidence, 4),
        "all_probabilities": all_probs,
        "cleaned_text": cleaned,
        "input_length": len(text),
    })


@app.errorhandler(413)
def too_large(_e):
    return jsonify({"error": "Request body too large"}), 413


@app.errorhandler(404)
def not_found(_e):
    return jsonify({"error": "Not found"}), 404


@app.errorhandler(500)
def server_error(_e):
    return jsonify({"error": "Internal server error"}), 500


# ============================================================
# Entry point (Render-compatible)
# ============================================================
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    log.info("Starting server on port %d (debug=%s)", port, debug)
    app.run(host="0.0.0.0", port=port, debug=debug)