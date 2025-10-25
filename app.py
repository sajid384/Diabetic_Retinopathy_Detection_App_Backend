# app.py
# Flask API to run pretrained DR model (FastAI) hosted on Hugging Face.

import os
import tempfile
import pathlib
from flask import Flask, request, jsonify
from fastai.vision.all import load_learner, PILImage

# Fix PosixPath issue on Windows
pathlib.PosixPath = pathlib.WindowsPath

# --- Fix for missing custom functions in model.pkl ---
def get_x(r):
    return r

def get_y(r):
    return r



# Hugging Face model repo: stores a FastAI .pkl learner trained on DR (5-class)
HF_REPO = "jdelgado2002/diabetic_retinopathy_detection"  # public model repo
HF_FILENAME = "model.pkl"  # file inside the repo

# ICDR class mapping
ID2LABEL = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative",
}

# Binary referable DR (RDR) threshold: Moderate or worse (>=2)
REF_DR = lambda idx: 1 if int(idx) >= 2 else 0

app = Flask(__name__)

# Lazy global learner
_learner = None


def _download_model_if_needed():
    """Download model from HF Hub if not already cached; return local path."""
    from huggingface_hub import hf_hub_download
    local_path = hf_hub_download(repo_id=HF_REPO, filename=HF_FILENAME)
    return local_path


def get_learner():
    global _learner
    if _learner is None:
        model_path = _download_model_if_needed()
        _learner = load_learner(model_path)
    return _learner


@app.route("/health", methods=["GET"])  # simple health check
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file uploaded as form-data key 'image'"}), 400

    f = request.files["image"]
    if f.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    # Save to temp and read via FastAI PILImage
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        f.save(tmp.name)
        tmp_path = tmp.name

    try:
        img = PILImage.create(tmp_path)
        learn = get_learner()
        pred_class, pred_idx, probs = learn.predict(img)

        probs = [float(p) for p in probs]
        pred_idx = int(pred_idx)

        response = {
            "pred_class_idx": pred_idx,
            "pred_class_label": ID2LABEL.get(pred_idx, str(pred_idx)),
            "probs_by_class": {str(i): float(p) for i, p in enumerate(probs)},
            "referable_dr": REF_DR(pred_idx),
            "labels": ID2LABEL,
        }
        return jsonify(response)

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    finally:
        # Cleanup temp file
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


if __name__ == "__main__":
    # For local dev only; in prod use gunicorn/uvicorn
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
