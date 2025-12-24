import os
import io
import json
from typing import Dict, Any, Optional, Tuple, List

from fastapi import FastAPI, UploadFile, File, HTTPException, Form, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image, ImageOps
import numpy as np

import torch
import torch.nn.functional as F
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2

from dotenv import load_dotenv
load_dotenv()

from openai import OpenAI
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# -----------------------------------------------------
# Configuration
# -----------------------------------------------------
MODELS_DIR = os.environ.get("MODELS_DIR", "./models-v2")

PLANT_MODEL_PATH = os.path.join(MODELS_DIR, "plant_type.pt")  

# Map plant → disease model
DISEASE_MODEL_MAP = {
    "Tomato": os.path.join(MODELS_DIR, "tomato_disease.pt"),
    "Potato": os.path.join(MODELS_DIR, "potato_disease.pt"),
    "Bell Pepper": os.path.join(MODELS_DIR, "pepper_disease.pt"),
}

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------------------------------
# Always create ViT Model
# -----------------------------------------------------
def create_vit_model(num_classes: int):
    model = timm.create_model(
        "vit_base_patch16_224",
        pretrained=False,
        num_classes=num_classes,
        drop_rate=0.1,
        drop_path_rate=0.1,
    )
    return model

# -----------------------------------------------------
# Load checkpoint (ViT only)
# -----------------------------------------------------
def load_checkpoint(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    ckpt = torch.load(path, map_location="cpu")

    classes = ckpt.get("classes")
    if classes is None:
        raise RuntimeError("Checkpoint missing 'classes' list")

    state_dict = ckpt.get("ema_state_dict") or ckpt.get("model_state_dict") or ckpt

    model = create_vit_model(num_classes=len(classes))
    model.load_state_dict(state_dict, strict=True)

    model.to(DEVICE)
    model.eval()

    return model, classes, ckpt

# -----------------------------------------------------
# Preprocessing (match training)
# -----------------------------------------------------
def build_preprocess(img_size: int = 224):
    return A.Compose([
        A.Resize(height=img_size, width=img_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

def read_image_to_tensor(file_bytes: bytes, img_size: int = 224):
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    img = ImageOps.exif_transpose(img)
    arr = np.array(img)
    out = build_preprocess(img_size=img_size)(image=arr)["image"]
    return out.unsqueeze(0).to(DEVICE)

# -----------------------------------------------------
# Generate extra info for diseases
# -----------------------------------------------------
async def llm_generate_disease_info(disease_label: str) -> Dict[str, Any]:
    prompt = f"""
        You are an agricultural plant disease expert.
        Provide accurate, concise, practical information about the disease: {disease_label}.

        Return ONLY a valid JSON object with these exact fields:
        {{
        "description": "...",
        "treatment": "...",
        "severity": "...",
        "recommendations": ["...", "..."]
        }}

        Rules:
        - Keep description short but informative.
        - Treatment must be practical for gardeners/farmers.
        - Severity must be one of: low, medium, high.
        - recommendations must be 2–4 clear bullet actions.
        """
    try:
        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )

        content = completion.choices[0].message.content
        return json.loads(content)

    except Exception as e:
        print("LLM error:", e)
        # fallback: return simple minimal info
        return {
            "description": f"Information for {disease_label} is not available.",
            "treatment": "N/A",
            "severity": "unknown",
            "recommendations": []
        }

# -----------------------------------------------------
# FastAPI setup
# -----------------------------------------------------
app = FastAPI(title="Plant Diagnosis API (ViT)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_CACHE: Dict[str, Dict[str, Any]] = {}

def get_or_load_model(path: str):
    if path in MODEL_CACHE:
        return MODEL_CACHE[path]["model"], MODEL_CACHE[path]["classes"]

    model, classes, ckpt = load_checkpoint(path)
    MODEL_CACHE[path] = {"model": model, "classes": classes, "ckpt": ckpt}
    return model, classes

# Preload plant model
PLANT_MODEL = None
PLANT_CLASSES = None

if os.path.exists(PLANT_MODEL_PATH):
    PLANT_MODEL, PLANT_CLASSES = get_or_load_model(PLANT_MODEL_PATH)
    print("Loaded plant model:", PLANT_MODEL_PATH)

# -----------------------------------------------------
# Response schemas
# -----------------------------------------------------
class PredictionDisease(BaseModel):
    disease: str
    confidence: float
    description: Optional[str] = None
    treatment: Optional[str] = None
    severity: Optional[str] = None
    recommendations: List[str] = []

class PlantClass(BaseModel):
    label: str
    prob: float

class PlantPrediction(BaseModel):
    plant: str
    confidence: float
    classes: List[PlantClass]

class DiagnosisResponse(BaseModel):
    plant_prediction: PlantPrediction
    disease_prediction: PredictionDisease

# -----------------------------------------------------
# Predict helper
# -----------------------------------------------------
def predict_with_energy(model, classes, tensor, topk=3):
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
        energy = compute_energy(logits)

    idxs = probs.argsort()[::-1][:topk]
    top = [(classes[i], float(probs[i])) for i in idxs]

    best_label = top[0][0]
    best_prob = top[0][1]

    return best_label, best_prob, top, energy

def compute_energy(logits: torch.Tensor) -> float:
    """
    Energy Score (Negative LogSumExp)
    Lower = In-distribution
    Higher = Out-of-distribution
    """
    with torch.no_grad():
        energy = -torch.logsumexp(logits, dim=1).cpu().item()
    return energy

# -----------------------------------------------------
# Prediction API
# -----------------------------------------------------
@app.post("/predict", response_model=DiagnosisResponse)
async def predict(
    file: UploadFile = File(...),
    lite: bool = Form(False),
    lite_q: Optional[bool] = Query(None),
):
    if lite_q is not None:
        lite = lite_q

    content = await file.read()
    if not content:
        raise HTTPException(400, "Empty file")

    tensor = read_image_to_tensor(content)

    global PLANT_MODEL, PLANT_CLASSES
    if PLANT_MODEL is None:
        PLANT_MODEL, PLANT_CLASSES = get_or_load_model(PLANT_MODEL_PATH)

    # Predict plant (always)
    try:
        plant_label, plant_conf, plant_top, _plant_energy = predict_with_energy(
            PLANT_MODEL, PLANT_CLASSES, tensor, topk=5
        )
    except Exception as e:
        raise HTTPException(500, f"Plant model failure: {e}")

    # LITE MODE: quick plant + disease label/conf only (no LLM details)
    if lite:
        disease_label = "Not available"
        disease_conf = 0.0

        disease_model_path = DISEASE_MODEL_MAP.get(plant_label)
        if disease_model_path and os.path.exists(disease_model_path):
            model, classes = get_or_load_model(disease_model_path)
            dlabel, dconf, dtop, _denergy = predict_with_energy(model, classes, tensor, topk=3)
            disease_label, disease_conf = dlabel, float(dconf)

        return {
            "plant_prediction": {
                "plant": plant_label,
                "confidence": float(plant_conf),
                "classes": [{"label": l, "prob": p} for l, p in plant_top],
            },
            "disease_prediction": {
                "disease": disease_label,
                "confidence": disease_conf,
            },
        }

    # FULL MODE: always attempt to provide disease info (model prediction if available;
    # otherwise fall back to LLM-generated guidance for the plant)
    disease_model_path = DISEASE_MODEL_MAP.get(plant_label)
    if disease_model_path and os.path.exists(disease_model_path):
        model, classes = get_or_load_model(disease_model_path)
        disease_label, disease_conf, topd, _ = predict_with_energy(model, classes, tensor, topk=3)
        # Get LLM extra info for the predicted disease
        extra = await llm_generate_disease_info(f"{disease_label} of {plant_label}")
        disease_pred = {
            "disease": disease_label,
            "confidence": float(disease_conf),
            "description": extra.get("description"),
            "treatment": extra.get("treatment"),
            "severity": extra.get("severity"),
            "recommendations": extra.get("recommendations", []),
        }
    else:
        # No disease model for this plant: ask LLM to provide generic disease guidance for the plant
        disease_label = "Not available"
        disease_conf = 0.0
        extra = await llm_generate_disease_info(f"Diseases for {plant_label}")
        disease_pred = {
            "disease": disease_label,
            "confidence": disease_conf,
            "description": extra.get("description"),
            "treatment": extra.get("treatment"),
            "severity": extra.get("severity"),
            "recommendations": extra.get("recommendations", []),
        }

    plant_pred = {
        "plant": plant_label,
        "confidence": float(plant_conf),
        "classes": [{"label": l, "prob": p} for l, p in plant_top],
    }

    return {
        "plant_prediction": plant_pred,
        "disease_prediction": disease_pred,
    }

# -----------------------------------------------------
# Health check
# -----------------------------------------------------
@app.get("/health")
def health():
    return {"ok": True, "device": str(DEVICE)}
