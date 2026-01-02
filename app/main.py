from fastapi import FastAPI, HTTPException, Body
from pydantic import BaseModel
from .detector import LanguageDetector, get_detector
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="FastText Language Detection API",
    redirect_slashes=True
)

# Add CORS middleware to allow requests from any origin (e.g. your frontend)
# This also handles OPTIONS preflight requests which often cause 405 errors
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model singleton on startup
@app.on_event("startup")
async def startup_event():
    # Try multiple common locations for the model
    possible_paths = [
        os.getenv("MODEL_PATH"),
        os.path.join(BASE_DIR, "lid.176.bin"),
        os.path.join(os.path.dirname(BASE_DIR), "lid.176.bin"),
        "lid.176.bin",
        "app/lid.176.bin"
    ]
    
    model_path = None
    for path in possible_paths:
        if path and os.path.exists(path):
            model_path = path
            break
            
    if not model_path:
        # Fallback to the default container path and let it fail with a clear message if still missing
        model_path = os.path.join(BASE_DIR, "lid.176.bin")

    try:
        LanguageDetector(model_path)
        print(f"Model loaded successfully from {model_path}")
    except Exception as e:
        print(f"CRITICAL: Model load failed from {model_path}")
        raise RuntimeError(f"Model load failed: {e}")

class DetectRequest(BaseModel):
    text: str

class DetectResponse(BaseModel):
    language: str
    confidence: float
    distribution: dict
    source: str

@app.post("/detect", response_model=DetectResponse)
async def detect(request: DetectRequest):
    if not request.text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    try:
        detector = get_detector()
        result = detector.detect(request.text)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health():
    return {"status": "ok", "source": "fasttext"}
