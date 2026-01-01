from fastapi import FastAPI, HTTPException, Body
from pydantic import BaseModel
from .detector import LanguageDetector, get_detector
import os

app = FastAPI(title="FastText Language Detection API")

# Load model singleton on startup
@app.on_event("startup")
async def startup_event():
    model_path = os.getenv("MODEL_PATH", "lid.176.bin")
    try:
        LanguageDetector(model_path)
        print(f"Model loaded successfully from {model_path}")
    except Exception as e:
        print(f"Failed to load model: {e}")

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
