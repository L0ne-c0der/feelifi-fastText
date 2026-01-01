import fasttext
import os
import threading
from typing import Dict, List, Optional, Tuple

class LanguageDetector:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(LanguageDetector, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self, model_path: str = "lid.176.bin"):
        if self._initialized:
            return
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"FastText model not found at {model_path}")
        
        self.model = fasttext.load_model(model_path)
        self._initialized = True

    def detect(self, text: str) -> Dict:
        """
        Detects top-3 languages and returns primary result.
        """
        if not text or len(text.strip()) < 5:
            return {
                "language": "unknown",
                "confidence": 0.0,
                "distribution": {},
                "source": "fasttext"
            }

        # Clean text: minimal cleaning for safety
        clean_text = text.replace("\n", " ").strip()
        
        # Predict top 3
        labels, confidences = self.model.predict(clean_text, k=3)
        
        # Normalize labels and scores
        results = {}
        for label, conf in zip(labels, confidences):
            results[label.replace("__label__", "")] = float(conf)

        # Primary detection (top 1)
        primary_lang = labels[0].replace("__label__", "")
        primary_conf = float(confidences[0])

        return {
            "language": primary_lang,
            "confidence": round(primary_conf, 4),
            "distribution": {lang: round(score, 4) for lang, score in results.items()},
            "source": "fasttext"
        }

# Helper to get the singleton
def get_detector():
    return LanguageDetector()
