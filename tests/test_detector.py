import requests
import time
import subprocess
import os

def test_local_logic():
    print("--- Testing Detector Logic ---")
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    from app.detector import LanguageDetector
    detector = LanguageDetector("./lid.176.bin")
    
    samples = [
        "Hello, how are you today?",
        "नमस्ते, आप कैसे हैं?",
        "Bonjour tout le monde",
    ]
    
    for s in samples:
        res = detector.detect(s)
        print(f"Text: {s}")
        print(f"Result: {res}\n")

def test_api():
    print("--- Testing API Endpoint ---")
    # Start server
    proc = subprocess.Popen(
        ["uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8001"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )
    time.sleep(3)
    
    try:
        url = "http://127.0.0.1:8001/detect"
        payload = {"text": "This is an english test."}
        response = requests.post(url, json=payload)
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
        
        # Test short text
        payload = {"text": "Hi"}
        response = requests.post(url, json=payload)
        print(f"Short text response: {response.json()}")
        
    finally:
        proc.terminate()

if __name__ == "__main__":
    if os.path.exists("lid.176.bin"):
        try:
            test_local_logic()
            test_api()
        except Exception as e:
            print(f"Test failed: {e}")
    else:
        print("Model not found. Run download first.")
