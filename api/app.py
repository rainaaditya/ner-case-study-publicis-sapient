# api/app.py
from fastapi import FastAPI
from pydantic import BaseModel
import os
import joblib
from src.dataset import sentence2features

app = FastAPI()

# Build absolute path to baseline.pkl
HERE = os.path.dirname(os.path.abspath(__file__))      # .../ner_case_study/api
MODEL_PATH = os.path.normpath(os.path.join(HERE, "..", "data", "baseline.pkl"))

# Load model once at startup
data = joblib.load(MODEL_PATH)
vec, clf = data["vec"], data["clf"]

class RequestBody(BaseModel):
    sentence: str

@app.post("/predict")
def predict(body: RequestBody):
    tokens = body.sentence.split()
    feats = sentence2features(tokens)
    X = vec.transform(feats)
    preds = clf.predict(X)

    return {
        "tokens": tokens,
        "tags": [str(tag) for tag in preds]
    }

@app.get("/")
def home():
    return {"message": "NER API running"}
