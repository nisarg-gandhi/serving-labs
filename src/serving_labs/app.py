import torch 
torch.set_num_threads(1)
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

classifier = pipeline(
    "text-classification", 
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    device="cpu",
)

app = FastAPI(title="serving-labs")

@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

class PredictRequest(BaseModel):
    text: str

@app.post("/predict")
def predict(req: PredictRequest) -> dict:
    result = classifier(req.text)
    first = result[0]
    return { 
        "label": first["label"],
        "score": first["score"],
    }