import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
ONNX_PATH = "models/distilbert-sst2.onnx"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).eval()
session = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])

texts = [
    "The food was cold and the service was terrible",
    "Brilliant performance by the whole cast",
    "The movie was mid. Not too good but also not too bad."
]

enc = tokenizer(texts, return_tensors="np", padding=True)
onnx_logits = session.run(
    ["logits"],
    {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]},
)[0]

with torch.no_grad():
    pt_enc = tokenizer(texts, return_tensors="pt", padding=True)
    torch_logits = model(**pt_enc).logits.numpy()

print("max difference: ", np.abs(onnx_logits - torch_logits).max())
for text, row in zip(texts, onnx_logits):
    print(model.config.id2label[int(row.argmax())], "|", text)
