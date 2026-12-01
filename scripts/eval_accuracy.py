import numpy as np
import onnxruntime as ort
from datasets import load_dataset
from transformers import AutoTokenizer

MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
MODELS = {
    "fp32": "models/distilbert-sst2.onnx",
    "int8": "models/distilbert-sst2-int8.onnx",
}
BATCH = 32

data = load_dataset("nyu-mll/glue", "sst2", split="validation")
texts, labels = data["sentence"], np.array(data["label"])
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

preds = {}
for name, path in MODELS.items():
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    out = []
    for i in range(0, len(texts), BATCH):
        enc = tokenizer(texts[i:i + BATCH], return_tensors="np", padding=True)
        logits = session.run(["logits"], {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]})[0]
        out.append(logits.argmax(axis=1))
    preds[name] = np.concatenate(out)
    print(f"{name}: accuracy {(preds[name] == labels).mean():.4f}")

agree = (preds["fp32"] == preds["int8"]).mean()
print(f"agreement: {agree:.4f} ({int((preds['fp32'] != preds['int8']).sum())} of {len(texts)} differ)")