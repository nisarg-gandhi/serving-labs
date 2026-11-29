import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_ID="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
OUT_PATH="models/distilbert-sst2.onnx"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).eval()

example = tokenizer("The quick brown fox jumps over the lazy dog.", return_tensors="pt")

torch.onnx.export(
    model, 
    (example["input_ids"], example["attention_mask"]),
    OUT_PATH,
    input_names=["input_ids", "attention_mask"],
    output_names=["logits"],
    dynamic_axes={
        "input_ids": {0: "batch", 1:"seq"},
        "attention_mask":{0: "batch", 1:"seq"},
        "logits": {0: "batch"},
    },
    opset_version=17,
    dynamo=False,
)
print("saved", OUT_PATH)
