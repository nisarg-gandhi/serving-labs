import numpy as np
import os
import onnxruntime as ort
import time
import torch 
import asyncio
torch.set_num_threads(1)
from contextlib import asynccontextmanager
from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification, pipeline

MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
MODEL_PATH = os.environ.get("MODEL_PATH", "models/distilbert-sst2.onnx")
BACKEND = os.environ.get("BACKEND", "torch")
BATCHING = os.environ.get("BATCHING", "off") == "on"
MAX_BATCH = int(os.environ.get("MAX_BATCH", "16"))
MAX_WAIT_MS = float(os.environ.get("MAX_WAIT_MS", "5"))
ORT_THREADS = int(os.environ.get("ORT_THREADS", "1"))
ENDPOINT = os.environ.get("ENDPOINT", "async")

if BATCHING and BACKEND != "onnx":
    raise RuntimeError("BATCHING=on is only implemented for BACKEND=onnx")
if ENDPOINT not in ("async", "def"):
    raise RuntimeError("ENDPOINT must be 'async' or 'def'")
if BATCHING and ENDPOINT == "def":
    raise RuntimeError("BATCHING=on requires ENDPOINT=async")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
id2label = AutoConfig.from_pretrained(MODEL_ID).id2label

if BACKEND=="onnx":
    options = ort.SessionOptions()
    options.intra_op_num_threads = ORT_THREADS
    session = ort.InferenceSession(MODEL_PATH, options, providers=["CPUExecutionProvider"])
elif BACKEND=="torch":
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).eval()
else:
    classifier = pipeline("text-classification", model=MODEL_ID, device="cpu")

def predict_torch(text: str) -> dict:
    enc = tokenizer(text, return_tensors="pt")
    with torch.inference_mode():
        logits = model(**enc).logits[0]
    probs = torch.softmax(logits, dim=-1)
    best = int(probs.argmax())
    return {"label": id2label[best], "score": float(probs[best])}

def predict_onnx_batch(texts: list[str]) -> list[dict]:
    enc = tokenizer(texts, return_tensors="np", padding=True)
    logits = np.asarray(session.run(
        ["logits"], 
        {"input_ids":enc["input_ids"], "attention_mask":enc["attention_mask"]}
    )[0])
    probs = np.exp(logits-logits.max(axis=1, keepdims=True))
    probs = probs/probs.sum(axis=1, keepdims=True)
    best = probs.argmax(axis=1)
    return [
        {"label": id2label[int(b)], "score": float(row[b])}
        for b, row in zip(best, probs)
    ]
    
def predict_onnx(text:str) -> dict:
    return predict_onnx_batch([text])[0]

def predict_one(text: str) -> dict:
    if BACKEND=="onnx":
        return predict_onnx(text)
    if BACKEND=="torch":
        return predict_torch(text)
    first = classifier(text)[0]
    return { 
        "label": first["label"],
        "score": first["score"],
    }

queue: asyncio.Queue = asyncio.Queue()

REQUESTS = Counter("predict_requests_total", "Prediction requests")
LATENCY = Histogram(
    "predict_latency_seconds", "Time per prediction request",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5)
)
BATCH_SIZE = Histogram("batch_size", "Requests per batch", buckets=(1, 2, 4, 8, 16, 32, 64))
QUEUE_LEN = Gauge("queue_length", "Requests waiting in the batch queue")
QUEUE_LEN.set_function(queue.qsize)

async def batch_worker() -> None:
    while True:
        text, future = await queue.get()
        texts, futures = [text], [future]
        deadline = time.monotonic() + MAX_WAIT_MS / 1000

        while len(texts) < MAX_BATCH and time.monotonic() < deadline:
            try:
                text, future = queue.get_nowait()
            except asyncio.QueueEmpty:
                await asyncio.sleep(0.0005)
                continue
            texts.append(text)
            futures.append(future)
        BATCH_SIZE.observe(len(texts))
        try:
            results = await asyncio.to_thread(predict_onnx_batch, texts)
        except Exception as exc:
            for f in futures:
                f.set_exception(exc)
            continue
        for f, result in zip(futures, results):
            f.set_result(result)

@asynccontextmanager
async def lifespan(app: FastAPI):
    worker = asyncio.create_task(batch_worker()) if BATCHING else None
    yield 
    if worker is not None:
        worker.cancel()
        
app = FastAPI(title="serving-labs", lifespan=lifespan)
            
@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
    
class PredictRequest(BaseModel):
    text: str

async def predict_async(req: PredictRequest) -> dict:
    REQUESTS.inc()
    with LATENCY.time():
        if BATCHING:
            future = asyncio.get_running_loop().create_future()
            await queue.put((req.text, future))
            return await future
        return await run_in_threadpool(predict_one, req.text)

def predict_sync(req: PredictRequest) -> dict:
    REQUESTS.inc()
    with LATENCY.time():
        return predict_one(req.text)

app.post("/predict")(predict_async if ENDPOINT == "async" else predict_sync)
