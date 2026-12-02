# serving-labs

How fast can a CPU serve a transformer model, and what actually makes it faster?

This project serves a sentiment classifier ([DistilBERT fine-tuned on SST-2](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english)) behind a FastAPI endpoint, load-tests it with Locust, and measures each optimization one at a time: thread settings, ONNX Runtime, dynamic batching, INT8 quantization, Docker, and live metrics with Prometheus and Grafana. A second part serves a small LLM ([Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF)) with llama.cpp on the same CPU and measures tokens per second and time to first token. Every number below comes from a repeated, logged experiment in [`notes/experiments.md`](notes/experiments.md).

![Grafana dashboard during a 64-user load test](docs/grafana-dashboard.png)

## Results

Laptop CPU (Intel Core i5-12500H: 4 performance + 8 efficiency cores, 16 threads), load generator on the same machine, 64 concurrent users, median of 3 runs.

| Configuration | Throughput (req/s) | p50 latency | p99 latency |
|---|---|---|---|
| ONNX Runtime, FP32 | 153 | 330 ms | 610 ms |
| ONNX Runtime, FP32 + dynamic batching | 222 | 230 ms | 320 ms |
| ONNX Runtime, INT8 + dynamic batching | 493 | 72 ms | 160 ms |
| **ONNX Runtime, INT8** | **613** | **43 ms** | **79 ms** |

Single request latency went from 23 ms (PyTorch) to 17 ms (ONNX Runtime) to 7 ms (ONNX Runtime, INT8).

## Findings

- **Thread oversubscription was the first bottleneck.** Each request letting PyTorch use every core made requests fight for the CPU. One thread per request raised throughput from 82 to 99 req/s and cut p99 at 32 users from 2,500 ms to 360 ms.
- **ONNX Runtime about doubles throughput over PyTorch** (171 vs 91 req/s at 32 users). The gain comes from the engine; the Hugging Face `pipeline` wrapper itself costs nothing measurable.
- **Dynamic batching helps a slow model and hurts a fast one.** For FP32 it raised throughput by 25 to 28% at 64 users. For INT8 it lowered it (493 vs 613 req/s): a fast model gains more from answering immediately than from waiting to fill a batch. The batch-size metric shows why: FP32 batches are always full at 32, INT8 batches average about 25.
- **INT8 quantization is the biggest single win:** 4x smaller model (268 to 67 MB), 2.5x faster single request, 4x the throughput under load, for 1.0 point of accuracy (91.06% to 90.02% on SST-2 validation; 17 of 872 predictions change).
- **Docker and metrics cost nothing measurable.** Same 7 ms latency and throughput within noise at 64 users.
- **A few 64-user runs collapsed** far below their repeats with no change in settings. The LLM runs later caught the same kind of slowdown and traced it to the laptop throttling itself (below). These runs did not log CPU frequency, so that cause is likely but not confirmed here.

## LLM serving with llama.cpp

Qwen2.5-1.5B-Instruct (GGUF) on llama.cpp, CPU only, same laptop.

One request at a time, 4 threads:

| Quantization | File size | Prompt (tokens/s) | Generation (tokens/s) |
|---|---|---|---|
| **Q4_K_M** | **1.04 GiB** | **113 to 157** | **30 to 32** |
| Q8_0 | 1.76 GiB | 89 to 96 | 21 |

Ranges are across separate runs.

`llama-server` under load (Q4_K_M, 4 threads, 8 slots, 128 generated tokens per request, median of 3 runs):

| Users | Total (tokens/s) | Per user (tokens/s) | Time to first token |
|---|---|---|---|
| 1 | 26.7 | 26.7 | 190 ms |
| 2 | 38.2 | 19.1 | 260 ms |
| 4 | 39.4 | 9.9 | 490 ms |
| 8 | 59.2 | 7.4 | 700 ms |

- **Generation is limited by memory, not cores.** Every new token reads all ~1 GB of weights from RAM, so generation stops getting faster at 4 threads (~30 tokens/s, roughly 30 GB/s of reads). The prompt reuses the weights for all its tokens at once, so it is mostly maths and runs several times faster than generation.
- **Smaller weights generate faster for the same reason:** Q8_0 is 1.7x the size of Q4_K_M and generates about 1.5x slower. The quality difference was not measured.
- **Serving users together raises total throughput, but slowly.** Batching lets one read of the weights serve every active user: 8 users get 59 tokens/s in total, 2.2x a single user, while each user's own speed drops from 27 to 7 tokens/s and the first token takes 700 ms instead of 190. Doubling the server to 8 threads added only 15 to 25% at 8 users.
- **The random slow runs are the laptop throttling.** In 200 back-to-back generation runs with CPU frequency and power logged every second, the CPU three times dropped sharply (once from 3,400 MHz and 33 W to 400 MHz and 4 W within a second) after minutes near 92 °C, then climbed back evenly over about 1.5 minutes. No other program was using the CPU. The likely cause is the laptop's thermal manager (`thermald`) cutting the CPU power limit; not confirmed.

## Architecture

![Architecture: Locust sends requests to the FastAPI service, which runs ONNX Runtime directly or through a batching queue; Prometheus scrapes /metrics and Grafana charts it](docs/architecture.svg)

The batching queue collects requests for up to `MAX_WAIT_MS` or `MAX_BATCH` items, runs them as one padded batch in a worker thread, and returns each result to its waiting request.

## Quick start

Requires [uv](https://docs.astral.sh/uv/). PyTorch is pinned to the CPU-only build.

```bash
uv sync
mkdir -p models
uv run python scripts/export_onnx.py
uv run python scripts/quantize_onnx.py
```

Run the API:

```bash
BACKEND=onnx MODEL_PATH=models/distilbert-sst2-int8.onnx uv run uvicorn serving_labs.app:app --port 8000
```

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{"text": "This movie was great!"}'
```

### With Docker, Prometheus and Grafana

The models and the Hugging Face cache are mounted read-only, so run the export step above first.

```bash
docker compose up --build
```

| Service | URL |
|---|---|
| API | http://localhost:8000 |
| Prometheus | http://localhost:9090 |
| Grafana dashboard | http://localhost:3000/d/serving-labs |

### Load test

```bash
uv run locust -f loadtest/locustfile.py --host http://localhost:8000 --headless -u 64 -r 8 -t 60s
```

### LLM with llama.cpp

Requires [llama.cpp](https://github.com/ggml-org/llama.cpp) built for CPU.

```bash
uv run hf download Qwen/Qwen2.5-1.5B-Instruct-GGUF qwen2.5-1.5b-instruct-q4_k_m.gguf --local-dir models
```

```bash
llama-server -m models/qwen2.5-1.5b-instruct-q4_k_m.gguf -t 4 -np 8 -c 8192 --port 8080
```

```bash
uv run locust -f loadtest/llm_locustfile.py --host http://localhost:8080 --headless -u 8 -r 8 -t 60s
```

The LLM load test streams each response and reports time to first token (`ttft`) and full response time (`total`) itself, because Locust's own timer stops when the response headers arrive.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `BACKEND` | `torch` | `pipeline`, `torch` or `onnx` |
| `MODEL_PATH` | `models/distilbert-sst2.onnx` | ONNX model file (FP32 or INT8) |
| `BATCHING` | `off` | `on` enables dynamic batching (ONNX only) |
| `MAX_BATCH` | `16` | Largest batch |
| `MAX_WAIT_MS` | `5` | Longest wait to fill a batch |
| `ORT_THREADS` | `1` | ONNX Runtime threads per inference call |
| `ENDPOINT` | `async` | `async` or `def` endpoint |

## Metrics

| Metric | Type | Meaning |
|---|---|---|
| `predict_requests_total` | counter | Prediction requests served |
| `predict_latency_seconds` | histogram | Time per request, used for p50 and p99 |
| `batch_size` | histogram | Requests per batch |
| `queue_length` | gauge | Requests waiting for a batch |

## Method

- Each configuration runs for 60 s per load level, 3 times, with configurations alternating inside every repeat so heat and background load affect all of them equally. Medians are reported.
- Runs are on AC power with the `performance` power profile, with the laptop otherwise idle.
- Locust users wait 0 to 0.1 s between requests, so at low user counts the load generator, not the server, limits throughput. Where this matters the log says so.
- LLM requests take 5 to 17 s, so some are still running when a 60 s test ends and Locust does not count them. LLM throughput is therefore users × 128 tokens / median time per request.

## Project layout

```
src/serving_labs/app.py     API, backends, batching queue, metrics
scripts/                    ONNX export, export check, INT8 quantization, accuracy evaluation
loadtest/locustfile.py      Load test
loadtest/llm_locustfile.py  LLM load test (streaming, time to first token)
notes/experiments.md        Every experiment: setup, numbers, predictions, open questions
compose.yaml, Dockerfile    API image plus Prometheus and Grafana
grafana/, prometheus.yml    Dashboard and scrape configuration
```

## Limitations

- One laptop: the load generator competes with the server for the same CPU, and results vary between runs at high load.
- The laptop throttles itself under sustained load. Repeats and medians reduce the effect but do not remove it.
- Short, fixed sentences; longer inputs would change the batching trade-off.
- CPU only.
- LLM output quality (Q4_K_M vs Q8_0) was not measured, only speed.
