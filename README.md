# serving-labs

Serving ML models under load on a CPU: measuring latency and throughput, finding bottlenecks, and testing optimizations such as alternative runtimes and dynamic batching.

## Setup

Requires [uv](https://docs.astral.sh/uv/). PyTorch is pinned to the CPU-only build.

```bash
uv sync
```

## Run the API

```bash
uv run uvicorn serving_labs.app:app --port 8000
```

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{"text": "This movie was great!"}'
```

## Load test

With the API running:

```bash
mkdir -p results/raw
```

```bash
uv run locust -f loadtest/locustfile.py --host http://localhost:8000 --headless -u 32 -r 8 -t 60s --csv results/raw/run_u32 --only-summary
```
