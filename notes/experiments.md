# Experiment log

One entry per experiment: what changed, the setup, the numbers, what I think happened, and open questions. Raw Locust CSVs live in `results/raw/` (not committed); name each run uniquely, e.g. `onnx_u32`.

**Hardware for all runs:** Intel Alder Lake-P laptop CPU (16 threads), 14 GB RAM, no discrete GPU. Locust runs on the same machine as the server.

---

## 1. PyTorch baseline and thread oversubscription

**Run date:** 2026-11-28

**Result:** limiting PyTorch to one compute thread per request raised peak throughput from 82 to 99 requests/s and cut p99 latency at 32 users from 2,500 ms to 360 ms.

**Setup:** DistilBERT sentiment (SST-2) served with FastAPI + PyTorch 2.15 (CPU), one Uvicorn worker, `def` endpoint (FastAPI thread pool). Locust headless runs of 60 s; each simulated user waits 0 to 100 ms between requests.

| Users | Default threads req/s | 1 thread req/s | Default p50 (ms) | 1 thread p50 (ms) | Default p99 (ms) | 1 thread p99 (ms) |
|---|---|---|---|---|---|---|
| 1 | 13.1 | 13.5 | 21 | 23 | 46 | 28 |
| 8 | 82.0 | 85.7 | 45 | 41 | 92 | 71 |
| 32 | 63.5 | 98.8 | 300 | 270 | 2,500 | 360 |
| 64 | 56.9 | 78.8 | 1,000 | 710 | 1,700 | 1,300 |

No requests failed in any run.

**What happened:** with default settings, every concurrent request ran inside its own FastAPI thread, and each PyTorch call also started several compute threads of its own. At 32 to 64 concurrent requests this put well over a hundred busy threads on a 16-thread CPU (oversubscription): time was lost to context switching, cache misses, and requests waiting on their own preempted sub-tasks. Throughput fell past 8 users and tail latency grew to seconds.

**The fix:** `torch.set_num_threads(1)` gives each request a single compute thread. Throughput now peaks around 32 users instead of 8, and tail latency is far tighter at every load level. The cost is about 2 ms higher median latency for a single request on an idle server, where several threads could otherwise share the work.

**Sanity check:** the numbers satisfy Little's Law (concurrent users ≈ throughput × (latency + think time)); for example, 98.8 req/s × (0.264 s + 0.05 s) ≈ 31 users at the 32-user setting.

**Limitations:**
- Locust ran on the same laptop as the server, so the load generator competed with the server for CPU.
- At 1 user, throughput is capped by Locust's think time (about 13 req/s), so compare latency there, not throughput.
- Raw CSVs for the default-thread runs were overwritten by the 1-thread runs; their numbers above come from the console summaries.

**Open questions:**
- Even with one thread per request, 64 users is slower than 32 (78.8 vs 98.8 req/s). How much comes from the FastAPI thread pool, the Python GIL, and Locust itself?
- With default threads, why was the 32-user tail (p95 2,000 ms, max 4.9 s) so much worse than the 64-user tail?

---

## 2. ONNX Runtime vs PyTorch

**Run date:** 2026-11-29

**Result:** ONNX Runtime roughly doubled throughput at 32 users (189 vs 96 req/s) and cut single-request latency from 23 to 17 ms. At 64 users both backends collapsed and results became unreliable.

**Setup:** same model exported to ONNX (opset 17, dynamic batch and sequence axes); outputs match PyTorch within 5e-6 on test sentences. Both backends limited to one compute thread per request. `scripts/bench.sh` started a fresh server per run, alternated backends inside each repeat, 3 repeats of 60 s; values are medians across repeats. Laptop on AC power, `performance` profile.

| Users | ONNX req/s | PyTorch req/s | ONNX p50 (ms) | PyTorch p50 (ms) | ONNX p99 (ms) | PyTorch p99 (ms) |
|---|---|---|---|---|---|---|
| 1 | 14.9 | 13.5 | 17 | 23 | 19 | 28 |
| 8 | 106.8 | 86.9 | 23 | 39 | 43 | 67 |
| 32 | 189.4 | 96.2 | 110 | 280 | 200 | 360 |
| 64 | 86.6 | 81.7 | 560 | 670 | 1,400 | 1,200 |

No requests failed.

**Per-repeat req/s:** ONNX 32 users 149, 207, 189; PyTorch 32 users 104, 61, 96. At 64 users the spread is very wide (ONNX 60 to 137, PyTorch 22 to 96).

**Likely reasons ONNX is faster:**
- ONNX Runtime optimizes the graph before running it (operator fusion, constant folding).
- The PyTorch path goes through the Hugging Face `pipeline`, which adds Python work per request; the ONNX path calls the tokenizer and engine directly.

**Fairness caveat:** because of the second point, this compares "pipeline + PyTorch" with "direct calls + ONNX Runtime", not the two engines alone.

**Process notes:**
- A first attempt ran on battery in `power-saver` mode (CPU averaging about 1 GHz): PyTorch at 32 users fell from 98.8 to 44.6 req/s. Those runs were discarded.
- In repeat 3 at 8 users both backends dipped together (78 and 73 req/s); alternating backends kept that drift from favouring either one.

**Open questions:**
- How much of the gap remains when PyTorch is called directly, without `pipeline`?
- What causes the collapse and high variance at 64 users: Locust running out of CPU, FastAPI's thread pool, or the GIL?

---

## 3. Pipeline overhead vs engine: pipeline, direct PyTorch, ONNX Runtime

**Run date:** 2026-11-29

> **Invalid, rerun needed.** During this run `predict` reloaded the tokenizer and model config on every request (two `from_pretrained` calls inside the endpoint). That per-request cost hit all three backends, which explains the 2x lower absolute numbers and the shrunken ONNX lead below. A quick check without those lines gave ONNX 198 req/s at 32 users, back in line with experiment 2.

**Result:** the Hugging Face `pipeline` adds no measurable overhead; calling PyTorch directly performs the same. ONNX Runtime's advantage comes from the engine itself: 1.4x the throughput of direct PyTorch at 32 users and 21% lower latency for a single request.

**Setup:** three backends selected with `BACKEND`: `pipeline` (Hugging Face pipeline), `torch` (tokenizer + model called directly, `torch.inference_mode()`, manual softmax), `onnx` (same direct path with ONNX Runtime). All three return identical labels and scores. `scripts/bench.sh` with `HF_HUB_OFFLINE=1`, backends alternated, 3 repeats of 60 s, medians reported. AC power, `performance` profile.

| Users | Backend | req/s | p50 (ms) | p99 (ms) | req/s per repeat |
|---|---|---|---|---|---|
| 1 | pipeline | 12.0 | 33 | 37 | 11.6, 12.0, 12.0 |
| 1 | torch | 12.1 | 33 | 35 | 12.3, 12.1, 11.7 |
| 1 | onnx | 13.0 | 26 | 29 | 12.9, 13.1, 13.0 |
| 32 | pipeline | 48.9 | 600 | 720 | 49.1, 46.3, 48.9 |
| 32 | torch | 50.0 | 580 | 710 | 50.1, 50.0, 49.0 |
| 32 | onnx | 70.8 | 400 | 530 | 64.8, 70.8, 71.0 |

No requests failed. Repeats are tight (within about 10%).

**What it shows:**
- `pipeline` vs `torch`: within noise at both loads. The convenience wrapper costs nothing measurable here.
- `torch` vs `onnx`: ONNX Runtime is faster on the same direct code path, so the gain is the engine's graph optimizations, not removed Python overhead.

**Caveat on absolute numbers:** every backend ran about 2x slower than in experiment 2 (for example ONNX at 32 users: 70.8 vs 189.4 req/s), and the ONNX lead shrank from about 2x to 1.4x. Conditions were the same on paper (AC, `performance`); the cause is unknown, possibly heat after hours of load. Compare backends within one run, not across runs.

**Process notes:**
- The first attempt was discarded: every 32-user run hit Hugging Face rate limits (HTTP 429) because the server contacted the Hub during requests, stalling them for minutes. Benchmarks now run with `HF_HUB_OFFLINE=1`.
- A broken `torch` backend (tokenizer only defined for `onnx`) would have recorded a run full of errors; `bench.sh` now sends one test request per backend and stops if it fails.

**Open questions:**
- Why were absolute numbers about 2x lower than in experiment 2 under the same settings? Recording CPU frequency and temperature during runs would help.
- Why did the ONNX advantage shrink from 2x to 1.4x when the machine was slower?
