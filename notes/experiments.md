# Experiment log

One entry per experiment: what changed, the setup, the numbers, what I think happened, and open questions. Raw Locust CSVs live in `results/raw/` (not committed); name each run uniquely, e.g. `onnx_u32`.

**Hardware for all runs:** Intel Core i5-12500H laptop CPU (4 performance + 8 efficiency cores, 16 threads), 14 GB RAM, no discrete GPU. Locust runs on the same machine as the server.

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

**Result:** the Hugging Face `pipeline` adds no measurable overhead; calling PyTorch directly performs the same. ONNX Runtime's advantage comes from the engine itself: 1.9x the throughput of direct PyTorch at 32 users (171 vs 91 req/s) and 21% lower latency for a single request.

**Setup:** three backends selected with `BACKEND`: `pipeline` (Hugging Face pipeline), `torch` (tokenizer + model called directly, `torch.inference_mode()`, manual softmax), `onnx` (same direct path with ONNX Runtime, 1 thread). All three return identical labels and scores. Endpoint is `async def` and runs inference with `run_in_threadpool`; batching off. `scripts/bench.sh` with `HF_HUB_OFFLINE=1`, backends alternated, 3 repeats of 60 s, medians reported. AC power, `performance` profile.

| Users | Backend | req/s | p50 (ms) | p99 (ms) | req/s per repeat |
|---|---|---|---|---|---|
| 1 | pipeline | 11.2 | 34 | 71 | 11.2, 11.2, 11.0 |
| 1 | torch | 11.2 | 33 | 70 | 11.1, 11.2, 11.2 |
| 1 | onnx | 12.5 | 26 | 52 | 12.5, 12.2, 13.2 |
| 32 | pipeline | 87.9 | 310 | 420 | 87.9, 87.6, 96.5 |
| 32 | torch | 91.0 | 290 | 410 | 91.0, 91.4, 53.8 |
| 32 | onnx | 171.0 | 120 | 240 | 171.0, 169.2, 185.2 |

No requests failed.

**What it shows:**
- `pipeline` vs `torch`: within noise at both loads. The convenience wrapper costs nothing measurable here.
- `torch` vs `onnx`: ONNX Runtime is faster on the same direct code path, so the gain is the engine's graph optimizations, not removed Python overhead. This answers experiment 2's fairness caveat.
- Absolute numbers are in line with experiment 2 (ONNX 171 vs 189, PyTorch 91 vs 96 req/s at 32 users).

**Process notes:**
- The first run of this experiment was invalid: `predict` reloaded the tokenizer and model config on every request, which halved every backend's throughput and caused Hugging Face rate limits (HTTP 429). Its CSVs are kept in `results/raw/exp3_invalid_reload_bug`. Benchmarks now run with `HF_HUB_OFFLINE=1`, and `bench.sh` sends one test request per backend and stops if it fails.
- In repeat 3, `torch` at 32 users dropped to 53.8 req/s while the other backends in that repeat were normal. A one-off; the median absorbs it.

**Open questions:**
- Single-request latency is higher than in experiment 2 (ONNX p50 26 vs 17 ms, p99 52 vs 19 ms). Is it the switch from a plain `def` endpoint to `async def` + `run_in_threadpool`, or machine state? Not tested yet.
- What caused the one slow `torch` repeat?

---

## 4. Dynamic batching, and `def` vs `async def` endpoints

**Run date:** 2026-12-01

**Result:** dynamic batching with 8 ONNX Runtime threads and batches of up to 32 raised throughput at 64 users by 25 to 28% (229 vs 183 req/s in phase C, 254 vs 198 in phase B) and cut p99 latency from about 440 to 300 ms. It only pays off under load: at 8 users it is slightly worse than no batching. The endpoint type (`def` vs `async def`) makes no measurable difference.

**Setup:** ONNX backend only. Batching collects requests on an `asyncio.Queue` until `MAX_BATCH` requests arrive or `MAX_WAIT_MS` passes, then runs one padded ONNX call in a worker thread. Without batching, each request runs alone with 1 ONNX thread (as in experiments 2 and 3). The endpoint is `async def` + `run_in_threadpool` unless stated. `scripts/bench.sh` now takes named configs (`CONFIGS`), so each run sets its own `BATCHING`, `ORT_THREADS`, `MAX_BATCH`, `MAX_WAIT_MS` and `ENDPOINT`. Fresh server per run, configs alternated within each repeat, 60 s runs, medians reported. AC power, `performance` profile. CPU: Intel Core i5-12500H (4 performance cores with 2 threads each, 8 efficiency cores; 16 threads).

### Phase A: threads per batch call

Batching with `MAX_BATCH=16`, `MAX_WAIT_MS=5`; 3 repeats.

| Users | Config | req/s | p50 (ms) | p99 (ms) | req/s per repeat |
|---|---|---|---|---|---|
| 32 | no batching | 213.1 | 92 | 160 | 202, 213, 213 |
| 32 | batching, 4 threads | 166.5 | 140 | 240 | 157, 207, 167 |
| 32 | batching, 8 threads | 229.9 | 85 | 140 | 230, 206, 230 |
| 32 | batching, 12 threads | 190.6 | 110 | 180 | 114, 191, 259 |
| 64 | no batching | 207.1 | 240 | 370 | 207, 206, 208 |
| 64 | batching, 4 threads | 213.7 | 240 | 320 | 214, 166, 214 |
| 64 | batching, 8 threads | 228.5 | 220 | 320 | 151, 229, 254 |
| 64 | batching, 12 threads | 199.5 | 260 | 380 | 200, 100, 264 |

8 threads is the best setting. Batching is far less stable than no batching: no batching stays within about 5% across repeats, while batching runs swing by up to 2.5x.

### Phase B: batch size and wait time

8 threads, 64 users, 5 repeats.

| Config | req/s | p50 (ms) | p99 (ms) | req/s per repeat |
|---|---|---|---|---|
| no batching | 197.5 | 250 | 390 | 168, 188, 198, 201, 208 |
| batch 8, wait 5 ms | 150.4 | 270 | 510 | 150, 145, 193, 122, 233 |
| batch 16, wait 2 ms | 233.6 | 210 | 300 | 219, 234, 234, 256, 256 |
| batch 16, wait 5 ms | 201.5 | 250 | 360 | 191, 192, 237, 202, 237 |
| batch 16, wait 10 ms | 243.9 | 190 | 340 | 257, 145, 183, 254, 244 |
| batch 32, wait 5 ms | 253.8 | 190 | 260 | 253, 254, 259, 258, 237 |

Batch size 32 is the best config and also the most stable one in the whole experiment. Batch size 8 is worse than no batching. Wait time shows no consistent trend at 64 users (2 / 5 / 10 ms give 234 / 202 / 244 req/s): the queue is always backed up, so batches fill before the deadline.

### Phase C: load sweep and endpoint type

Batching = 8 threads, batch 32, wait 5 ms. 3 repeats.

| Users | Config | req/s | p50 (ms) | p99 (ms) | req/s per repeat |
|---|---|---|---|---|---|
| 1 | no batching, `async def` | 14.7 | 18 | 21 | 14.7, 14.8, 14.5 |
| 1 | no batching, `def` | 14.5 | 17 | 20 | 14.7, 14.5, 14.4 |
| 1 | batching | 15.3 | 14 | 16 | 15.3, 15.5, 14.7 |
| 8 | no batching, `async def` | 107.7 | 23 | 41 | 109, 108, 105 |
| 8 | no batching, `def` | 106.9 | 24 | 39 | 109, 69, 107 |
| 8 | batching | 99.5 | 28 | 57 | 112, 100, 92 |
| 32 | no batching, `async def` | 200.0 | 100 | 180 | 197, 200, 204 |
| 32 | no batching, `def` | 177.2 | 120 | 230 | 123, 187, 177 |
| 32 | batching | 224.3 | 88 | 150 | 225, 224, 138 |
| 64 | no batching, `async def` | 183.4 | 270 | 440 | 183, 181, 198 |
| 64 | no batching, `def` | 180.0 | 280 | 450 | 185, 180, 75 |
| 64 | batching | 229.2 | 220 | 300 | 229, 257, 127 |

No requests failed in any phase.

**What it shows:**
- **Batching needs many threads per call, the opposite of experiment 1.** One batch is one large computation, so it needs intra-op threads to use the CPU; with few threads (or small batches) a single call cannot fill the cores. Per-request inference gets its parallelism from many concurrent requests instead.
- **Bigger batches win under load.** Batch 32 amortizes the cost of starting and synchronizing 8 threads over more work. Batch 8 does not cover that cost.
- **The gain appears only under load.** Batching is worse at 8 users and better from 32 users up; the crossover is somewhere between. At 1 user it is slightly faster (p50 14 vs 18 ms), because a lone request gets 8 threads instead of 1, which outweighs the up-to-5 ms wait.
- **`def` vs `async def`: no difference.** The two are within noise at every load. Single-request p50 is 17 to 18 ms for both, back in line with experiment 2, so experiment 3's higher latency (26 ms) came from machine state, not the endpoint change.

**Likely cause of the batching instability (hypothesis, not tested):** the i5-12500H mixes performance and efficiency cores. A batch call finishes only when its slowest thread does, so one thread placed on an efficiency core, or preempted by Locust, stalls the whole batch. Per-request inference has no such dependency between threads. Larger batches seem to soften this. Pinning the ONNX threads to performance cores (`taskset`) would test it.

**Process notes:**
- No batching at 32 users ran at 171 req/s in experiment 3 and 200 to 213 req/s today with the same code. Absolute numbers drift between days; compare only within one session.
- Single slow repeats still occur in every config (for example `def` at 64 users: 185, 180, 75 req/s). The median absorbs them, but they are why each phase uses 3 to 5 repeats.

**Open questions:**
- The 64-user collapse of experiment 2 (87 req/s) did not reproduce as a steady state; it now shows up only as occasional single slow repeats, in every config. The endpoint type is ruled out. Remaining suspects: Locust competing for CPU on the same machine, and core scheduling on the hybrid CPU.
- Actual batch sizes were not measured; batch-size and queue-depth metrics would confirm the explanations above.

---

## 5. INT8 dynamic quantization

**Run date:** 2026-12-01

**Result:** INT8 quantization cut the model from 268 to 67 MB and single-request latency from 18 to 7 ms, for a 1.0-point accuracy loss (91.06% to 90.02% on SST-2 validation). Under load it served 4x the throughput of FP32 at 64 users (613 vs 153 req/s) with p99 latency 79 ms instead of 610 ms. Dynamic batching, which helped FP32 in experiment 4, makes INT8 slower.

**Setup:** `scripts/quantize_onnx.py` applies ONNX Runtime `quantize_dynamic` (INT8 weights; activations quantized at run time) to the FP32 ONNX model. The server picks the model file with `MODEL_PATH`. `scripts/eval_accuracy.py` runs both models over the 872 SST-2 validation sentences (`nyu-mll/glue`). Benchmark: ONNX backend, no batching (1 thread per request) and batching (8 threads, batch 32, wait 5 ms), 3 repeats of 60 s, configs alternated, medians reported. AC power, `performance` profile; `bench.sh` now checks AC power before every run.

**Size and accuracy**

| Model | File size | SST-2 accuracy |
|---|---|---|
| FP32 | 268.0 MB | 91.06% |
| INT8 | 67.4 MB | 90.02% |

The two models disagree on 17 of 872 sentences (98.05% agreement): about 13 flipped from right to wrong and 4 from wrong to right, so accuracy fell by a net 9 sentences. The file is slightly above a quarter of FP32 because each quantized matrix stores a scale and zero point, and small parts (biases, layer norms) stay FP32.

**Throughput and latency**

| Users | Config | req/s | p50 (ms) | p99 (ms) | req/s per repeat |
|---|---|---|---|---|---|
| 1 | FP32, no batching | 14.6 | 18 | 20 | 14.4, 14.6, 14.6 |
| 1 | INT8, no batching | 17.0 | 7 | 8 | 17.0, 17.3, 16.9 |
| 1 | FP32, batching | 15.3 | 14 | 15 | 15.4, 15.3, 15.3 |
| 1 | INT8, batching | 16.7 | 10 | 11 | 16.7, 16.7, 16.0 |
| 32 | FP32, no batching | 214.2 | 92 | 160 | 212, 220, 214 |
| 32 | INT8, no batching | 484.2 | 12 | 26 | 462, 486, 484 |
| 32 | FP32, batching | 214.3 | 96 | 140 | 214, 168, 238 |
| 32 | INT8, batching | 370.3 | 33 | 59 | 370, 347, 379 |
| 64 | FP32, no batching | 152.8 | 330 | 610 | 140, 205, 153 |
| 64 | INT8, no batching | 612.5 | 43 | 79 | 591, 683, 613 |
| 64 | FP32, batching | 221.5 | 230 | 320 | 126, 222, 234 |
| 64 | INT8, batching | 493.0 | 72 | 160 | 501, 485, 493 |

No requests failed.

**What it shows:**
- **INT8 is 2.5x faster per request** (p50 7 vs 18 ms at 1 user) for a 1-point accuracy cost.
- **Batching hurts INT8.** Batching pays off when each request is expensive. Its fixed costs stay the same: up to 5 ms of waiting, padding every sentence to the longest in the batch, one batch at a time on 8 threads (instead of up to 16 single-thread requests in parallel), and queue hand-offs. With INT8 those costs outweigh the savings.
- **At 32 users the INT8 server is not saturated.** Each simulated user waits 50 ms on average between requests, so 32 users can send at most about 32 / (0.012 + 0.05) ≈ 516 req/s at INT8's latency; we measured 484. The INT8 throughput at 32 users measures the load generator's pace, not the server's capacity. At 64 users the same ceiling is about 690 req/s (measured 613).

**Ceiling check (INT8, no batching, 3 repeats):**

| Users | req/s | p50 (ms) | p99 (ms) | req/s per repeat |
|---|---|---|---|---|
| 128 | 352.3 | 230 | 1,000 | 444, 352, 199 |
| 256 | 452.8 | 360 | 580 | 298, 561, 453 |

Throughput fell and became erratic past 64 users. A CPU sample at 128 users showed the server using about 13 of the 16 hardware threads and the machine only about 10% idle. The laptop is saturated: the server and Locust compete for the same CPU, so neither the server's true limit nor Locust's can be isolated on this machine. About 600 req/s at 64 users is the best measured INT8 result here.

**Predictions made before the runs (by me):** size 20-30 MB (actual 67), accuracy 80-85% (actual 90.0), 1-user p50 about 8 ms (actual 7), 250 req/s at 64 users (actual 613), larger INT8 gain with batching (actual: batching slower), throughput rising past 64 users (actual: falling). Only the latency prediction was close.

**Process notes:**
- The first attempt stopped when the charger was unplugged; its partial results were deleted and the whole run repeated on AC.
- The CPU sampler in the ceiling run recorded nothing (it matched process names, but the server and Locust run as `python`); the CPU figures above come from a separate 40 s run at 128 users.

**Open questions:**
- The real INT8 capacity needs the load generator on a separate machine (or Locust in distributed mode on dedicated cores).
- Would batching with fewer threads or a shorter wait help INT8, or is per-request inference simply better once requests are this cheap?

---

## 6. Docker vs bare metal

**Run date:** 2026-12-01

**Result:** running the server in Docker adds no measurable cost at 1 or 64 users: the same 7 ms median latency for a single request, and 612 vs 624 req/s at 64 users. At 32 users the Docker median was lower (355 vs 466 req/s), but its three repeats ranged from 214 to 446 req/s, so that gap is noise rather than a clear overhead.

**Setup:** INT8 model, no batching, ONNX backend. The image (`Dockerfile`, two-stage uv build, `python:3.11-slim`) holds only the Python environment; `models/` and the Hugging Face cache are mounted read-only and `HF_HUB_OFFLINE=1` is set. `bench.sh` gained a `RUNNER=docker` option that starts the same config in the image, publishing port 8000 with `-p`. Bare metal and Docker alternated within each repeat; 3 repeats of 60 s, medians reported. AC power, `performance` profile.

| Users | Runner | req/s | p50 (ms) | p99 (ms) | req/s per repeat |
|---|---|---|---|---|---|
| 1 | bare metal | 17.1 | 7 | 8 | 17.1, 17.7, 17.1 |
| 1 | Docker | 17.3 | 7 | 8 | 17.4, 16.7, 17.3 |
| 32 | bare metal | 465.8 | 14 | 42 | 466, 475, 405 |
| 32 | Docker | 355.3 | 33 | 91 | 446, 355, 214 |
| 64 | bare metal | 623.7 | 41 | 98 | 624, 604, 631 |
| 64 | Docker | 612.3 | 42 | 82 | 620, 612, 534 |

No requests failed.

**Why so little overhead:** a container is not a virtual machine. The server runs on the same kernel and the same CPU, only isolated; the model's arithmetic is unchanged. The only extra work is forwarding each request from the published port into the container.

**Image size:** 1.94 GB on disk (422 MB compressed). The Python environment is 1,314 MB, of which PyTorch is 814 MB and its dependency sympy 80 MB. The ONNX backend never runs PyTorch; it is installed only because `app.py` imports it for the `torch` and `pipeline` backends. An ONNX-only image would be roughly half the size.

**Predictions made before the runs (by me):** Docker slower at 1 user (it was the same) and lower throughput at 64 users (within 2%, inside the noise).

**Open questions:**
- Is the 32-user Docker variance real (for example the port-forwarding process competing for CPU) or chance? Five or more repeats at 32 users would tell.
- An ONNX-only dependency set and lazy `torch` import would shrink the image; not done yet.

## 7. Metrics with Prometheus and Grafana

**Run date:** 2026-12-01

**Result:** the server now reports request count, latency, batch size and queue length on `/metrics`; Prometheus reads it every 5 s and Grafana charts it. Adding the metrics cost nothing measurable: 7 ms median at 1 user either way, and at 64 users the instrumented server was not slower. With batching on at 64 users, FP32 batches are full (32, the maximum) while INT8 batches average about 25.

**Setup:** `prometheus-client` in `app.py`: a counter for requests, histograms for latency and batch size, a gauge reading the queue length. `compose.yaml` runs the API, Prometheus (`prometheus.yml`) and Grafana, whose datasource and dashboard load from `grafana/` at start. AC power, `performance` profile.

### Batch sizes under load

Docker, batching on, `MAX_BATCH=32`, `MAX_WAIT_MS=5`, `ORT_THREADS=8`, 64 users for 120 s, one run each.

| Model | req/s | p50 (ms) | p99 (ms) | average batch | batches of 17-32 |
|---|---|---|---|---|---|
| FP32 | ~260 steady (234.8 overall) | 220 | 300 | 32 once warmed up | 84% |
| INT8 | ~440 steady (449.0 overall) | 87 | 180 | ~25 | 86% |

A full FP32 batch takes about 130 ms, and more than 32 requests arrive in that time, so every batch fills and requests still wait in the queue. INT8 finishes a batch several times faster, so fewer requests gather and batches leave partly full. INT8 with batching (~450 req/s) remains well below INT8 without batching (~620 req/s, Experiments 5 and 6).

![Grafana dashboard: FP32 then INT8 with batching at 64 users](../docs/grafana-dashboard.png)

### Metrics overhead

Bare metal, INT8, no batching. The instrumented `app.py` against the previous commit's version without metrics (`bench.sh` option `APP_DIR`), alternating within each repeat; 3 repeats of 60 s, medians reported.

| Users | Version | req/s | p50 (ms) | p99 (ms) | req/s per repeat |
|---|---|---|---|---|---|
| 1 | with metrics | 17.4 | 7 | 8 | 17.4, 17.2, 17.4 |
| 1 | without | 17.3 | 7 | 8 | 17.4, 17.1, 17.3 |
| 64 | with metrics | 686.1 | 34 | 65 | 408, 686, 686 |
| 64 | without | 580.3 | 48 | 87 | 580, 300, 656 |

No requests failed. Each request adds one counter increment and one histogram observation, which is microseconds against 7 ms of model work.

**Predictions made before the runs (by me):** none for the batch size.

**Anomaly:** some 64-user runs drop far below the others with no change in settings: one FP32 batching run fell to exactly 32 req/s for a minute, and in the overhead runs one repeat of each version (408 and 300 req/s) sat well under the rest (656-686). A monitored rerun of FP32 batching was steady. The drops hit both versions, so they come from the machine or the load generator, not the metrics; the cause is unknown.

**Open questions:**
- What causes the occasional collapsed run at 64 users? Sampling per-core CPU and frequency during a run that collapses would narrow it down.
- With FP32 batches always full, would `MAX_BATCH=64` help, or only raise latency since the CPU is already saturated?
