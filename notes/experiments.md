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
