import random
import time

from locust import HttpUser, constant, task

PROMPTS = [
    "Write a short story about a robot learning to cook.",
    "Explain how a refrigerator works to a ten year old.",
    "Describe a busy train station in the morning.",
    "Write a letter to a friend about a recent trip to the mountains.",
    "Explain why the sky is blue.",
    "Describe your ideal weekend in detail.",
    "Write a product review for a pair of running shoes.",
    "Explain how to make a cup of tea step by step.",
]

class CompletionUser(HttpUser):
    wait_time = constant(0)

    @task
    def complete(self) -> None:
        payload = {
            "prompt": random.choice(PROMPTS),
            "n_predict": 128,
            "ignore_eos":True,
            "stream":True,
            "cache_prompt":False,
        }
        start = time.perf_counter()
        first_token = None
        chunks = 0
        with self.client.post("/completion", json=payload,stream=True, catch_response=True,name="completion") as resp:
            for line in resp.iter_lines():
                if not line.startswith(b"data: "):
                    continue
                if first_token is None:
                    first_token = time.perf_counter()
                chunks+=1
        end = time.perf_counter()
        if first_token is None:
            return
        self.environment.events.request.fire(
            request_type="LLM",
            name="ttft",
            response_time=(first_token - start)*1000,
            response_length=0,
            exception=None,
            context={},
        )
        self.environment.events.request.fire(
            request_type="LLM",
            name="total",
            response_time=(end - start)*1000,
            response_length=chunks,
            exception=None,
            context={},
        )
