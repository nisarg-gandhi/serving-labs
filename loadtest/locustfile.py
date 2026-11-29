import random

from locust import HttpUser, between, task

SAMPLE_TEXTS = [
    "This movie was absolutely wonderful, I loved every minute of it.",
    "The service was slow and the food arrived cold.",
    "An average experience, nothing special but nothing terrible either.",
    "I would not recommend this product to anyone.",
    "Brilliant performance by the whole cast, a must watch.",
    "The battery died after two hours, very disappointing.",
    "Setup took five minutes and everything worked on the first try.",
    "Customer support never replied to my emails.",
]


class PredictUser(HttpUser):
    wait_time = between(0.0, 0.1)

    @task
    def predict(self) -> None:
        self.client.post("/predict", json={"text": random.choice(SAMPLE_TEXTS)})
