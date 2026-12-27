"""Load the fine-tuned model once and classify text with it."""

import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class IntentPredictor:
    def __init__(self, model_dir: Path, device: str = "cpu"):
        settings = json.loads((model_dir / "inference_config.json").read_text())
        self.review_threshold: float = settings["review_threshold"]
        self.max_length: int = settings["max_length"]
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        # use_kernels=False: never download compiled kernels from the Hub at load time.
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir, use_kernels=False)
        self.model.to(device).eval()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]

    @torch.inference_mode()
    def probabilities(self, texts: list[str]) -> np.ndarray:
        batch = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        ).to(self.device)
        return self.model(**batch).logits.float().softmax(-1).cpu().numpy()

    def predict(self, texts: list[str], top_k: int = 3) -> list[dict]:
        results = []
        for probs in self.probabilities(texts):
            top = [
                {"intent": self.labels[i], "confidence": float(probs[i])}
                for i in np.argsort(-probs)[:top_k]
            ]
            results.append(
                {
                    **top[0],
                    "needs_review": top[0]["confidence"] < self.review_threshold,
                    "top_intents": top,
                }
            )
        return results
