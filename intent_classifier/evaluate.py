"""Compare both models on the untouched test set: python -m intent_classifier.evaluate"""

import json
import time

import joblib
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score

from .config import BASELINE_PATH, MODEL_DIR, REPORTS_DIR
from .data import load_splits
from .metrics import classification_scores, paired_bootstrap, triage_scores
from .predictor import IntentPredictor


def latency_ms(predict, texts) -> dict[str, float]:
    """Time one query at a time, as the API would see them."""
    for text in texts[:20]:  # warm up
        predict([text])
    times = []
    for text in texts:
        start = time.perf_counter()
        predict([text])
        times.append((time.perf_counter() - start) * 1000)
    return {"p50": float(np.percentile(times, 50)), "p95": float(np.percentile(times, 95))}


def top_confusions(y_true, y_pred, labels, n=10) -> list[dict]:
    matrix = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    np.fill_diagonal(matrix, 0)
    order = np.argsort(-matrix, axis=None)[:n]
    return [
        {"actual": labels[i], "predicted": labels[j], "count": int(matrix[i, j])}
        for i, j in zip(*np.unravel_index(order, matrix.shape))
    ]


def main() -> None:
    _, _, test, labels = load_splits()
    texts, y = test["text"].tolist(), test["label"].to_numpy()

    baseline = joblib.load(BASELINE_PATH)
    baseline_pred = baseline.predict(texts)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = IntentPredictor(MODEL_DIR, device)
    probs = np.concatenate(
        [predictor.probabilities(texts[i : i + 128]) for i in range(0, len(texts), 128)]
    )
    bert_pred = probs.argmax(axis=1)

    cpu_predictor = IntentPredictor(MODEL_DIR, "cpu")
    sample = test["text"].sample(200, random_state=0).tolist()
    per_class = f1_score(y, bert_pred, average=None)

    report = {
        "test_queries": len(test),
        "baseline": {
            **classification_scores(y, baseline_pred),
            "cpu_latency_ms": latency_ms(baseline.predict, sample),
        },
        "distilbert": {
            **classification_scores(y, bert_pred),
            "cpu_latency_ms": latency_ms(cpu_predictor.probabilities, sample),
        },
        "accuracy_gain_95ci": paired_bootstrap(y, baseline_pred, bert_pred),
        "triage": triage_scores(y, probs, predictor.review_threshold),
        "weakest_intents": [
            {"intent": labels[i], "f1": float(per_class[i])} for i in np.argsort(per_class)[:10]
        ],
        "top_confusions": top_confusions(y, bert_pred, labels),
    }
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(report, indent=2))

    errors = test.loc[bert_pred != y, ["text", "category"]].copy()
    errors["predicted"] = [labels[i] for i in bert_pred[bert_pred != y]]
    errors["confidence"] = probs.max(axis=1)[bert_pred != y].round(3)
    errors.sort_values("confidence", ascending=False).to_csv(
        REPORTS_DIR / "test_errors.csv", index=False
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
