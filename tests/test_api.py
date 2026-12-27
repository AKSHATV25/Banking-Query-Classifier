"""API tests against a tiny untrained model, so they run without the real weights."""

import json

import pytest
from fastapi.testclient import TestClient
from transformers import DistilBertConfig, DistilBertForSequenceClassification, DistilBertTokenizerFast

from intent_classifier.api import app

LABELS = ["lost_card", "refund", "top_up", "exchange"]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    path = tmp_path_factory.mktemp("model")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "i", "lost", "my", "card"]
    (path / "vocab.txt").write_text("\n".join(vocab))
    DistilBertTokenizerFast(str(path / "vocab.txt")).save_pretrained(path)
    config = DistilBertConfig(
        vocab_size=len(vocab), dim=16, hidden_dim=32, n_layers=1, n_heads=2,
        id2label=dict(enumerate(LABELS)), label2id={n: i for i, n in enumerate(LABELS)},
    )
    DistilBertForSequenceClassification(config).save_pretrained(path)
    (path / "inference_config.json").write_text(
        json.dumps({"review_threshold": 0.99, "max_length": 32})
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MODEL_DIR", str(path))
        with TestClient(app) as test_client:
            yield test_client


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "intents": 4}


def test_web_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Banking Query Classifier" in response.text


def test_predict(client):
    response = client.post("/predict", json={"text": "I lost my card"})
    assert response.status_code == 200
    body = response.json()
    assert body["intent"] in LABELS
    assert body["needs_review"] is True  # an untrained model is never 99% sure
    scores = [item["confidence"] for item in body["top_intents"]]
    assert len(scores) == 3 and scores == sorted(scores, reverse=True)
    assert body["confidence"] == scores[0]


def test_batch_matches_single(client):
    texts = ["I lost my card", "card"]
    batch = client.post("/predict/batch", json={"texts": texts}).json()
    singles = [client.post("/predict", json={"text": t}).json() for t in texts]
    assert [b["intent"] for b in batch] == [s["intent"] for s in singles]
    assert [b["confidence"] for b in batch] == pytest.approx([s["confidence"] for s in singles], abs=1e-4)


@pytest.mark.parametrize("payload", [{}, {"text": ""}, {"text": "   "}, {"text": "x" * 1001}])
def test_rejects_bad_input(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


@pytest.mark.parametrize("texts", [[], ["hi"] * 65, ["ok", " "]])
def test_rejects_bad_batch(client, texts):
    assert client.post("/predict/batch", json={"texts": texts}).status_code == 422


def test_accepts_text_longer_than_the_model_limit(client):
    assert client.post("/predict", json={"text": "card " * 190}).status_code == 200
