# Banking Customer Query Classifier

Reads a bank customer's message and predicts which of 77 intents it belongs to, such as
`lost_or_stolen_card` or `Refund_not_showing_up`. Messages the model is unsure about are
flagged for a person to review.

DistilBERT fine-tuned in PyTorch, served with FastAPI and packaged with Docker.

![Web page classifying "I lost my card, what should I do?" as Lost or stolen card, 99.6% confident](docs/screenshot.png)

## Results

Measured on the 3,080 queries of the official [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets)
test set, which was not used for training or for choosing any setting.

| Model | Accuracy | Macro F1 | Median CPU time per query* |
|---|---|---|---|
| TF-IDF + logistic regression | 90.9% | 0.909 | 7–12 ms |
| **DistilBERT (fine-tuned)** | **92.8%** | **0.928** | 13–25 ms |

DistilBERT is 1.9 points more accurate (95% confidence interval 1.0 to 2.8, paired bootstrap),
which removes about 21% of the baseline's errors.

**Human review:** at a confidence cut-off of 0.895, the model handles 92.9% of queries itself with
96.3% accuracy and sends the rest to a person. The cut-off was chosen to reach 97% on validation
data, so it falls slightly short of that target on the test set.

*Model only, i5-12500H laptop, range over two runs. Exact figures depend on what else is running.

## How it works

1. **Data:** files are downloaded and checked against known checksums. Duplicate training queries,
   and any that also appear in the test set, are removed. 10% of training data is held out for validation.
2. **Baseline:** word and character TF-IDF with logistic regression, tuned on validation data.
3. **DistilBERT:** a hand-written PyTorch loop with AdamW, linear warm-up and decay, mixed precision
   and gradient clipping. The epoch with the best validation macro F1 is kept. 10 epochs take about
   5 minutes on an RTX 3050 laptop GPU (4 GB).
4. **API:** loads the model once at startup, validates input, and returns the top 3 intents.

## Run it

Needs Python 3.12. In PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126   # NVIDIA GPU only
pip install -r requirements.txt

python -m intent_classifier.baseline    # train the baseline
python -m intent_classifier.train       # fine-tune DistilBERT
python -m intent_classifier.evaluate    # write reports/metrics.json and test_errors.csv
pytest

uvicorn intent_classifier.api:app       # then open http://127.0.0.1:8000
```

With Docker, after training (the model is copied into the image):

```powershell
docker build -t banking-query-classifier .
docker run --rm -p 8000:8000 banking-query-classifier   # then open http://127.0.0.1:8000
```

The image uses CPU-only PyTorch, runs as a non-root user and needs no internet access once built.
Tested by sending all 3,080 test queries through the running container: accuracy was 92.8%, the same
as outside Docker. It starts in about 7 seconds, uses about 440 MB of memory, and answers a single
request in a median of 27 ms on the same laptop. The image is 614 MB compressed, 2.2 GB on disk.

## API

| Endpoint | Purpose |
|---|---|
| `GET /` | Web page for trying the model |
| `GET /docs` | Interactive API documentation |
| `POST /predict` | Classify one message: `{"text": "..."}` |
| `POST /predict/batch` | Classify up to 64: `{"texts": ["...", "..."]}` |
| `GET /health` | Health check |

Response for `{"text": "I lost my card, what should I do?"}` (rounded):

```json
{
  "intent": "lost_or_stolen_card",
  "confidence": 0.996,
  "needs_review": false,
  "top_intents": [
    {"intent": "lost_or_stolen_card", "confidence": 0.996},
    {"intent": "getting_spare_card", "confidence": 0.001},
    {"intent": "card_swallowed", "confidence": 0.0003}
  ]
}
```

## Limitations

- **Similar intents get mixed up.** The most common confusion is `why_verify_identity` with
  `verify_my_identity`. The weakest intent is `balance_not_updated_after_bank_transfer` (F1 0.75).
- **Some errors are confident ones**, so the review flag does not catch them. Several look like
  ambiguous labels: "Where do I find the exchange rate?" is labelled `exchange_charge`.
- **There is no "none of these" intent.** Unrelated messages usually get low confidence and are
  flagged, but this has only been spot-checked.
- English only, one intent per message, and the API has no authentication or rate limiting.

## Licence and credits

The code is under the [MIT licence](LICENSE).

- **Banking77** by PolyAI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), from
  [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807).
  `reports/test_errors.csv` quotes queries from its test set, with this model's predictions added.
- **[DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased)** base model, Apache 2.0.
