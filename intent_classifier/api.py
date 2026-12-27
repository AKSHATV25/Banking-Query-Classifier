"""HTTP API: uvicorn intent_classifier.api:app"""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, StringConstraints

from .config import MODEL_DIR
from .predictor import IntentPredictor

INDEX_PAGE = Path(__file__).parent / "static" / "index.html"

Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class PredictRequest(BaseModel):
    text: Query = Field(examples=["I lost my card, what should I do?"])


class BatchRequest(BaseModel):
    texts: list[Query] = Field(min_length=1, max_length=64)


class IntentScore(BaseModel):
    intent: str
    confidence: float


class Prediction(IntentScore):
    needs_review: bool = Field(description="True when confidence is too low to act on automatically")
    top_intents: list[IntentScore]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Loading here means a missing or broken model stops startup, not the first request.
    app.state.predictor = IntentPredictor(Path(os.getenv("MODEL_DIR", MODEL_DIR)))
    yield


app = FastAPI(title="Banking Query Intent Classifier", version="1.0.0", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(INDEX_PAGE)


@app.get("/health")
def health(request: Request) -> dict:
    return {"status": "ok", "intents": len(request.app.state.predictor.labels)}


# Plain `def` endpoints run in a thread pool, so inference does not block the event loop.
@app.post("/predict")
def predict(body: PredictRequest, request: Request) -> Prediction:
    return request.app.state.predictor.predict([body.text])[0]


@app.post("/predict/batch")
def predict_batch(body: BatchRequest, request: Request) -> list[Prediction]:
    return request.app.state.predictor.predict(body.texts)
