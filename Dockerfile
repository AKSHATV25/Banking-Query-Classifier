FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1

# The CPU build of PyTorch keeps gigabytes of CUDA libraries out of the image.
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu

COPY intent_classifier ./intent_classifier
COPY artifacts/distilbert ./artifacts/distilbert

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

CMD ["uvicorn", "intent_classifier.api:app", "--host", "0.0.0.0", "--port", "8000"]
