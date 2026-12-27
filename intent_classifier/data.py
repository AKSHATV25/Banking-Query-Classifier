"""Download, verify, clean and split Banking77."""

import hashlib
import json
import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATA_DIR, SEED, VAL_FRACTION

BASE_URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/"
    "task-specific-datasets/master/banking_data"
)
SHA256 = {
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
    "categories.json": "53261da888122daf2d120d925458631d9619e15d82e56052e7a42e535ce32b63",
}


def download() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, expected in SHA256.items():
        path = DATA_DIR / name
        if not path.exists():
            with urllib.request.urlopen(f"{BASE_URL}/{name}", timeout=30) as response:
                path.write_bytes(response.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"{path} does not match its expected checksum; delete it and retry")


def normalise(texts: pd.Series) -> pd.Series:
    """Form used only to detect duplicates, never as model input."""
    return texts.str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()


def clean_train(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate training queries and any that also appear in the test set."""
    key = normalise(train["text"])
    keep = ~key.duplicated() & ~key.isin(set(normalise(test["text"])))
    return train[keep].reset_index(drop=True)


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Return train, validation, test and the ordered label names."""
    download()
    labels = json.loads((DATA_DIR / "categories.json").read_text(encoding="utf-8"))
    label_to_id = {name: i for i, name in enumerate(labels)}

    frames = []
    for name in ("train.csv", "test.csv"):
        frame = pd.read_csv(DATA_DIR / name)
        frame["text"] = frame["text"].str.strip()
        frame["label"] = frame["category"].map(label_to_id)
        if frame[["text", "label"]].isna().any().any():
            raise ValueError(f"{name} has empty text or unknown categories")
        frame["label"] = frame["label"].astype(int)
        frames.append(frame)
    full_train, test = frames

    cleaned = clean_train(full_train, test)
    train, val = train_test_split(
        cleaned,
        test_size=VAL_FRACTION,
        random_state=SEED,
        stratify=cleaned["label"],
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test, labels
