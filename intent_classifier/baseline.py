"""TF-IDF + logistic regression baseline: python -m intent_classifier.baseline"""

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

from .config import BASELINE_PATH
from .data import load_splits
from .metrics import classification_scores

C_VALUES = (1, 10, 100)


def main() -> None:
    train, val, _, _ = load_splits()
    features = make_union(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
    )
    x_train, x_val = features.fit_transform(train["text"]), features.transform(val["text"])

    # The features are the same for every C, so build them once and fit in parallel.
    models = joblib.Parallel(n_jobs=len(C_VALUES), prefer="threads")(
        joblib.delayed(LogisticRegression(C=c, max_iter=2000).fit)(x_train, train["label"])
        for c in C_VALUES
    )
    scores = [classification_scores(val["label"], model.predict(x_val)) for model in models]
    for c, score in zip(C_VALUES, scores):
        print(f"C={c}: {score}")

    best = max(range(len(models)), key=lambda i: scores[i]["macro_f1"])
    BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(make_pipeline(features, models[best]), BASELINE_PATH)
    print(f"Saved {BASELINE_PATH} (C={C_VALUES[best]})")


if __name__ == "__main__":
    main()
