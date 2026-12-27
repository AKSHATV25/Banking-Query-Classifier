import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def classification_scores(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def triage_scores(y_true, probs: np.ndarray, threshold: float) -> dict[str, float]:
    """How much is handled automatically at a threshold, and how accurately."""
    accepted = probs.max(axis=1) >= threshold
    correct = probs.argmax(axis=1) == np.asarray(y_true)
    return {
        "threshold": float(threshold),
        "coverage": float(accepted.mean()),
        "accepted_accuracy": float(correct[accepted].mean()) if accepted.any() else 0.0,
    }


def choose_threshold(y_true, probs: np.ndarray, target_accuracy: float) -> float:
    """Lowest confidence cut-off whose accepted predictions reach the target.

    Returns 1.0 (send nearly everything to review) if the target is unreachable.
    """
    for threshold in np.unique(probs.max(axis=1)):
        if triage_scores(y_true, probs, threshold)["accepted_accuracy"] >= target_accuracy:
            return float(threshold)
    return 1.0


def paired_bootstrap(y_true, pred_a, pred_b, n: int = 10_000, seed: int = 0) -> list[float]:
    """95% confidence interval for accuracy(b) - accuracy(a) on the same examples."""
    y_true = np.asarray(y_true)
    diff = (np.asarray(pred_b) == y_true).astype(float) - (np.asarray(pred_a) == y_true)
    rng = np.random.default_rng(seed)
    means = [rng.choice(diff, size=len(diff)).mean() for _ in range(n)]
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]
