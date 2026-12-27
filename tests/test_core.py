import numpy as np
import pandas as pd

from intent_classifier.data import clean_train
from intent_classifier.metrics import choose_threshold, paired_bootstrap, triage_scores


def test_clean_train_drops_duplicates_and_test_leakage():
    train = pd.DataFrame({"text": ["Lost my card!", "lost my card", "Top up failed", "Hi there"]})
    test = pd.DataFrame({"text": ["top up  FAILED?"]})
    assert clean_train(train, test)["text"].tolist() == ["Lost my card!", "Hi there"]


def test_choose_threshold_is_lowest_that_meets_target():
    probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.6, 0.4]])
    y = [0, 0, 1, 0]  # the 0.7 prediction is wrong
    threshold = choose_threshold(y, probs, 1.0)
    assert threshold == 0.8
    assert triage_scores(y, probs, threshold) == {
        "threshold": 0.8,
        "coverage": 0.5,
        "accepted_accuracy": 1.0,
    }


def test_choose_threshold_unreachable_target():
    assert choose_threshold([1], np.array([[0.9, 0.1]]), 0.97) == 1.0


def test_paired_bootstrap_sign():
    low, high = paired_bootstrap([1] * 50, [0] * 50, [1] * 50, n=100)
    assert low == high == 1.0
