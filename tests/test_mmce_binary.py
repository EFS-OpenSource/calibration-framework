import numpy as np
import pytest

from netcal.metrics import MMCE


@pytest.mark.parametrize("probabilities, labels", [
    ([0.0, 1.0], [0, 1]),
    ([0.1, 0.7, 0.5, 0.9], [1, 1, 0, 0]),
    ([0.2, 0.4, 0.8], [0, 1, 1]),
])
@pytest.mark.parametrize("one_hot", [False, True])
def test_binary_probabilities_match_two_column_representation(probabilities, labels, one_hot):
    probabilities = np.asarray(probabilities)
    labels = np.asarray(labels)
    if one_hot:
        labels = np.eye(2)[labels]
    two_column = np.column_stack((1 - probabilities, probabilities))

    metric = MMCE()
    assert metric.measure(probabilities, labels) == pytest.approx(metric.measure(two_column, labels))


def test_perfect_binary_predictions_have_zero_error():
    assert MMCE().measure(np.array([0.0, 1.0]), np.array([0, 1])) == pytest.approx(0.0)


def test_batched_binary_predictions_match_two_column_representation():
    predictions = [np.array([0.1, 0.7]), np.array([0.3, 0.8])]
    labels = [np.array([0, 1]), np.array([1, 1])]
    two_column = [np.column_stack((1 - p, p)) for p in predictions]

    metric = MMCE()
    assert metric.measure(predictions, labels, batched=True) == pytest.approx(
        metric.measure(two_column, labels, batched=True)
    )
