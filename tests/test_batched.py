import numpy as np
import pytest

from netcal.metrics import ACE, ECE, MCE


@pytest.mark.parametrize("metric", [ACE, ECE, MCE])
@pytest.mark.parametrize("nx,ny", [(1, 2), (2, 1), (0, 1), (1, 0)])
def test_mismatched_batches(metric, nx, ny):
    x = np.array([0.1, 0.8])
    y = np.array([0, 1])
    with pytest.raises(ValueError, match="same number of batches"):
        metric().measure([x] * nx, (y,) * ny, batched=True)


@pytest.mark.parametrize("metric", [ACE, ECE, MCE])
def test_matching_batches(metric):
    x = np.array([0.1, 0.8])
    y = np.array([0, 1])
    score = metric()
    assert score.measure([x, x], (y, y), batched=True) == pytest.approx(score.measure(x, y))
