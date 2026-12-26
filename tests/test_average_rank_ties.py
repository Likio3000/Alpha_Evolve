import numpy as np
import pytest

from alpha_evolve.backtesting.core import _scale_signal_cross_sectionally
from alpha_evolve.utils.stats import average_rank_ties


@pytest.mark.parametrize(
    "values, expected",
    [
        ([], []),
        ([8], [0]),
        ([9, 4, 2, 5], [3, 1, 0, 2]),
        ([2, 2, 2, 2], [1.5] * 4),
        ([9, 0, 9, 0, 3, 9], [4, 0.5, 4, 0.5, 2, 4]),
        ([np.inf, np.nan, -np.inf, np.nan, np.inf], [1.5, 3, 0, 4, 1.5]),
    ],
)
def test_average_ranks(values, expected):
    x = np.array(values)
    ranks = average_rank_ties(x)
    assert ranks.dtype == float
    np.testing.assert_array_equal(ranks, expected)
    np.testing.assert_array_equal(x, values)


def test_rank_scaling_keeps_invalid_signal_cleanup_and_tie_weights():
    values = np.array([3, np.nan, -1, np.inf, 3, 0])
    expected = np.array([4.5, 2, 0, 2, 4.5, 2]) / (5 + 1e-9) * 2 - 1
    np.testing.assert_array_equal(
        _scale_signal_cross_sectionally(values, "rank"), expected
    )
