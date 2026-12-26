import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] ))
from bootstrap import holm


@pytest.mark.parametrize("p, rej, adj", [
    ([0.01, 0.04, 0.03, 0.005], [True, False, False, True], [0.03, 0.06, 0.06, 0.02]),
    ([0.5], [False], [0.5]),
    ([0.001, 0.001, 0.001], [True, True, True], [0.003, 0.003, 0.003]),
    ([0.9, 0.8], [False, False], [1.0, 1.0]),
])
def test_holm_textbook_cases(p, rej, adj):
    r, a = holm(p, alpha=0.05)
    np.testing.assert_array_equal(r, rej)
    np.testing.assert_allclose(a, adj)


def test_holm_matches_statsmodels():
    multitest = pytest.importorskip("statsmodels.stats.multitest")
    p = np.random.default_rng(0).uniform(0, 0.2, size=10)
    r, a = holm(p, alpha=0.05)
    r2, a2, _, _ = multitest.multipletests(p, alpha=0.05, method="holm")
    np.testing.assert_array_equal(r, r2)
    np.testing.assert_allclose(a, a2)


def test_holm_adjusted_is_monotone_in_sorted_order():
    p = np.random.default_rng(1).uniform(size=12)
    _, a = holm(p)
    assert np.all(np.diff(a[np.argsort(p)]) >= -1e-15)
