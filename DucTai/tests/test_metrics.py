import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] ))
from metrics import (coverage_per_day, picp, undercoverage, mpiw, width_per_day,
                     winkler_per_day, winkler, crps_per_day, crps, mae)

Y = [1, 5, 10]
LO = [0, 0, 0]
HI = [4, 4, 12]


def test_m1_coverage():
    np.testing.assert_array_equal(coverage_per_day(Y, LO, HI), [1, 0, 1])
    assert picp(Y, LO, HI) == pytest.approx(2 / 3)
    assert undercoverage(Y, LO, HI) == pytest.approx(1 / 3)


def test_m2_mpiw():
    assert mpiw(LO, HI) == pytest.approx(20 / 3)


def test_m3_winkler_upper_miss():
    np.testing.assert_allclose(winkler_per_day(Y, LO, HI, alpha=0.1), [4, 24, 12])
    assert winkler(Y, LO, HI, alpha=0.1) == pytest.approx(40 / 3)


def test_m4_winkler_lower_miss():
    assert winkler([10], [12], [20], alpha=0.1) == pytest.approx(48)


def test_m5_crps_constant_samples():
    assert crps([5], np.full((1, 100), 3.0)) == pytest.approx(2.0)


def test_m6_crps_two_points():
    assert crps([0], [[0.0, 1.0]]) == pytest.approx(0.25)


def test_m7_lo_greater_than_hi_raises():
    with pytest.raises(ValueError):
        winkler([1], [5], [2])
    with pytest.raises(ValueError):
        coverage_per_day([1], [5], [2])


def test_m8_nan_target_is_ignored():
    y = [1, np.nan, 10]
    assert np.isnan(coverage_per_day(y, LO, HI)[1])
    assert np.isnan(winkler_per_day(y, LO, HI)[1])
    assert picp(y, LO, HI) == pytest.approx(1.0)
    assert winkler(y, LO, HI) == pytest.approx(8.0)
    assert mpiw(LO, HI, y) == pytest.approx(8.0)
    assert mae([1, np.nan, 3], [2, 0, 3]) == pytest.approx(0.5)


def test_crps_sorted_matches_brute_force():
    rng = np.random.default_rng(0)
    y = rng.normal(30, 10, size=20)
    s = rng.gamma(5, 6, size=(20, 300))
    brute = (np.abs(s - y[:, None]).mean(1)
             - 0.5 * np.abs(s[:, :, None] - s[:, None, :]).mean((1, 2)))
    np.testing.assert_allclose(crps_per_day(y, s), brute, rtol=1e-10)


def test_crps_matches_properscoring():
    ps = pytest.importorskip("properscoring")
    rng = np.random.default_rng(1)
    y = rng.normal(30, 10, size=50)
    s = rng.normal(30, 12, size=(50, 500))
    np.testing.assert_allclose(crps_per_day(y, s), ps.crps_ensemble(y, s), rtol=1e-8)


def test_crps_close_to_normal_closed_form():
    from scipy import stats
    rng = np.random.default_rng(2)
    mu, sd, y = 0.0, 1.0, 0.7
    z = (y - mu) / sd
    exact = sd * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))
    approx = crps([y], rng.normal(mu, sd, size=(1, 20000)))
    assert approx == pytest.approx(exact, abs=0.01)
