import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] ))
from bootstrap import (block_indices, cluster_sampler, block_sampler, paired_bootstrap,
                       percentile_ci, bootstrap_pvalue, compare)


@pytest.mark.parametrize("circular", [False, True])
def test_b1_block_indices_length_and_range(circular):
    idx = block_indices(100, 7, np.random.default_rng(0), circular=circular)
    assert idx.shape == (100,)
    assert idx.min() >= 0 and idx.max() <= 99


def test_b2_blocks_are_contiguous():
    idx = block_indices(98, 7, np.random.default_rng(0))
    for block in idx.reshape(-1, 7):
        np.testing.assert_array_equal(np.diff(block), 1)


def test_b3_same_seed_same_result():
    a = paired_bootstrap(np.arange(50.0), np.zeros(50), block_sampler(50, 5), B=100, seed=7)[1]
    b = paired_bootstrap(np.arange(50.0), np.zeros(50), block_sampler(50, 5), B=100, seed=7)[1]
    np.testing.assert_array_equal(a, b)


def test_b4_constant_shift():
    rng = np.random.default_rng(0)
    lb = rng.normal(size=60)
    obs, boot = paired_bootstrap(lb + 3, lb, block_sampler(60, 7), B=300, seed=1)
    assert obs == pytest.approx(3)
    np.testing.assert_allclose(boot, 3)
    assert percentile_ci(boot) == pytest.approx((3, 3))


def test_b5_identical_models():
    x = np.random.default_rng(0).normal(size=40)
    res = compare(x, x, block_sampler(40, 7), B=200, seed=0)
    assert res["diff"] == 0 and res["ci_lo"] == 0 and res["ci_hi"] == 0
    assert res["p"] == pytest.approx(1.0)


def test_b6_single_cluster():
    ids = np.array([1, 1, 1, 1])
    sampler = cluster_sampler(ids)
    rng = np.random.default_rng(0)
    for _ in range(20):
        np.testing.assert_array_equal(np.sort(sampler(rng)), [0, 1, 2, 3])


def test_b7_clusters_stay_intact():
    ids = np.array([0, 0, 0, 1, 1, 1, 1, 1, 2, 2])
    groups = {0: [0, 1, 2], 1: [3, 4, 5, 6, 7], 2: [8, 9]}
    sampler = cluster_sampler(ids)
    rng = np.random.default_rng(3)
    for _ in range(50):
        idx = list(sampler(rng))
        pos = 0
        n_clusters = 0
        while pos < len(idx):
            cid = ids[idx[pos]]
            size = len(groups[cid])
            assert idx[pos:pos + size] == groups[cid]
            pos += size
            n_clusters += 1
        assert n_clusters == 3


def test_paired_rejects_mismatched_nan():
    with pytest.raises(ValueError):
        paired_bootstrap([1.0, np.nan], [1.0, 2.0], block_sampler(2, 1), B=10)


@pytest.mark.slow
def test_b8_ci_covers_zero_under_null():
    rng = np.random.default_rng(123)
    n, reps, hits = 200, 200, 0
    for r in range(reps):
        a = rng.normal(size=n)
        b = rng.normal(size=n)
        res = compare(a, b, block_sampler(n, 7), B=500, seed=r)
        hits += res["ci_lo"] <= 0 <= res["ci_hi"]
    assert 0.88 <= hits / reps <= 0.99


def test_b9_clearly_better_model_small_p():
    rng = np.random.default_rng(5)
    base = rng.normal(20, 3, size=120)
    res = compare(base - 5 + rng.normal(0, 0.5, 120), base, block_sampler(120, 7), B=1000, seed=0)
    assert res["p"] < 0.01
    assert res["ci_hi"] < 0


def test_pvalue_directions():
    boot = np.array([-3.0, -2.0, -1.0, 1.0])
    assert bootstrap_pvalue(boot, "less") == pytest.approx(2 / 5)
    assert bootstrap_pvalue(boot, "greater") == pytest.approx(4 / 5)
    assert bootstrap_pvalue(boot, "two-sided") == pytest.approx(0.8)
