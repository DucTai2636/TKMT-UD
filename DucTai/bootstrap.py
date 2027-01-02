"""Bootstrap ghép cặp cho chênh lệch metric giữa 2 mô hình, và hiệu chỉnh Holm.

Cách dùng điển hình:

    wa = winkler_per_day(y, lo_a, hi_a)
    wb = winkler_per_day(y, lo_b, hi_b)
    res = compare(wa, wb, block_sampler(len(wa), 7), B=2000, seed=42)
    # res: diff, ci_lo, ci_hi, p (một phía: A tốt hơn B, tức diff < 0)

Trong đợt dùng ``cluster_sampler(episode_id)``; ngoài đợt và H4 dùng
``block_sampler(n, L)``.
"""

import numpy as np


def block_indices(n, block_len, rng, circular=False):
    """Moving block bootstrap: ghép các khối liên tiếp dài ``block_len`` đến đủ n chỉ số."""
    if n <= 0:
        raise ValueError("n phải dương")
    L = int(min(max(block_len, 1), n))
    n_blocks = int(np.ceil(n / L))
    if circular:
        starts = rng.integers(0, n, size=n_blocks)
        idx = (starts[:, None] + np.arange(L)) % n
    else:
        starts = rng.integers(0, n - L + 1, size=n_blocks)
        idx = starts[:, None] + np.arange(L)
    return idx.ravel()[:n]


def cluster_indices(groups, rng):
    """Bootstrap theo cụm: lấy có hoàn lại các cụm, ghép mọi ngày của cụm được chọn.

    ``groups`` là list các mảng chỉ số, mỗi mảng là các ngày của một đợt.
    """
    k = len(groups)
    if k == 0:
        raise ValueError("không có cụm nào")
    pick = rng.integers(0, k, size=k)
    return np.concatenate([groups[i] for i in pick])


def block_sampler(n, block_len, circular=False):
    return lambda rng: block_indices(n, block_len, rng, circular)


def cluster_sampler(cluster_ids):
    """Tạo sampler theo cụm từ mảng mã đợt theo ngày (cùng thứ tự với mảng loss)."""
    ids = np.asarray(cluster_ids)
    labels = np.unique(ids)
    groups = [np.flatnonzero(ids == lab) for lab in labels]
    return lambda rng: cluster_indices(groups, rng)


def _paired_arrays(loss_a, loss_b):
    a = np.asarray(loss_a, dtype=float)
    b = np.asarray(loss_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("loss_a và loss_b phải cùng kích thước")
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        raise ValueError("NaN của 2 mô hình không trùng ngày: hãy chấm trên tập ngày chung")
    return a, b


def paired_bootstrap(loss_a, loss_b, index_fn, B=2000, seed=0, stat=np.nanmean):
    """Trả về (chênh lệch quan sát, mảng B chênh lệch bootstrap) của stat(A) - stat(B).

    Cùng một bộ chỉ số được dùng cho cả A và B trong mỗi vòng (ghép cặp).
    """
    a, b = _paired_arrays(loss_a, loss_b)
    rng = np.random.default_rng(seed)
    observed = float(stat(a) - stat(b))
    boot = np.empty(B)
    for r in range(B):
        idx = index_fn(rng)
        boot[r] = stat(a[idx]) - stat(b[idx])
    return observed, boot


def percentile_ci(boot_stats, level=0.95):
    tail = (1.0 - level) / 2.0 * 100
    lo, hi = np.nanpercentile(boot_stats, [tail, 100 - tail])
    return float(lo), float(hi)


def bootstrap_pvalue(boot_stats, alternative="less"):
    """p-value từ phân phối bootstrap của chênh lệch.

    - "less":    H1 là diff < 0 (A tốt hơn B với metric càng nhỏ càng tốt)
    - "greater": H1 là diff > 0
    - "two-sided"
    Cộng 1 vào tử và mẫu để p không bao giờ bằng 0.
    """
    d = np.asarray(boot_stats, dtype=float)
    d = d[~np.isnan(d)]
    B = d.size
    p_less = (1 + np.sum(d >= 0)) / (B + 1)
    p_greater = (1 + np.sum(d <= 0)) / (B + 1)
    if alternative == "less":
        return float(p_less)
    if alternative == "greater":
        return float(p_greater)
    if alternative == "two-sided":
        return float(min(1.0, 2 * min(p_less, p_greater)))
    raise ValueError("alternative phải là 'less', 'greater' hoặc 'two-sided'")


def compare(loss_a, loss_b, index_fn, B=2000, seed=0, level=0.95,
            alternative="less", stat=np.nanmean):
    observed, boot = paired_bootstrap(loss_a, loss_b, index_fn, B=B, seed=seed, stat=stat)
    ci_lo, ci_hi = percentile_ci(boot, level)
    return {"diff": observed, "ci_lo": ci_lo, "ci_hi": ci_hi,
            "p": bootstrap_pvalue(boot, alternative), "B": B}


def holm(pvals, alpha=0.05):
    """Hiệu chỉnh Holm. Trả về (mảng bác bỏ, mảng p hiệu chỉnh) theo thứ tự ban đầu."""
    p = np.asarray(pvals, dtype=float)
    m = p.size
    order = np.argsort(p, kind="stable")
    factors = m - np.arange(m)
    adj_sorted = np.minimum(np.maximum.accumulate(p[order] * factors), 1.0)
    p_adj = np.empty(m)
    p_adj[order] = adj_sorted
    reject = p_adj <= alpha
    return reject, p_adj
