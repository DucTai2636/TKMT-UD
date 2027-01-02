"""Metric cho dự báo khoảng và dự báo phân phối.

Mỗi metric có 2 tầng:
- hàm ``*_per_day`` trả về mảng, mỗi ngày một giá trị (dùng cho bootstrap);
- hàm tổng hợp lấy trung bình bỏ qua NaN.

Quy ước: ngày có ``y`` là NaN (thiếu target) cho giá trị NaN ở mọi hàm theo ngày,
nên tự động bị loại khỏi các hàm tổng hợp.
"""

import numpy as np


def _arr(x):
    return np.asarray(x, dtype=float)


def _check_interval(lo, hi):
    lo, hi = _arr(lo), _arr(hi)
    if lo.shape != hi.shape:
        raise ValueError(f"lo và hi khác kích thước: {lo.shape} vs {hi.shape}")
    bad = lo > hi
    if np.any(bad):
        raise ValueError(f"{int(bad.sum())} ngày có lo > hi")
    return lo, hi


def coverage_per_day(y, lo, hi):
    y = _arr(y)
    lo, hi = _check_interval(lo, hi)
    cov = ((y >= lo) & (y <= hi)).astype(float)
    cov[np.isnan(y)] = np.nan
    return cov


def picp(y, lo, hi):
    return float(np.nanmean(coverage_per_day(y, lo, hi)))


def undercoverage(y, lo, hi):
    return 1.0 - picp(y, lo, hi)


def width_per_day(lo, hi, y=None):
    lo, hi = _check_interval(lo, hi)
    w = hi - lo
    if y is not None:
        w = w.copy()
        w[np.isnan(_arr(y))] = np.nan
    return w


def mpiw(lo, hi, y=None):
    return float(np.nanmean(width_per_day(lo, hi, y)))


def winkler_per_day(y, lo, hi, alpha=0.1):
    if not 0 < alpha < 1:
        raise ValueError("alpha phải nằm trong (0, 1)")
    y = _arr(y)
    lo, hi = _check_interval(lo, hi)
    penalty = (2.0 / alpha) * (np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0))
    score = (hi - lo) + penalty
    score[np.isnan(y)] = np.nan
    return score


def winkler(y, lo, hi, alpha=0.1):
    return float(np.nanmean(winkler_per_day(y, lo, hi, alpha)))


def crps_per_day(y, samples):
    """CRPS từ mẫu, dạng năng lượng: E|X - y| - 0.5 * E|X - X'|.

    ``samples`` có dạng (số ngày, S). Số hạng E|X - X'| tính bằng mẫu đã sắp
    xếp trong O(S log S): sum_{i,j} |x_i - x_j| = 2 * sum_i (2i - S - 1) x_(i),
    với i = 1..S. Kết quả khớp ``properscoring.crps_ensemble``.
    """
    y = _arr(y)
    x = _arr(samples)
    if x.ndim == 1:
        x = x[None, :]
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"số ngày của samples ({x.shape[0]}) khác y ({y.shape[0]})")
    S = x.shape[1]
    term1 = np.mean(np.abs(x - y[:, None]), axis=1)
    xs = np.sort(x, axis=1)
    w = 2.0 * np.arange(1, S + 1) - S - 1
    term2 = 2.0 * (xs @ w) / S**2
    crps = term1 - 0.5 * term2
    crps[np.isnan(y)] = np.nan
    return crps


def crps(y, samples):
    return float(np.nanmean(crps_per_day(y, samples)))


def abs_error_per_day(y, y_hat):
    return np.abs(_arr(y) - _arr(y_hat))


def mae(y, y_hat):
    return float(np.nanmean(abs_error_per_day(y, y_hat)))
