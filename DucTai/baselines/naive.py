"""Persistence và Seasonal Naive, khoảng 90% lấy từ phân vị phần dư trên train."""

import numpy as np
import pandas as pd

from data import TARGET

ALPHA = 0.1
SEASON_COL = "pm25_t_minus_6"


def add_season_col(df):
    """Thêm cột y(t-6), tức giá trị cùng thứ tuần trước của ngày cần dự báo t+1.

    ``df`` phải đã reindex theo lịch liên tục (``data.load_station``) để shift(6)
    đúng là 6 ngày.
    """
    df = df.copy()
    df[SEASON_COL] = df["pm25_daily_mean"].shift(6)
    return df


def _residual_interval(train, test, point_col):
    resid = train[TARGET] - train[point_col]
    resid = resid.dropna()
    if len(resid) < 10:
        raise ValueError(f"quá ít phần dư hợp lệ trên train ({len(resid)}) để lấy phân vị")
    q_lo, q_hi = np.quantile(resid, [ALPHA / 2, 1 - ALPHA / 2])
    y_hat = test[point_col].to_numpy(dtype=float)
    return pd.DataFrame({
        "date": test["date"].to_numpy(),
        "y_true": test[TARGET].to_numpy(dtype=float),
        "y_hat": y_hat,
        "lo90": y_hat + q_lo,
        "hi90": y_hat + q_hi,
    })


def persistence(train, test):
    """ŷ(t+1) = y(t)."""
    return _residual_interval(train, test, "pm25_daily_mean")


def seasonal_naive(train, test):
    """ŷ(t+1) = y(t+1-7) = y(t-6)."""
    if SEASON_COL not in train or SEASON_COL not in test:
        raise KeyError(f"thiếu cột {SEASON_COL}: gọi add_season_col(df) trước khi chia fold")
    return _residual_interval(train, test, SEASON_COL)
