import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import TARGET
from baselines.naive import persistence, seasonal_naive, add_season_col


def _fake(n=60, seed=0):
    rng = np.random.default_rng(seed)
    y = 30 + np.cumsum(rng.normal(0, 2, n + 1))
    return pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=n, freq="D"),
        "pm25_daily_mean": y[:-1],
        TARGET: y[1:],
    })


def test_persistence_point_is_today():
    df = _fake()
    out = persistence(df.iloc[:40], df.iloc[40:])
    np.testing.assert_allclose(out["y_hat"], df["pm25_daily_mean"].iloc[40:])
    assert (out["lo90"] <= out["hi90"]).all()


def test_interval_uses_train_only():
    df = _fake()
    a = persistence(df.iloc[:40], df.iloc[40:])
    df2 = df.copy()
    df2.loc[40:, TARGET] += 1000
    b = persistence(df2.iloc[:40], df2.iloc[40:])
    np.testing.assert_allclose(a["hi90"] - a["y_hat"], b["hi90"] - b["y_hat"])


def test_residual_quantiles_on_train():
    df = _fake()
    tr = df.iloc[:40]
    out = persistence(tr, df.iloc[40:])
    resid = tr[TARGET] - tr["pm25_daily_mean"]
    q5, q95 = np.quantile(resid, [0.05, 0.95])
    np.testing.assert_allclose(out["lo90"] - out["y_hat"], q5)
    np.testing.assert_allclose(out["hi90"] - out["y_hat"], q95)


def test_seasonal_naive_uses_value_six_days_before():
    df = add_season_col(_fake())
    out = seasonal_naive(df.iloc[:40], df.iloc[40:])
    np.testing.assert_allclose(out["y_hat"], df["pm25_daily_mean"].iloc[34:54].to_numpy())


def test_seasonal_naive_requires_column():
    df = _fake()
    with pytest.raises(KeyError):
        seasonal_naive(df.iloc[:40], df.iloc[40:])


def test_sarimax_smoke():
    pytest.importorskip("statsmodels")
    from baselines.sarimax import sarimax, EXOG
    rng = np.random.default_rng(1)
    df = _fake(120)
    for c in EXOG:
        df[c] = rng.normal(size=len(df))
    out = sarimax(df.iloc[:90], df.iloc[90:])
    assert len(out) == 30
    assert out[["y_hat", "lo90", "hi90"]].notna().all().all()
    assert (out["lo90"] <= out["y_hat"]).all() and (out["y_hat"] <= out["hi90"]).all()
