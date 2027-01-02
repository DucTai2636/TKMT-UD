"""SARIMAX: hồi quy target ngày t+1 theo khí tượng và CAMS ngày t, sai số ARMA.

- endog = target_pm25_next_day (= y(t+1)). Phần AR trên endog chính là dùng y(t),
  y(t-1), ... nên không cần đưa pm25 vào exog.
- Bậc (p, q) chọn theo AIC trên train của fold, trong một lưới nhỏ cố định.
- Dự báo test là one-step-ahead với tham số cố định của train: ngày t+1 chỉ dùng
  quan sát tới ngày t (target của ngày t-1 = y(t) đã biết tại thời điểm dự báo).
- Khoảng 90% lấy từ conf_int(alpha=0.1) của statsmodels (giả định sai số chuẩn).
"""

import warnings

import numpy as np
import pandas as pd

from data import TARGET

ALPHA = 0.1
EXOG = ["pm25_cams_ref_mean", "temp_mean", "rh_mean", "rain_sum",
        "wind_speed_mean", "wind_sin", "wind_cos"]
ORDERS = [(1, 0, 0), (2, 0, 0), (1, 0, 1)]


def _exog(df, fill_values):
    X = df[EXOG].astype(float)
    return X.fillna(fill_values)


def _fit_best(endog, exog):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    best = None
    for order in ORDERS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                mod = SARIMAX(endog, exog=exog, order=order, trend="c",
                              enforce_stationarity=True, enforce_invertibility=True)
                res = mod.fit(disp=False, maxiter=200)
            except Exception:
                continue
        if np.isfinite(res.aic) and (best is None or res.aic < best.aic):
            best = res
    if best is None:
        raise RuntimeError("SARIMAX không fit được với bậc nào")
    return best


def sarimax(train, test):
    fill = train[EXOG].mean()
    y_tr = train[TARGET].astype(float).to_numpy()
    X_tr = _exog(train, fill)
    res = _fit_best(y_tr, X_tr.to_numpy())

    y_all = np.concatenate([y_tr, test[TARGET].astype(float).to_numpy()])
    X_all = np.vstack([X_tr.to_numpy(), _exog(test, fill).to_numpy()])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res_all = res.apply(y_all, exog=X_all, refit=False)
        pred = res_all.get_prediction(start=len(y_tr), end=len(y_all) - 1, dynamic=False)
    mean = np.asarray(pred.predicted_mean, dtype=float)
    ci = np.asarray(pred.conf_int(alpha=ALPHA), dtype=float)

    out = pd.DataFrame({
        "date": test["date"].to_numpy(),
        "y_true": test[TARGET].to_numpy(dtype=float),
        "y_hat": mean,
        "lo90": ci[:, 0],
        "hi90": ci[:, 1],
    })
    out.attrs["order"] = res.model.order
    return out
