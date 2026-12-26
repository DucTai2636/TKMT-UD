"""Chạy 3 baseline bằng backtest rolling-origin trên train/dev của 2 trạm.

Cách chạy (đứng trong thư mục DucTai):
    python run_baselines.py                 # cả 3 baseline
    python run_baselines.py persistence     # chỉ một số baseline

Đầu ra: preds/<model>_<station>_backtest.csv
    cột: date, station_id, fold, y_true, y_hat, lo90, hi90
"""

import sys
import time
from pathlib import Path

import pandas as pd

from data import STATIONS, load_station, make_folds
from baselines import MODELS
from baselines.naive import add_season_col

STEP = 30
MIN_TRAIN = 180
OUT_DIR = Path(__file__).resolve().parent / "preds"


def run(model_name, station):
    model = MODELS[model_name]
    df = add_season_col(load_station(station, "train"))
    folds = make_folds(df, step=STEP, min_train=MIN_TRAIN)
    parts = []
    for k, (tr, te) in enumerate(folds, 1):
        pred = model(df.iloc[tr], df.iloc[te])
        pred.insert(1, "station_id", station)
        pred.insert(2, "fold", k)
        parts.append(pred)
    out = pd.concat(parts, ignore_index=True)
    bad = (out["lo90"] > out["hi90"]).sum()
    if bad:
        raise ValueError(f"{model_name}/{station}: {bad} ngày có lo90 > hi90")
    return out, len(folds)


def main(models):
    OUT_DIR.mkdir(exist_ok=True)
    for station in STATIONS:
        for name in models:
            t0 = time.time()
            out, n_folds = run(name, station)
            path = OUT_DIR / f"{name}_{station}_backtest.csv"
            out.to_csv(path, index=False)
            print(f"{name:15s} {station:5s} {n_folds:2d} fold  {len(out):4d} ngày  "
                  f"{time.time() - t0:5.1f}s  -> {path.name}")


if __name__ == "__main__":
    chosen = sys.argv[1:] or list(MODELS)
    unknown = set(chosen) - set(MODELS)
    if unknown:
        sys.exit(f"Không có baseline: {', '.join(sorted(unknown))}. Chọn trong: {', '.join(MODELS)}")
    main(chosen)
