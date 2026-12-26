import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
BASE_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR = BASE_DIR / "processed"
GOLDEN_PATH = BASE_DIR / "golden_test_100.csv"
TARGET = "target_pm25_next_day"
PM25_LIMIT = 50

FEATURES_COMMON = [
    "pm25_daily_mean", "pm25_lag_1", "pm25_lag_2", "pm25_lag_3",
    "pm25_roll_mean_3d", "pm25_roll_std_3d", "pm25_cams_ref_mean",
    "temp_mean", "rh_mean", "rain_sum", "wind_speed_mean", "wind_sin", "wind_cos",
    "month", "day_of_week", "day_of_year",
]

STATIONS = {
    "hn": {
        "id": 2161292,
        "train": "hn_2161292_train_dev_fixed.csv",
        "test": "hn_2161292_test_frozen_fixed.csv",
        "features": FEATURES_COMMON,
    },
    "cmt8": {
        "id": 3276359,
        "train": "cmt8_3276359_train_dev.csv",
        "test": "cmt8_3276359_test_frozen.csv",
        "features": FEATURES_COMMON + ["blh_mean", "blh_min"],
    },
}


def load_station(station, split="train"):
    cfg = STATIONS[station]
    df = pd.read_csv(DATA_DIR / cfg[split])
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    df = df.sort_values("date").reset_index(drop=True)

    dup = df["date"].duplicated().sum()
    if dup:
        raise ValueError(f"{station}/{split}: {dup} ngày bị trùng")

    full = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    df = df.set_index("date").reindex(full).rename_axis("date").reset_index()
    df["station"] = station
    return df


def split_train_dev(df, dev_frac=0.2):
    cut = int(len(df) * (1 - dev_frac))
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


def make_folds(df, first_test_start=None, step=30, min_train=180):
    dates = df["date"]
    start = pd.Timestamp(first_test_start) if first_test_start else dates.iloc[min_train]
    folds = []
    while start <= dates.iloc[-1]:
        end = start + pd.Timedelta(days=step)
        tr = np.where(dates < start)[0]
        te = np.where((dates >= start) & (dates < end))[0]
        if len(te):
            folds.append((tr, te))
        start = end
    return folds


def load_golden(label_col="final_episode_label"):
    g = pd.read_csv(GOLDEN_PATH)
    g["date"] = pd.to_datetime(g["date"]).dt.tz_localize(None).dt.normalize()
    g = g.sort_values(["station_id", "date"]).reset_index(drop=True)

    in_ep = g[label_col].eq("trong_dot")
    new_run = in_ep & ~(in_ep.shift(fill_value=False)
                        & g["station_id"].eq(g["station_id"].shift())
                        & g["date"].diff().dt.days.eq(1))
    g["episode_id"] = np.where(in_ep, new_run.cumsum(), np.nan)
    return g


def get_xy(df, features):
    X = df[features]
    y = df[TARGET]
    return X, y, y.notna().to_numpy()