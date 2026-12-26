"""Chấm điểm mọi file dự báo trong preds/ trên tập ngày chung của từng trạm.

Cách chạy (đứng trong thư mục DucTai):
    python evaluate.py              # mặc định split = backtest
    python evaluate.py backtest

Đầu ra: in bảng ra màn hình và ghi results/<split>_scores.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import undercoverage, winkler, mpiw, mae

ROOT = Path(__file__).resolve().parent
PRED_DIR = ROOT / "preds"
RES_DIR = ROOT / "results"
ALPHA = 0.1


def load_preds(split):
    frames = {}
    for path in sorted(PRED_DIR.glob(f"*_{split}.csv")):
        model, station = path.stem[: -len(split) - 1].rsplit("_", 1)
        d = pd.read_csv(path, parse_dates=["date"])
        frames.setdefault(station, {})[model] = d.set_index("date")
    return frames


def common_days(preds):
    """Ngày có y_true và mọi mô hình đều có y_hat, lo90, hi90."""
    ok = pd.concat({m: d[["y_true", "y_hat", "lo90", "hi90"]].notna().all(axis=1)
                    for m, d in preds.items()}, axis=1)
    ok = ok.fillna(False).astype(bool).all(axis=1)
    return ok[ok].index


def score(preds):
    days = common_days(preds)
    rows = []
    for model, d in preds.items():
        s = d.loc[days]
        y, lo, hi, yh = s["y_true"], s["lo90"], s["hi90"], s["y_hat"]
        rows.append({
            "model": model,
            "n_ngay": len(s),
            "1-PICP": undercoverage(y, lo, hi),
            "Winkler": winkler(y, lo, hi, alpha=ALPHA),
            "MPIW": mpiw(lo, hi),
            "MAE": mae(y, yh),
        })
    return pd.DataFrame(rows).sort_values("Winkler").reset_index(drop=True)


def main(split="backtest"):
    frames = load_preds(split)
    if not frames:
        sys.exit(f"Không thấy file *_{split}.csv trong {PRED_DIR}")
    RES_DIR.mkdir(exist_ok=True)
    tables = []
    for station, preds in frames.items():
        tab = score(preds)
        tab.insert(0, "station", station)
        tables.append(tab)
        print(f"\n=== {station} ({split}) – {tab['n_ngay'].iloc[0]} ngày chung ===")
        print(tab.drop(columns="station").round(3).to_string(index=False))
    out = pd.concat(tables, ignore_index=True)
    out.to_csv(RES_DIR / f"{split}_scores.csv", index=False)
    print(f"\nĐã ghi {RES_DIR / f'{split}_scores.csv'}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
