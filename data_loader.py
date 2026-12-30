from dataclasses import dataclass
from pathlib import Path
import sqlite3
from typing import Iterator, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# ==============================================================================
# 1. CẤU HÌNH ĐƯỜNG DẪN & KHÓA CỨNG DANH SÁCH ĐẶC TRƯNG GIAI ĐOẠN 3
# ==============================================================================
DATA_DIR = Path("data/processed")
DB_PATH = DATA_DIR / "air_quality_de7_daily.db"
RESULTS_DIR = Path("results")
PM25_LIMIT = 50.0  # QCVN 05:2023/BTNMT – trung bình 24h (µg/m³)

# Khóa cứng 17 biến đầu vào X_t cho TP.HCM (bỏ pm25_lag_7 để bảo toàn 284 mẫu Train/Dev)
FEATURES_HCM: List[str] = [
    "pm25_daily_mean",
    "pm25_lag_1",
    "pm25_lag_2",
    "pm25_lag_3",
    "pm25_roll_mean_3d",
    "pm25_roll_std_3d",
    "pm25_cams_ref_mean",
    "temp_mean",
    "rh_mean",
    "rain_sum",
    "wind_speed_mean",
    "wind_sin",
    "wind_cos",
    "blh_mean",
    "blh_min",
    "month",
    "day_of_week",
]

# Khóa cứng 15 biến đầu vào X_t cho Hà Nội (bỏ pm25_lag_7 và blh_* để bảo toàn 400 mẫu Train/Dev)
FEATURES_HN: List[str] = [c for c in FEATURES_HCM if not c.startswith("blh_")]

# Danh sách biến cho Trục 2 (Mixture BART ngoại sinh & Baseline phát hiện lỗi cảm biến)
ANOMALY_FEATURES_HCM: List[str] = [
    "pm25_daily_mean",
    "pm25_cams_ref_mean",
    "bias",
    "st_jump",
    "cams_jump",
    "wind_speed_mean",
    "rain_sum",
    "temp_mean",
    "rh_mean",
    "valid_hours",
    "blh_min",
]
ANOMALY_FEATURES_HN: List[str] = [c for c in ANOMALY_FEATURES_HCM if c != "blh_min"]

STATION_CONFIGS = {
    "hcm": {
        "location_id": 3276359,
        "prefix": "cmt8_3276359",
        "station_label": "CMT8 (TP.HCM)",
        "forecast_features": FEATURES_HCM,
        "anomaly_features": ANOMALY_FEATURES_HCM,
        "expected_forecast_counts": (284, 364),
        "expected_anomaly_counts": (320, 365),
    },
    "hn": {
        "location_id": 2161292,
        "prefix": "hn_2161292",
        "station_label": "Lưu Quang Vũ (Hà Nội)",
        "forecast_features": FEATURES_HN,
        "anomaly_features": ANOMALY_FEATURES_HN,
        "expected_forecast_counts": (400, 105),
        "expected_anomaly_counts": (477, 115),
    },
}

STATION_ALIASES = {
    "hcm": "hcm",
    "cmt8": "hcm",
    "3276359": "hcm",
    "hn": "hn",
    "hanoi": "hn",
    "2161292": "hn",
}

# ==============================================================================
# 2. HỢP ĐỒNG LƯỢC ĐỒ ĐẦU RA (RESULTS SCHEMA CONTRACT CHO GIAI ĐOẠN 4)
# ==============================================================================
OUTPUT_SCHEMAS = {
    "golden_t1": [
        "noise_level",
        "sample_id",
        "y_clean",
        "y_noisy",
        "model_name",
        "y_pred",
        "pi_lower_90",
        "pi_upper_90",
    ],
    "station_forecast": [
        "station",
        "date",
        "y_true",
        "env_flag",
        "quality_flag",
        "model_name",
        "y_pred",
        "pi_lower_90",
        "pi_upper_90",
    ],
    "golden_t2": [
        "scenario",
        "timestamp_idx",
        "y_true",
        "y_obs",
        "is_error_true",
        "model_name",
        "error_prob",
        "is_error_pred",
    ],
    "station_anomaly": [
        "station",
        "date",
        "pm25_daily_mean",
        "quality_flag",
        "env_flag",
        "model_name",
        "error_prob",
        "is_error_pred",
    ],
}


@dataclass
class ForecastDataset:
    """Gói dữ liệu chuẩn cho Người 1 (Trục Dự báo Điểm & Khoảng Bất Định)."""

    station: str
    station_label: str
    feature_names: List[str]
    X_train: np.ndarray
    y_train: np.ndarray
    meta_train: pd.DataFrame
    X_test: np.ndarray
    y_test: np.ndarray
    meta_test: pd.DataFrame
    scaler: Optional[StandardScaler] = None


@dataclass
class AnomalyDataset:
    """Gói dữ liệu chuẩn cho Người 2 (Trục Phát hiện Lỗi Cảm biến & Tách Nhiễu)."""

    station: str
    station_label: str
    feature_names: List[str]
    X_train: np.ndarray
    y_obs_train: np.ndarray
    y_error_train: np.ndarray
    meta_train: pd.DataFrame
    X_test: np.ndarray
    y_obs_test: np.ndarray
    y_error_test: np.ndarray
    meta_test: pd.DataFrame
    scaler: Optional[StandardScaler] = None


def _resolve_station(station: str) -> str:
    key = STATION_ALIASES.get(str(station).strip().lower())
    if key is None:
        raise ValueError(f"Trạm '{station}' không hợp lệ. Chọn một trong: {list(STATION_ALIASES.keys())}")
    return key


def _read_split_tables(prefix: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Đọc tập train_dev và test_frozen từ CSV (hoặc fallback sang SQLite)."""
    train_name = f"{prefix}_train_dev_patched_labeled"
    test_name = f"{prefix}_test_frozen_patched_labeled"
    train_csv = DATA_DIR / f"{train_name}.csv"
    test_csv = DATA_DIR / f"{test_name}.csv"

    if train_csv.exists() and test_csv.exists():
        df_tr = pd.read_csv(train_csv)
        df_te = pd.read_csv(test_csv)
    elif DB_PATH.exists():
        with sqlite3.connect(DB_PATH) as conn:
            df_tr = pd.read_sql_query(f"SELECT * FROM {train_name}", conn)
            df_te = pd.read_sql_query(f"SELECT * FROM {test_name}", conn)
    else:
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu đã gán nhãn tại {DATA_DIR}. Hãy chạy label_and_patch_daily.py trước!"
        )

    df_tr = df_tr.sort_values("date").reset_index(drop=True)
    df_te = df_te.sort_values("date").reset_index(drop=True)

    # Kiểm tra bất biến khóa rò rỉ biên 1 ngày ở dòng cuối train_dev
    if len(df_tr) > 0 and pd.notna(df_tr.iloc[-1]["target_pm25_next_day"]):
        raise RuntimeError(
            f"CẢNH BÁO RÒ RỈ BIÊN: Dòng cuối của {train_name} vẫn còn target_pm25_next_day != NaN!"
        )
    return df_tr, df_te


def load_forecast_data(station: str = "hcm", scale: bool = False) -> ForecastDataset:
    """
    Nạp dữ liệu chuẩn cho Người 1 (Dự báo target_pm25_next_day & Khoảng bất định).
    - Giữ nguyên cả các dòng có quality_flag == 'error' trong train_dev để Robust BART tự kháng nhiễu.
    - Nếu scale=True, StandardScaler chỉ fit trên X_train rồi biến đổi X_test (không rò rỉ).
    """
    key = _resolve_station(station)
    cfg = STATION_CONFIGS[key]
    feat_cols = cfg["forecast_features"]
    df_tr_raw, df_te_raw = _read_split_tables(cfg["prefix"])

    req_cols = feat_cols + ["target_pm25_next_day"]
    tr_clean = df_tr_raw.dropna(subset=req_cols).reset_index(drop=True)
    te_clean = df_te_raw.dropna(subset=req_cols).reset_index(drop=True)

    exp_tr, exp_te = cfg["expected_forecast_counts"]
    assert len(tr_clean) == exp_tr, f"{key}: kỳ vọng {exp_tr} mẫu train, thực tế {len(tr_clean)}"
    assert len(te_clean) == exp_te, f"{key}: kỳ vọng {exp_te} mẫu test, thực tế {len(te_clean)}"

    X_train = tr_clean[feat_cols].to_numpy(dtype=np.float64)
    y_train = tr_clean["target_pm25_next_day"].to_numpy(dtype=np.float64)
    X_test = te_clean[feat_cols].to_numpy(dtype=np.float64)
    y_test = te_clean["target_pm25_next_day"].to_numpy(dtype=np.float64)

    scaler = None
    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    meta_cols = ["date", "pm25_daily_mean", "pm25_cams_ref_mean", "quality_flag", "env_flag"]
    meta_train = tr_clean[meta_cols].copy()
    meta_train["is_peak_gt50"] = (y_train > PM25_LIMIT).astype(int)

    meta_test = te_clean[meta_cols].copy()
    meta_test["is_peak_gt50"] = (y_test > PM25_LIMIT).astype(int)

    return ForecastDataset(
        station=key,
        station_label=cfg["station_label"],
        feature_names=list(feat_cols),
        X_train=X_train,
        y_train=y_train,
        meta_train=meta_train,
        X_test=X_test,
        y_test=y_test,
        meta_test=meta_test,
        scaler=scaler,
    )


def load_anomaly_data(station: str = "hcm", scale: bool = False) -> AnomalyDataset:
    """
    Nạp dữ liệu chuẩn cho Người 2 (Mixture BART ngoại sinh & Baseline phát hiện lỗi cảm biến).
    - Lọc các ngày có số đo hợp lệ (pm25_daily_mean != NaN).
    - Nhãn đối chứng: y_error = 1 nếu quality_flag == 'error', ngược lại 0.
    """
    key = _resolve_station(station)
    cfg = STATION_CONFIGS[key]
    feat_cols = cfg["anomaly_features"]
    df_tr_raw, df_te_raw = _read_split_tables(cfg["prefix"])

    tr_valid = df_tr_raw[df_tr_raw["pm25_daily_mean"].notna()].dropna(subset=feat_cols).reset_index(drop=True)
    te_valid = df_te_raw[df_te_raw["pm25_daily_mean"].notna()].dropna(subset=feat_cols).reset_index(drop=True)

    exp_tr, exp_te = cfg["expected_anomaly_counts"]
    assert len(tr_valid) == exp_tr, f"{key}: kỳ vọng {exp_tr} ngày hợp lệ train, thực tế {len(tr_valid)}"
    assert len(te_valid) == exp_te, f"{key}: kỳ vọng {exp_te} ngày hợp lệ test, thực tế {len(te_valid)}"

    X_train = tr_valid[feat_cols].to_numpy(dtype=np.float64)
    y_obs_train = tr_valid["pm25_daily_mean"].to_numpy(dtype=np.float64)
    y_error_train = (tr_valid["quality_flag"] == "error").astype(int).to_numpy()

    X_test = te_valid[feat_cols].to_numpy(dtype=np.float64)
    y_obs_test = te_valid["pm25_daily_mean"].to_numpy(dtype=np.float64)
    y_error_test = (te_valid["quality_flag"] == "error").astype(int).to_numpy()

    scaler = None
    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    meta_cols = ["date", "pm25_daily_mean", "pm25_cams_ref_mean", "quality_flag", "env_flag"]
    meta_train = tr_valid[meta_cols].copy()
    meta_train["is_episode"] = (tr_valid["env_flag"] == "episode").astype(int)

    meta_test = te_valid[meta_cols].copy()
    meta_test["is_episode"] = (te_valid["env_flag"] == "episode").astype(int)

    return AnomalyDataset(
        station=key,
        station_label=cfg["station_label"],
        feature_names=list(feat_cols),
        X_train=X_train,
        y_obs_train=y_obs_train,
        y_error_train=y_error_train,
        meta_train=meta_train,
        X_test=X_test,
        y_obs_test=y_obs_test,
        y_error_test=y_error_test,
        meta_test=meta_test,
        scaler=scaler,
    )


def get_expanding_cv_splits(
    n_samples: int, n_splits: int = 5, min_train_size: int = 120
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """
    Sinh các fold Cross-Validation mở rộng nhân quả (Expanding Window) trên tập train_dev
    để chọn siêu tham số (ví dụ gamma của ACI) mà không xáo trộn trục thời gian.
    """
    if n_samples <= min_train_size + n_splits:
        raise ValueError(f"n_samples={n_samples} quá nhỏ cho min_train_size={min_train_size}, n_splits={n_splits}")

    val_size = (n_samples - min_train_size) // n_splits
    for fold in range(n_splits):
        train_end = min_train_size + fold * val_size
        val_end = n_samples if fold == n_splits - 1 else train_end + val_size
        yield np.arange(0, train_end), np.arange(train_end, val_end)


def save_and_validate_results(df: pd.DataFrame, schema_key: str, filename: str) -> Path:
    """
    Kiểm tra hợp đồng lược đồ đầu ra trước khi ghi xuống thư mục results/
    để đảm bảo Người 1 và Người 2 ghép vào Giai đoạn 4 không xung đột.
    """
    if schema_key not in OUTPUT_SCHEMAS:
        raise ValueError(f"schema_key phải thuộc {list(OUTPUT_SCHEMAS.keys())}")

    expected_cols = OUTPUT_SCHEMAS[schema_key]
    if list(df.columns) != expected_cols:
        raise ValueError(
            f"Sai lược đồ cột cho '{schema_key}'!\n"
            f"  Kỳ vọng: {expected_cols}\n"
            f"  Thực tế: {list(df.columns)}"
        )

    if len(df) == 0:
        raise ValueError(f"DataFrame rỗng khi xuất {filename}!")

    if schema_key in ("golden_t1", "station_forecast"):
        if df[["y_pred", "pi_lower_90", "pi_upper_90"]].isna().any().any():
            raise ValueError(f"{filename}: Phát hiện NaN trong y_pred hoặc khoảng tin cậy 90%!")
        if not (df["pi_lower_90"] <= df["pi_upper_90"]).all():
            raise ValueError(f"{filename}: Vi phạm bất biến pi_lower_90 <= pi_upper_90!")

    if schema_key in ("golden_t2", "station_anomaly"):
        if df[["error_prob", "is_error_pred"]].isna().any().any():
            raise ValueError(f"{filename}: Phát hiện NaN trong error_prob hoặc is_error_pred!")
        if not ((df["error_prob"] >= 0.0) & (df["error_prob"] <= 1.0)).all():
            raise ValueError(f"{filename}: error_prob nằm ngoài đoạn [0, 1]!")
        if not set(df["is_error_pred"].unique()).issubset({0, 1}):
            raise ValueError(f"{filename}: is_error_pred chỉ được nhận giá trị nhị phân {{0, 1}}!")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / filename
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[SAVED & VERIFIED] {out_path} ({len(df):,} dòng x {len(df.columns)} cột)")
    return out_path


if __name__ == "__main__":
    print("=" * 82)
    print("KIỂM THỬ HỢP ĐỒNG DỮ LIỆU DÙNG CHUNG (data_loader.py)")
    print("=" * 82)
    for st in ("hcm", "hn"):
        fc = load_forecast_data(st, scale=True)
        an = load_anomaly_data(st, scale=False)
        folds = list(get_expanding_cv_splits(len(fc.y_train), n_splits=5, min_train_size=120))
        print(
            f"\nTrạm: {fc.station_label} ({st})\n"
            f"  [Người 1 - Forecast] X_train={fc.X_train.shape}, X_test={fc.X_test.shape} | "
            f"Đỉnh >50: train={fc.meta_train['is_peak_gt50'].sum()}, test={fc.meta_test['is_peak_gt50'].sum()} | "
            f"CV folds={len(folds)}\n"
            f"  [Người 2 - Anomaly ] X_train={an.X_train.shape}, X_test={an.X_test.shape} | "
            f"Lỗi cảm biến: train={an.y_error_train.sum()}, test={an.y_error_test.sum()} | "
            f"Episode thật: train={an.meta_train['is_episode'].sum()}, test={an.meta_test['is_episode'].sum()}"
        )
    print("\n[PASS] Toàn bộ hợp đồng dữ liệu Giai đoạn 3 sẵn sàng!")