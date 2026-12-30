from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd

# ==============================================================================
# 1. CẤU HÌNH ĐƯỜNG DẪN & NGƯỠNG VẬT LÝ (CHẠY THUẦN LOCAL .PY)
# ==============================================================================
LOCAL_TZ = "Asia/Ho_Chi_Minh"
DATA_DIR = Path("data/processed")
INPUT_DAILY_CSV = DATA_DIR / "bang2_daily_all.csv"
DB_OUT_PATH = DATA_DIR / "air_quality_de7_daily.db"

PM25_LIMIT = 50.0       # QCVN 05:2023/BTNMT – trung bình 24h (µg/m³)
BIAS_K = 1.5
JUMP_K = 1.5
CAMS_FLAT = 1.25
CAMS_UP = 1.0
MIN_RUN = 2
VALID_H = 20
NEAR_LIMIT = 40.0
WIND_CALM = 5.4
WIND_STRONG = 7.3
RAIN_EXTREME = 20.0
BLH_LOW = 65.0


def add_comparison_features(df: pd.DataFrame, train_mask: pd.Series) -> pd.DataFrame:
    """Tính các đặc trưng đối chiếu trạm - CAMS (fit ngưỡng IQR bias trên tập train_dev)."""
    df = df.sort_values("date").reset_index(drop=True).copy()
    df["st_roll7"] = df["pm25_daily_mean"].rolling(7, min_periods=4).mean()
    df["cams_roll7"] = df["pm25_cams_ref_mean"].rolling(7, min_periods=4).mean()
    df["bias"] = df["pm25_daily_mean"] - df["pm25_cams_ref_mean"]
    df["roll_corr30"] = df["pm25_daily_mean"].rolling(30, min_periods=20).corr(df["pm25_cams_ref_mean"])

    # Fit ngưỡng IQR của bias chỉ trên tập train_dev để tránh rò rỉ phân phối từ test_frozen
    train_bias = df.loc[train_mask, "bias"].dropna()
    q1, q3 = train_bias.quantile([0.25, 0.75])
    iqr = q3 - q1
    df["bias_outlier"] = (df["bias"] > q3 + BIAS_K * iqr) | (df["bias"] < q1 - BIAS_K * iqr)

    # Nền lùi 14 ngày (min_periods=1 + ffill) xóa hoàn toàn điểm mù st_jump sau khoảng trống dài (Tết 31 ngày, tháng 6)
    st_base = (
        df["pm25_daily_mean"].shift(1).rolling(14, min_periods=1).median()
        .replace(0, np.nan).ffill().bfill()
    )
    cams_base = (
        df["pm25_cams_ref_mean"].shift(1).rolling(14, min_periods=1).median()
        .replace(0, np.nan).ffill().bfill()
    )
    df["st_jump"] = df["pm25_daily_mean"] / st_base
    df["cams_jump"] = df["pm25_cams_ref_mean"] / cams_base
    return df


def label_quality(df: pd.DataFrame) -> pd.Series:
    """Trục 1: Đánh giá chất lượng dữ liệu cảm biến (reliable / uncertain / error)."""
    has_data = df["pm25_daily_mean"].notna()
    spike = (df["st_jump"] >= JUMP_K) | (df["bias_outlier"] & (df["bias"] > 0))
    cams_flat = df["cams_jump"] < CAMS_FLAT
    meteo_contradict = (df["wind_speed_mean"] > WIND_STRONG) | (df["rain_sum"] > RAIN_EXTREME)

    is_error = has_data & spike & cams_flat & meteo_contradict
    is_reliable = has_data & ~spike & ~df["bias_outlier"] & (df["valid_hours"] >= VALID_H)

    lab = pd.Series("uncertain", index=df.index, dtype=object)
    lab[is_reliable] = "reliable"
    lab[is_error] = "error"
    lab[~has_data] = np.nan
    return lab


def label_env(df: pd.DataFrame) -> pd.DataFrame:
    """Trục 2: Nhận diện đợt ô nhiễm môi trường thực sự (normal / uncertain / episode)."""
    d = df.copy()
    pm = d["pm25_daily_mean"]
    high = pm > PM25_LIMIT

    # Nối cầu 1 ngày NaN đơn lẻ xen giữa hai ngày vượt ngưỡng QCVN
    single_nan_bridge = pm.isna() & high.shift(1, fill_value=False) & high.shift(-1, fill_value=False)
    high_bridged = high | single_nan_bridge

    run_id = (high_bridged != high_bridged.shift()).cumsum()
    run_valid_high_len = high.groupby(run_id).transform("sum")
    persistent = high & (run_valid_high_len >= MIN_RUN)

    has_blh = ("blh_min" in d.columns) and d["blh_min"].notna().any()
    blh_cond = (d["blh_min"] < BLH_LOW) if has_blh else pd.Series(False, index=d.index)

    day_cams_up = d["cams_jump"] >= CAMS_UP
    day_met_bad = (d["wind_speed_mean"] < WIND_CALM) | blh_cond
    # Chặn lan truyền sang ngày gió mạnh trừ khi nền khu vực CAMS xác nhận vượt ngưỡng QCVN (> 50 µg/m³)
    regional_cams_high = d["pm25_cams_ref_mean"] > PM25_LIMIT
    day_wind_dispersed = (d["wind_speed_mean"] > WIND_STRONG) & ~day_met_bad & ~regional_cams_high
    not_sensor_error = d["quality_flag"] != "error"

    run_cams = day_cams_up.groupby(run_id).transform("any")
    run_met = day_met_bad.groupby(run_id).transform("any")

    is_episode = persistent & run_cams & run_met & ~day_wind_dispersed & not_sensor_error
    is_normal = (pm <= PM25_LIMIT) & ~((pm > NEAR_LIMIT) & day_met_bad)

    lab = pd.Series("uncertain", index=d.index, dtype=object)
    lab[is_normal] = "normal"
    lab[is_episode] = "episode"
    lab[pm.isna()] = np.nan

    d["day_cams_up"] = day_cams_up
    d["day_met_bad"] = day_met_bad
    d["episode_run_id"] = np.where(high_bridged, run_id, np.nan)
    d["env_flag"] = lab
    return d


def process_station(
    df_all: pd.DataFrame,
    location_id: int,
    prefix: str,
    test_start_str: str,
    start_bound_str: str | None = None,
    end_bound_str: str | None = None,
    drop_blh: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sub = df_all[df_all["location_id"] == location_id].copy()
    sub["date_tz"] = pd.to_datetime(sub["date"], utc=True).dt.tz_convert(LOCAL_TZ)
    sub = sub.sort_values("date_tz").reset_index(drop=True)

    if start_bound_str is not None:
        sub = sub[sub["date_tz"] >= pd.Timestamp(start_bound_str, tz=LOCAL_TZ)].copy()
    if end_bound_str is not None:
        sub = sub[sub["date_tz"] <= pd.Timestamp(end_bound_str, tz=LOCAL_TZ)].copy()
    if drop_blh:
        sub = sub.drop(columns=["blh_mean", "blh_min"], errors="ignore")

    sub = sub.drop_duplicates(subset=["station_name", "date_tz"]).sort_values("date_tz").reset_index(drop=True)
    sub["date"] = sub["date_tz"].dt.strftime("%Y-%m-%d")
    sub["month"] = sub["date_tz"].dt.month
    sub["year_month"] = sub["date_tz"].dt.strftime("%Y-%m")
    sub["season"] = np.where(sub["month"].isin([5, 6, 7, 8, 9, 10, 11]), "Rain", "Dry")

    cutoff_ts = pd.Timestamp(test_start_str, tz=LOCAL_TZ)
    train_mask = sub["date_tz"] < cutoff_ts

    # Tính đặc trưng & gán nhãn 2 trục theo đúng thứ tự thời gian (không dùng thông tin sau cutoff để fit IQR)
    sub = add_comparison_features(sub, train_mask=train_mask)
    sub["quality_flag"] = label_quality(sub)
    sub = label_env(sub)

    train_df = sub[sub["date_tz"] < cutoff_ts].drop(columns=["date_tz"]).reset_index(drop=True).copy()
    test_df = sub[sub["date_tz"] >= cutoff_ts].drop(columns=["date_tz"]).reset_index(drop=True).copy()

    # KHÓA RÒ RỈ BIÊN 1 NGÀY: Dòng cuối của train_dev không được biết target_pm25_next_day của ngày đầu test
    if len(train_df) > 0:
        train_df.loc[train_df.index[-1], "target_pm25_next_day"] = np.nan

    out_train = DATA_DIR / f"{prefix}_train_dev_patched_labeled.csv"
    out_test = DATA_DIR / f"{prefix}_test_frozen_patched_labeled.csv"
    train_df.to_csv(out_train, index=False, encoding="utf-8-sig")
    test_df.to_csv(out_test, index=False, encoding="utf-8-sig")

    return train_df, test_df


def run_regression_checks(cmt8_train: pd.DataFrame, hn_train: pd.DataFrame) -> None:
    print("\n" + "=" * 80)
    print("KIỂM THỬ HỒI QUY TỰ ĐỘNG (6 BẢN VÁ TRÊN CẢ 2 TRẠM)")
    print("=" * 80)

    # 1. Khóa rò rỉ biên ở cả 2 trạm
    assert pd.isna(cmt8_train.iloc[-1]["target_pm25_next_day"]), "LỖI: Chưa khóa biên CMT8!"
    assert pd.isna(hn_train.iloc[-1]["target_pm25_next_day"]), "LỖI: Chưa khóa biên Hà Nội!"
    print("[PASS 1] Đã khóa target_pm25_next_day = NaN ở dòng cuối train_dev của cả TP.HCM & Hà Nội.")

    # 2. Không còn điểm mù st_jump = NaN ở những ngày có dữ liệu
    for name, df_chk in [("CMT8", cmt8_train), ("Hà Nội", hn_train)]:
        blind = df_chk[df_chk["pm25_daily_mean"].notna() & df_chk["st_jump"].isna()]
        assert len(blind) == 0, f"LỖI: {name} còn {len(blind)} ngày bị điểm mù st_jump!"
    print("[PASS 2] 0 ngày bị điểm mù st_jump = NaN sau các khoảng trống dài.")

    # 3. Không có ngày gió mạnh > 7.3 km/h lọt vào episode và không xung đột error x episode
    for name, df_chk in [("CMT8", cmt8_train), ("Hà Nội", hn_train)]:
        ep = df_chk[df_chk["env_flag"] == "episode"]
        invalid_wind_ep = ep[(ep["wind_speed_mean"] > WIND_STRONG) & (ep["pm25_cams_ref_mean"] <= PM25_LIMIT)]
        assert len(invalid_wind_ep) == 0, f"LỖI: {name} có ngày gió mạnh (CAMS <= 50) trong episode!"
        conflict = ((df_chk["quality_flag"] == "error") & (df_chk["env_flag"] == "episode")).sum()
        assert conflict == 0, f"LỖI: {name} có {conflict} ngày xung đột error & episode!"
    print("[PASS 3] Không lan truyền episode sang ngày gió mạnh; xung đột (error & episode) = 0.")

    # 4. Bắt đúng lỗi mưa lớn > 20 mm tại CMT8
    rain_err = cmt8_train[(cmt8_train["rain_sum"] > RAIN_EXTREME) & (cmt8_train["pm25_daily_mean"] > PM25_LIMIT)]
    assert (rain_err["quality_flag"] == "error").all(), "LỖI: Chưa bắt hết ngày mưa lớn > 20 mm!"
    print(f"[PASS 4] Bắt chính xác {len(rain_err)}/{len(rain_err)} ngày mâu thuẫn mưa lớn (> 20 mm) -> 'error'.")

    # 5. Lược đồ Hà Nội thiếu BLH vẫn gán nhãn đủ 2 trục
    assert "blh_min" not in hn_train.columns
    assert hn_train["env_flag"].notna().sum() == hn_train["pm25_daily_mean"].notna().sum()
    print("[PASS 5] Lược đồ Hà Nội (khuyết BLH) gán nhãn khớp 100% số ngày hợp lệ.")


def main():
    if not INPUT_DAILY_CSV.exists():
        raise FileNotFoundError(f"Không tìm thấy {INPUT_DAILY_CSV}. Hãy chạy preprocess_daily.py trước!")

    df_all = pd.read_csv(INPUT_DAILY_CSV)

    cmt8_tr, cmt8_te = process_station(
        df_all=df_all,
        location_id=3276359,
        prefix="cmt8_3276359",
        test_start_str="2025-12-01",
        drop_blh=False,
    )

    hn_tr, hn_te = process_station(
        df_all=df_all,
        location_id=2161292,
        prefix="hn_2161292",
        test_start_str="2025-08-03",
        start_bound_str="2024-02-03",
        end_bound_str="2026-02-02",
        drop_blh=True,
    )

    run_regression_checks(cmt8_tr, hn_tr)

    # Đồng bộ vào SQLite air_quality_de7_daily.db
    with sqlite3.connect(DB_OUT_PATH) as conn:
        for tbl, frame in [
            ("cmt8_3276359_train_dev_patched_labeled", cmt8_tr),
            ("cmt8_3276359_test_frozen_patched_labeled", cmt8_te),
            ("hn_2161292_train_dev_patched_labeled", hn_tr),
            ("hn_2161292_test_frozen_patched_labeled", hn_te),
        ]:
            frame.to_sql(tbl, conn, if_exists="replace", index=False)

    print("\n" + "=" * 80)
    print("HOÀN TẤT XUẤT DỮ LIỆU SẠCH & NHÃN 2 TRỤC CHO CẢ HAI TRẠM")
    print("=" * 80)
    for label, df_out in [
        ("TP.HCM Train/Dev (3276359)", cmt8_tr),
        ("TP.HCM Test      (3276359)", cmt8_te),
        ("Hà Nội Train/Dev (2161292)", hn_tr),
        ("Hà Nội Test      (2161292)", hn_te),
    ]:
        print(
            f"{label}: {len(df_out)} ngày | hợp lệ={df_out['pm25_daily_mean'].notna().sum()} | "
            f"quality={df_out['quality_flag'].value_counts(dropna=False).to_dict()} | "
            f"env={df_out['env_flag'].value_counts(dropna=False).to_dict()}"
        )


if __name__ == "__main__":
    main()