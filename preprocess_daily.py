import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

# ==============================================================================
# 1. CẤU HÌNH ĐƯỜNG DẪN & THAM SỐ TIỀN XỬ LÝ
# ==============================================================================
RAW_CSV = Path("data/raw/bang1_raw_hourly.csv")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DB_OUT_PATH = OUT_DIR / "air_quality_de7_daily.db"

LOCAL_TZ = "Asia/Ho_Chi_Minh"
END_HOURLY_CUTOFF = pd.Timestamp("2026-11-30 23:00:00", tz=LOCAL_TZ)
TEST_START_DATE = pd.Timestamp("2025-12-01", tz=LOCAL_TZ)
MIN_VALID_HOURS = 18  # Ngưỡng tối thiểu 18/24 giờ hợp lệ để tính trung bình ngày


def load_and_clean_hourly(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # Chuẩn hóa đồng nhất đối tượng múi giờ IANA Asia/Ho_Chi_Minh ngay khi đọc CSV
    df["timestamp_utc7"] = pd.to_datetime(df["timestamp_utc7"], utc=True).dt.tz_convert(LOCAL_TZ)

    # 1. Cắt bỏ 6 giờ lẻ đầu ngày 01/12/2026 (do lệch múi giờ UTC+7)
    df = df[df["timestamp_utc7"] <= END_HOURLY_CUTOFF].copy()
    df = df.sort_values(["location_id", "timestamp_utc7"]).reset_index(drop=True)

    # 2. Chẩn đoán vị trí khuyết boundary_layer_height & tìm cửa sổ 2 năm chuẩn (731 ngày = 17.544h) cho 2161292
    print("=" * 80)
    print("1. CHẨN ĐOÁN DỮ LIỆU THIẾU BỔ SUNG TRƯỚC KHI GỘP NGÀY")
    print("=" * 80)
    blh_na = df[df["boundary_layer_height"].isna()]
    print("Phân bố các giờ thiếu boundary_layer_height theo trạm:")
    print(blh_na.groupby(["location_id", "station_name"])["timestamp_utc7"].agg(["count", "min", "max"]))

    hn_sub = df[df["location_id"] == 2161292].reset_index(drop=True)
    win_hours = 17544  # Đủ 731 ngày (tính cả năm nhuận 2024)
    rolling_2yr_valid = hn_sub["pm25"].notna().rolling(window=win_hours, min_periods=win_hours).mean() * 100
    best_idx = rolling_2yr_valid.idxmax()
    best_pct = rolling_2yr_valid.loc[best_idx]
    best_start = hn_sub.loc[best_idx - win_hours + 1, "timestamp_utc7"]
    best_end = hn_sub.loc[best_idx, "timestamp_utc7"]
    print(f"\nCửa sổ 2 năm liên tục tốt nhất của trạm 2161292: {best_pct:.2f}%")
    print(f"  -> Từ {best_start} đến {best_end}")

    # 3. Làm sạch lỗi vật lý cứng (Hard-error cleaning)
    # LƯU Ý: Tuyệt đối KHÔNG cắt ngọn (clip) hay xóa các đỉnh ô nhiễm cao (>150 hoặc >250 µg/m³)
    raw_spikes_150 = (df["pm25"] > 150).sum()

    is_same = df.groupby("location_id")["pm25"].diff().eq(0)
    streak_len = df.groupby(["location_id", (~is_same).cumsum()])["pm25"].transform("count")
    flatline_mask = df["pm25"].notna() & (streak_len >= 4)

    hard_error_mask = (df["pm25"] < 0) | flatline_mask
    df.loc[hard_error_mask, "pm25"] = np.nan
    df.loc[df["pm10"] < 0, "pm10"] = np.nan

    remaining_spikes_150 = (df["pm25"] > 150).sum()
    print(f"\nSố giờ pm25 > 150 µg/m³ trước lọc lỗi cứng: {raw_spikes_150} | Sau lọc lỗi cứng: {remaining_spikes_150}")

    # 4. Biến đổi hướng gió sang thành phần lượng giác trước khi lấy trung bình ngày
    wind_rad = np.deg2rad(df["wind_direction_10m"])
    df["wind_sin"] = np.sin(wind_rad)
    df["wind_cos"] = np.cos(wind_rad)
    df["date"] = df["timestamp_utc7"].dt.floor("D")

    return df


def aggregate_to_daily(df_hourly: pd.DataFrame) -> pd.DataFrame:
    daily_raw = (
        df_hourly.groupby(["location_id", "station_name", "city", "is_monitor", "date"], as_index=False)
        .agg(
            valid_hours=("pm25", "count"),
            pm25_daily_mean=("pm25", "mean"),
            pm25_daily_max=("pm25", "max"),
            pm25_daily_std=("pm25", "std"),
            pm25_cams_ref_mean=("pm25_cams_ref", "mean"),
            temp_mean=("temperature_2m", "mean"),
            rh_mean=("relative_humidity_2m", "mean"),
            rain_sum=("precipitation", "sum"),
            wind_speed_mean=("wind_speed_10m", "mean"),
            wind_sin=("wind_sin", "mean"),
            wind_cos=("wind_cos", "mean"),
            blh_mean=("boundary_layer_height", "mean"),
            blh_min=("boundary_layer_height", "min"),
        )
    )

    # Ngày nào có ít hơn MIN_VALID_HOURS (18/24 giờ) thì gán NaN để tránh thiên lệch trung bình
    insufficient_mask = daily_raw["valid_hours"] < MIN_VALID_HOURS
    daily_raw.loc[insufficient_mask, ["pm25_daily_mean", "pm25_daily_max", "pm25_daily_std"]] = np.nan

    # Lập lưới ngày liên tục cho từng trạm trước khi tạo biến trễ (.shift) để không bị nhảy cóc ngày khuyết
    processed_stations = []
    for loc_id, grp in daily_raw.groupby("location_id"):
        # Không truyền lại tz=LOCAL_TZ vì start và end đã mang sẵn múi giờ Asia/Ho_Chi_Minh
        full_days = pd.DataFrame({
            "date": pd.date_range(start=grp["date"].min(), end=grp["date"].max(), freq="1D")
        })
        g = full_days.merge(grp, on="date", how="left")
        g["location_id"] = loc_id
        g["station_name"] = grp["station_name"].iloc[0]
        g["city"] = grp["city"].iloc[0]
        g["is_monitor"] = grp["is_monitor"].iloc[0]
        g["valid_hours"] = g["valid_hours"].fillna(0).astype(int)

        # Biến mục tiêu: PM2.5 trung bình ngày kế tiếp (t + 1)
        g["target_pm25_next_day"] = g["pm25_daily_mean"].shift(-1)

        # Các đặc trưng trễ chỉ lấy từ ngày t trở về trước (zero data leakage)
        for lag in [1, 2, 3, 7]:
            g[f"pm25_lag_{lag}"] = g["pm25_daily_mean"].shift(lag)

        g["pm25_roll_mean_3d"] = g["pm25_daily_mean"].rolling(window=3, min_periods=2).mean()
        g["pm25_roll_std_3d"] = g["pm25_daily_mean"].rolling(window=3, min_periods=2).std()

        # Đặc trưng lịch
        g["month"] = g["date"].dt.month
        g["day_of_week"] = g["date"].dt.dayofweek
        g["day_of_year"] = g["date"].dt.dayofyear

        processed_stations.append(g)

    df_daily = pd.concat(processed_stations, ignore_index=True)
    return df_daily


def verify_and_export(df_daily: pd.DataFrame) -> None:
    assert df_daily.duplicated(subset=["location_id", "date"]).sum() == 0, "Lỗi: Trùng khóa (location_id, date)!"

    cmt8 = df_daily[df_daily["location_id"] == 3276359].reset_index(drop=True)
    assert np.allclose(
        cmt8["target_pm25_next_day"].iloc[:-1],
        cmt8["pm25_daily_mean"].iloc[1:],
        equal_nan=True,
    ), "Lỗi: Lệch căn chỉnh biến mục tiêu t+1!"

    # Tách tập Train/Dev và đóng băng năm cuối cùng (01/12/2025 - 30/11/2026) làm tập Test
    df_train_dev = df_daily[df_daily["date"] < TEST_START_DATE].copy()
    df_test_frozen = df_daily[df_daily["date"] >= TEST_START_DATE].copy()

    assert df_train_dev["date"].max() < df_test_frozen["date"].min(), "Lỗi: Rò rỉ giao cắt ngày giữa Train và Test!"

    # Xuất toàn bộ 3 trạm
    df_daily.to_csv(OUT_DIR / "bang2_daily_all.csv", index=False, encoding="utf-8-sig")
    df_train_dev.to_csv(OUT_DIR / "train_dev_daily.csv", index=False, encoding="utf-8-sig")
    df_test_frozen.to_csv(OUT_DIR / "test_daily_frozen.csv", index=False, encoding="utf-8-sig")

    # Xuất riêng 2 trạm đạt chuẩn Go/No-Go (>= 80%): CMT8 (TP.HCM) và Lưu Quang Vũ (Hà Nội)
    for loc_id, prefix in [(3276359, "cmt8_3276359"), (2161292, "hn_2161292")]:
        sub_tr = df_train_dev[df_train_dev["location_id"] == loc_id].copy()
        sub_te = df_test_frozen[df_test_frozen["location_id"] == loc_id].copy()
        sub_tr.to_csv(OUT_DIR / f"{prefix}_train_dev.csv", index=False, encoding="utf-8-sig")
        sub_te.to_csv(OUT_DIR / f"{prefix}_test_frozen.csv", index=False, encoding="utf-8-sig")

    # Lưu đồng bộ vào SQLite
    with sqlite3.connect(DB_OUT_PATH) as conn:
        for tbl_name, frame in [
            ("daily_all_stations", df_daily),
            ("train_dev_daily", df_train_dev),
            ("test_daily_frozen", df_test_frozen),
        ]:
            tmp = frame.copy()
            tmp["date"] = tmp["date"].dt.strftime("%Y-%m-%d")
            tmp.to_sql(tbl_name, conn, if_exists="replace", index=False)

    print("\n" + "=" * 80)
    print("2. TỔNG KẾT BẢNG DỮ LIỆU NGÀY (BẢNG 2) & CHIA TẬP KIỂM THỬ")
    print("=" * 80)
    for loc_id, grp in df_daily.groupby("location_id"):
        total_d = len(grp)
        valid_d = grp["pm25_daily_mean"].notna().sum()
        usable_xy = grp[["pm25_daily_mean", "target_pm25_next_day"]].dropna().shape[0]
        print(
            f"Trạm {loc_id} ({grp['station_name'].iloc[0]}): "
            f"{valid_d}/{total_d} ngày đạt >= {MIN_VALID_HOURS}h ({valid_d / total_d * 100:.1f}%) | "
            f"{usable_xy} cặp (X_t, Y_t+1) hợp lệ"
        )

    print(f"\nĐã lưu toàn bộ file CSV và SQLite tại thư mục: {OUT_DIR}")


if __name__ == "__main__":
    df_h = load_and_clean_hourly(RAW_CSV)
    df_d = aggregate_to_daily(df_h)
    verify_and_export(df_d)