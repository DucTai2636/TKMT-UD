import numpy as np
import pandas as pd
from pathlib import Path

# 1. Tự động tìm file bang2_daily_all.csv (chạy được từ cả thư mục gốc lẫn data/processed)
candidates = [
    Path("data/processed/bang2_daily_all.csv"),
    Path("bang2_daily_all.csv"),
]
INPUT_CSV = next((p for p in candidates if p.exists()), None)
if INPUT_CSV is None:
    raise FileNotFoundError("Không tìm thấy file bang2_daily_all.csv. Hãy kiểm tra lại đường dẫn!")

OUT_DIR = INPUT_CSV.parent
df = pd.read_csv(INPUT_CSV)
df["date_clean"] = pd.to_datetime(df["date"].astype(str).str[:10])

# Danh sách đặc trưng đầu vào X_t cho TP.HCM và Hà Nội
features_hcm = [
    "pm25_daily_mean", "pm25_lag_1", "pm25_lag_2", "pm25_lag_3", "pm25_lag_7",
    "pm25_roll_mean_3d", "pm25_roll_std_3d", "pm25_cams_ref_mean",
    "temp_mean", "rh_mean", "rain_sum", "wind_speed_mean", "wind_sin", "wind_cos",
    "blh_mean", "blh_min", "month", "day_of_week"
]
features_hn = [c for c in features_hcm if not c.startswith("blh_")]

print("=" * 78)
print("1. KIỂM TRA ĐỘ HAO HỤT MẪU (X_t, Y_t+1) TRÊN TỪNG TRẠM")
print("=" * 78)

for loc_id, feats in [(3276359, features_hcm), (2161292, features_hn)]:
    sub = df[df["location_id"] == loc_id].sort_values("date_clean").copy()
    if loc_id == 2161292:
        # Cắt đúng cửa sổ 2 năm hoạt động ổn định nhất của Hà Nội (03/02/2024 - 02/02/2026)
        sub = sub[(sub["date_clean"] >= "2024-02-03") & (sub["date_clean"] <= "2026-02-02")].copy()

    # Tách riêng tập Train/Dev để đếm chính xác số mẫu huấn luyện ban đầu
    cutoff = "2025-12-01" if loc_id == 3276359 else "2025-08-03"
    train_sub = sub[sub["date_clean"] < cutoff].copy()
    # Vá rò rỉ biên: ngày cuối của train_dev không được biết Y_{t+1} của ngày đầu test
    train_sub.iloc[-1, train_sub.columns.get_loc("target_pm25_next_day")] = np.nan

    all_with_lag7 = sub.dropna(subset=feats + ["target_pm25_next_day"])
    feats_no_lag7 = [c for c in feats if c != "pm25_lag_7"]
    all_no_lag7 = sub.dropna(subset=feats_no_lag7 + ["target_pm25_next_day"])

    train_with_lag7 = train_sub.dropna(subset=feats + ["target_pm25_next_day"])
    train_no_lag7 = train_sub.dropna(subset=feats_no_lag7 + ["target_pm25_next_day"])

    print(f"\nTrạm {loc_id} ({sub['station_name'].iloc[0]}):")
    print(f"  - Tổng ngày trong khung phân tích: {len(sub)} ngày (Train/Dev: {len(train_sub)} ngày)")
    print(f"  - Toàn khung đủ biến (gồm lag_7):  {len(all_with_lag7)} mẫu | Nếu BỎ lag_7: {len(all_no_lag7)} mẫu (+{len(all_no_lag7) - len(all_with_lag7)})")
    print(f"  - Riêng Train/Dev (gồm lag_7):    {len(train_with_lag7)} mẫu | Nếu BỎ lag_7: {len(train_no_lag7)} mẫu (+{len(train_no_lag7) - len(train_with_lag7)})")

    # Soi Top 3 cột gây thiếu dữ liệu nhiều nhất trên Train/Dev
    na_counts = train_sub[feats + ["target_pm25_next_day"]].isna().sum()
    top_na = na_counts[na_counts > 0].sort_values(ascending=False).head(4)
    print("  - Các cột gây trống (NaN) nhiều nhất trong Train/Dev:", dict(top_na))

# 2. Xuất bộ dữ liệu đã sửa riêng cho trạm Hà Nội 2161292
hn_fixed = (
    df[(df["location_id"] == 2161292) & (df["date_clean"] >= "2024-02-03") & (df["date_clean"] <= "2026-02-02")]
    .sort_values("date_clean")
    .drop(columns=["blh_mean", "blh_min"])
    .copy()
)

hn_train_dev = hn_fixed[hn_fixed["date_clean"] < "2025-08-03"].drop(columns=["date_clean"]).copy()
hn_test_frozen = hn_fixed[hn_fixed["date_clean"] >= "2025-08-03"].drop(columns=["date_clean"]).copy()

# Vá rò rỉ 1 ngày ở biên cắt Train/Dev -> Test của Hà Nội
hn_train_dev.iloc[-1, hn_train_dev.columns.get_loc("target_pm25_next_day")] = np.nan

out_train = OUT_DIR / "hn_2161292_train_dev_fixed.csv"
out_test = OUT_DIR / "hn_2161292_test_frozen_fixed.csv"
hn_train_dev.to_csv(out_train, index=False, encoding="utf-8-sig")
hn_test_frozen.to_csv(out_test, index=False, encoding="utf-8-sig")

print("\n" + "=" * 78)
print("2. KẾT QUẢ XUẤT FILE SẠCH CHO TRẠM HÀ NỘI (2161292)")
print("=" * 78)
print(f"  - {out_train}: {len(hn_train_dev)} ngày ({hn_train_dev['pm25_daily_mean'].notna().sum()} ngày hợp lệ >= 18h)")
print(f"  - {out_test}: {len(hn_test_frozen)} ngày ({hn_test_frozen['pm25_daily_mean'].notna().sum()} ngày hợp lệ >= 18h)")