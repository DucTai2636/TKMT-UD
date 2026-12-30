import pandas as pd
import numpy as np
from pathlib import Path

CSV_PATH = Path("data/raw/bang1_raw_hourly.csv")
df = pd.read_csv(CSV_PATH)
df["timestamp_utc7"] = pd.to_datetime(df["timestamp_utc7"])

# Cắt bỏ 6 giờ đầu ngày 01/12/2026 (do lệch múi giờ UTC+7) để khóa tròn mốc 30/11/2026 23:00
df = df[df["timestamp_utc7"] <= "2026-11-30 23:00:00+07:00"].copy()

print("=" * 80)
print("1. CẤU TRÚC DỮ LIỆU TỔNG QUAN")
print("=" * 80)
print(f"Kích thước bảng: {df.shape[0]:,} dòng x {df.shape[1]} cột")
print("\nKiểu dữ liệu từng cột:")
print(df.dtypes)

print("\n" + "=" * 80)
print("2. THỐNG KÊ MÔ TẢ BIẾN ĐỊNH LƯỢNG & ĐỊNH TÍNH")
print("=" * 80)
num_cols = [
    "pm25", "pm10", "pm25_cams_ref", "pm10_cams_ref",
    "temperature_2m", "relative_humidity_2m", "precipitation",
    "wind_speed_10m", "wind_direction_10m", "boundary_layer_height"
]
desc = df[num_cols].describe().T
desc["iqr"] = desc["75%"] - desc["25%"]
desc["skewness"] = df[num_cols].skew()
print(desc[["count", "mean", "std", "min", "50%", "max", "iqr", "skewness"]].round(2))

print("\nThống kê biến định tính (theo trạm & loại thiết bị):")
print(df.groupby(["location_id", "station_name", "city", "is_monitor"], observed=True).size().rename("tong_so_gio"))

print("\n" + "=" * 80)
print("3. THỐNG KÊ GIÁ TRỊ THIẾU (NA) & KIỂM TRA CỬA SỔ 2 NĂM CHO HÀ NỘI")
print("=" * 80)
na_summary = pd.DataFrame({
    "so_luong_thieu": df.isna().sum(),
    "ty_le_thieu_%": (df.isna().mean() * 100).round(2)
})
print(na_summary)

# Kiểm tra riêng trạm 2161292 nếu cắt khung 2 năm (30/11/2024 -> 30/11/2026)
df_2161292_2yr = df[(df["location_id"] == 2161292) & (df["timestamp_utc7"] >= "2024-11-30 00:00:00+07:00")]
valid_2yr = df_2161292_2yr["pm25"].notna().sum()
total_2yr = len(df_2161292_2yr)
print(f"\n[Kiểm tra cắt cửa sổ 2 năm trạm 2161292 (30/11/2024 - 30/11/2026)]: "
      f"{valid_2yr:,}/{total_2yr:,} giờ ({valid_2yr / total_2yr * 100:.2f}%)")

print("\n" + "=" * 80)
print("4. KIỂM TRA BẢN GHI TRÙNG LẶP")
print("=" * 80)
dup_full = df.duplicated().sum()
dup_key = df.duplicated(subset=["location_id", "timestamp_utc7"]).sum()
print(f"Số bản ghi trùng lặp hoàn toàn: {dup_full}")
print(f"Số bản ghi trùng khóa (location_id, timestamp_utc7): {dup_key}")

print("\n" + "=" * 80)
print("5. DÒ GIÁ TRỊ KHÔNG HỢP LỆ & ĐIỂM CẦN KIỂM CHỨNG (LỖI ĐO VS. ĐỢT Ô NHIỄM)")
print("=" * 80)
df = df.sort_values(["location_id", "timestamp_utc7"]).reset_index(drop=True)

# Đánh dấu kẹt cảm biến (flatline: giá trị pm25 lặp lại y hệt >= 4 giờ liên tiếp)
is_same_as_prev = df.groupby("location_id")["pm25"].diff().eq(0)
streak_id = (~is_same_as_prev).cumsum()
streak_len = df.groupby(["location_id", streak_id])["pm25"].transform("count")
df["flag_flatline_4h"] = df["pm25"].notna() & (streak_len >= 4)

for loc_id, grp in df.groupby("location_id"):
    neg_pm25 = (grp["pm25"] < 0).sum()
    zero_pm25 = (grp["pm25"] == 0).sum()
    pm25_gt_pm10 = ((grp["pm25"].notna()) & (grp["pm10"].notna()) & (grp["pm25"] > grp["pm10"])).sum()
    flatline_cnt = grp["flag_flatline_4h"].sum()
    spike_150 = (grp["pm25"] > 150).sum()
    spike_250 = (grp["pm25"] > 250).sum()

    print(f"\nTrạm {loc_id} ({grp['station_name'].iloc[0]}):")
    print(f"  - Giá trị âm (pm25 < 0) [Lỗi vật lý]: {neg_pm25}")
    print(f"  - Giá trị bằng 0 (pm25 == 0) [Nghi lỗi]: {zero_pm25}")
    print(f"  - Vô lý vật lý (pm25 > pm10): {pm25_gt_pm10}")
    print(f"  - Nghi kẹt cảm biến (lặp y hệt >= 4 giờ): {flatline_cnt} giờ")
    print(f"  - Ngưỡng ô nhiễm rất xấu (pm25 > 150 µg/m³): {spike_150} giờ")
    print(f"  - Ngưỡng nguy hại / gai nhiễu cực đoan (pm25 > 250 µg/m³): {spike_250} giờ")

print("\n" + "=" * 80)
print("6. TRUY XUẤT MẪU: TOP 10 GIỜ CÓ PM2.5 CAO NHẤT ĐỐI CHIẾU VỚI CAMS THAM CHIẾU")
print("=" * 80)
top_spikes = (
    df[df["pm25"].notna()][["location_id", "city", "timestamp_utc7", "pm25", "pm25_cams_ref", "pm10", "wind_speed_10m", "boundary_layer_height"]]
    .sort_values(by=["pm25", "timestamp_utc7"], ascending=[False, True])
    .head(10)
)
print(top_spikes.to_string(index=False))