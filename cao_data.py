import os
import time
import sqlite3
from pathlib import Path
import requests
import pandas as pd
import numpy as np

# ==============================================================================
# 1. CẤU HÌNH API & DANH SÁCH 3 TRẠM ĐẠT CHUẨN (>= 2 NĂM TÍNH ĐẾN 30/11/2026)
# ==============================================================================
OPENAQ_API_KEY = os.getenv("OPENAQ_API_KEY","7d564a40ca494c59d72d22440238471fb8b8ee5d73cadf7f9ed3c4f29784a598")

END_UTC = "2026-11-30T23:00:00Z"
LOCAL_TZ = "Asia/Ho_Chi_Minh"

OUTPUT_DIR = Path("data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CSV_PATH = OUTPUT_DIR / "bang1_raw_hourly.csv"
DB_PATH = OUTPUT_DIR / "air_quality_de7.db"

STATIONS = [
    {
        "location_id": 2161292,
        "station_name": "Số 46, phố Lưu Quang Vũ",
        "city": "Ha Noi",
        "is_monitor": True,
        "lat": 21.01520,
        "lon": 105.79990,
        "first_utc": "2024-01-29T16:00:00Z",
    },
    {
        "location_id": 2161306,
        "station_name": "Minh Khai - Bắc Từ Liêm",
        "city": "Ha Noi",
        "is_monitor": True,
        "lat": 21.05000,
        "lon": 105.74000,
        "first_utc": "2024-01-29T16:00:00Z",
    },
    {
        "location_id": 3276359,
        "station_name": "CMT8",
        "city": "Ho Chi Minh",
        "is_monitor": False,
        "lat": 10.78533,
        "lon": 106.67029,
        "first_utc": "2024-11-19T11:00:00Z",
    },
]

OPENMETEO_WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "boundary_layer_height",
]


# ==============================================================================
# 2. HÀM GỌI API CÓ RETRY CHO LỖI 429, 5XX VÀ TIMEOUT MẠNG
# ==============================================================================
def request_with_retry(url: str, headers: dict = None, params: dict = None, max_retries: int = 6) -> dict:
    retry_statuses = {429, 500, 502, 503, 504}
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, headers=headers, params=params, timeout=45)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in retry_statuses:
                wait_sec = min(2 ** (attempt + 1), 60)
                print(f"  [HTTP {resp.status_code}] Chờ {wait_sec}s trước khi thử lại (lần {attempt + 1}/{max_retries})...")
                time.sleep(wait_sec)
                continue
            resp.raise_for_status()
        except requests.exceptions.RequestException as exc:
            if attempt == max_retries - 1:
                raise
            wait_sec = min(2 ** (attempt + 1), 60)
            print(f"  [Lỗi kết nối: {type(exc).__name__}] Chờ {wait_sec}s trước khi thử lại (lần {attempt + 1}/{max_retries})...")
            time.sleep(wait_sec)
    raise RuntimeError(f"Gọi API thất bại sau {max_retries} lần thử: {url}")


def get_pm_sensors(location_id: int, api_key: str) -> dict:
    url = f"https://api.openaq.org/v3/locations/{location_id}/sensors"
    headers = {"X-API-Key": api_key, "Accept": "application/json"}
    data = request_with_retry(url, headers=headers)

    sensors = {}
    for item in data.get("results", []):
        param_name = item.get("parameter", {}).get("name", "").lower()
        if param_name in ("pm25", "pm10"):
            sensors[param_name] = item["id"]
    return sensors


def fetch_openaq_sensor_hours(
    sensor_id: int, param_name: str, start_utc: str, end_utc: str, api_key: str, chunk_days: int = 90
) -> pd.DataFrame:
    """Chia nhỏ theo gói 90 ngày để tránh lỗi 500 khi phân trang sâu trên OpenAQ v3."""
    url = f"https://api.openaq.org/v3/sensors/{sensor_id}/hours"
    headers = {"X-API-Key": api_key, "Accept": "application/json"}

    cur_start = pd.to_datetime(start_utc, utc=True)
    final_end = pd.to_datetime(end_utc, utc=True)
    records = []

    while cur_start < final_end:
        cur_end = min(cur_start + pd.Timedelta(days=chunk_days), final_end)
        str_from = cur_start.strftime("%Y-%m-%dT%H:%M:%SZ")
        str_to = cur_end.strftime("%Y-%m-%dT%H:%M:%SZ")

        page = 1
        while True:
            params = {
                "datetime_from": str_from,
                "datetime_to": str_to,
                "limit": 1000,
                "page": page,
            }
            payload = request_with_retry(url, headers=headers, params=params)
            results = payload.get("results", [])
            if not results:
                break

            for row in results:
                period = row.get("period", {})
                dt_utc_str = period.get("datetimeFrom", {}).get("utc")
                if dt_utc_str:
                    records.append({"timestamp_utc": dt_utc_str, param_name: row.get("value")})

            print(f"    Sensor {sensor_id} ({param_name}) [{str_from[:10]} -> {str_to[:10]}] p.{page}: +{len(results)}")
            if len(results) < 1000:
                break
            page += 1
            time.sleep(0.35)

        cur_start = cur_end
        time.sleep(0.35)

    if not records:
        return pd.DataFrame(columns=["timestamp_utc7", param_name])

    df = pd.DataFrame(records)
    df["timestamp_utc7"] = pd.to_datetime(df["timestamp_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
    df[param_name] = pd.to_numeric(df[param_name], errors="coerce")
    return df[["timestamp_utc7", param_name]].drop_duplicates(subset=["timestamp_utc7"], keep="last")


# ==============================================================================
# 3. HÀM GỌI OPEN-METEO: KHÍ TƯỢNG & CAMS THAM CHIẾU (TÁCH CỘT RIÊNG)
# ==============================================================================
def fetch_openmeteo_weather(lat: float, lon: float, start_local: pd.Timestamp, end_local: pd.Timestamp) -> pd.DataFrame:
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_local.strftime("%Y-%m-%d"),
        "end_date": end_local.strftime("%Y-%m-%d"),
        "hourly": ",".join(OPENMETEO_WEATHER_VARS),
        "timezone": LOCAL_TZ,
    }
    payload = request_with_retry(url, params=params)
    hourly = payload.get("hourly", {})

    df_weather = pd.DataFrame({"timestamp_utc7": pd.to_datetime(hourly["time"]).tz_localize(LOCAL_TZ)})
    for col in OPENMETEO_WEATHER_VARS:
        df_weather[col] = pd.to_numeric(hourly.get(col), errors="coerce")
    return df_weather


def fetch_openmeteo_cams_reference(lat: float, lon: float, start_local: pd.Timestamp, end_local: pd.Timestamp) -> pd.DataFrame:
    """Lấy đầu ra mô hình CAMS từ Open-Meteo lưu thành cột tham chiếu riêng, KHÔNG ghi đè trạm thật."""
    url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_local.strftime("%Y-%m-%d"),
        "end_date": end_local.strftime("%Y-%m-%d"),
        "hourly": "pm2_5,pm10",
        "timezone": LOCAL_TZ,
    }
    payload = request_with_retry(url, params=params)
    hourly = payload.get("hourly", {})

    df_cams = pd.DataFrame({"timestamp_utc7": pd.to_datetime(hourly["time"]).tz_localize(LOCAL_TZ)})
    df_cams["pm25_cams_ref"] = pd.to_numeric(hourly.get("pm2_5"), errors="coerce")
    df_cams["pm10_cams_ref"] = pd.to_numeric(hourly.get("pm10"), errors="coerce")
    return df_cams


# ==============================================================================
# 4. PIPELINE HỢP NHẤT BẢNG 1 & KIỂM TRA TỶ LỆ GIỜ HỢP LỆ GỐC (>= 80%)
# ==============================================================================
def build_table1() -> pd.DataFrame:
    if OPENAQ_API_KEY == "DIEN_API_KEY_CUA_BAN_VAO_DAY":
        raise ValueError("Vui lòng điền OPENAQ_API_KEY trước khi chạy script.")

    end_ts_local = pd.to_datetime(END_UTC, utc=True).tz_convert(LOCAL_TZ)
    all_stations_dfs = []

    ordered_cols = [
        "location_id",
        "station_name",
        "city",
        "is_monitor",
        "timestamp_utc7",
        "pm25",
        "pm10",
        "pm25_cams_ref",
        "pm10_cams_ref",
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "wind_speed_10m",
        "wind_direction_10m",
        "boundary_layer_height",
    ]

    for st in STATIONS:
        loc_id = st["location_id"]
        backup_file = OUTPUT_DIR / f"station_{loc_id}_hourly.csv"
        start_ts_local = pd.to_datetime(st["first_utc"], utc=True).tz_convert(LOCAL_TZ)
        print(f"\n>>> Đang xử lý trạm {loc_id} - {st['station_name']} ({st['city']})...")

        full_grid = pd.DataFrame({
            "timestamp_utc7": pd.date_range(start=start_ts_local, end=end_ts_local, freq="1h", tz=LOCAL_TZ)
        })

        # 1. Dữ liệu đo thật từ OpenAQ (giữ nguyên NaN, không đắp dữ liệu mô phỏng)
        sensors = get_pm_sensors(loc_id, OPENAQ_API_KEY)
        print(f"  Tìm thấy sensors: {sensors}")

        df_merged = full_grid.copy()
        for param in ["pm25", "pm10"]:
            if param in sensors:
                df_param = fetch_openaq_sensor_hours(
                    sensors[param], param, st["first_utc"], END_UTC, OPENAQ_API_KEY
                )
                df_merged = df_merged.merge(df_param, on="timestamp_utc7", how="left")
            else:
                df_merged[param] = np.nan

        # 2. Dữ liệu mô hình CAMS tham chiếu từ Open-Meteo (tách cột riêng)
        print("  Đang kéo CAMS tham chiếu từ Open-Meteo Air Quality...")
        df_cams = fetch_openmeteo_cams_reference(st["lat"], st["lon"], start_ts_local, end_ts_local)
        df_merged = df_merged.merge(df_cams, on="timestamp_utc7", how="left")

        # 3. Dữ liệu khí tượng từ Open-Meteo
        print("  Đang kéo khí tượng từ Open-Meteo Weather...")
        df_weather = fetch_openmeteo_weather(st["lat"], st["lon"], start_ts_local, end_ts_local)
        df_merged = df_merged.merge(df_weather, on="timestamp_utc7", how="left")

        # 4. Gắn metadata và lưu checkpoint
        df_merged["location_id"] = loc_id
        df_merged["station_name"] = st["station_name"]
        df_merged["city"] = st["city"]
        df_merged["is_monitor"] = st["is_monitor"]
        df_merged = df_merged[ordered_cols]

        df_merged.to_csv(backup_file, index=False, encoding="utf-8-sig")
        print(f"  [Checkpoint] Đã lưu dự phòng trạm {loc_id} tại: {backup_file}")

        all_stations_dfs.append(df_merged)

    final_df = pd.concat(all_stations_dfs, ignore_index=True)
    final_df["location_id"] = final_df["location_id"].astype("int64")
    final_df["station_name"] = final_df["station_name"].astype("string")
    final_df["city"] = final_df["city"].astype("category")
    final_df["is_monitor"] = final_df["is_monitor"].astype("bool")

    return final_df


if __name__ == "__main__":
    df_table1 = build_table1()

    df_table1.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")
    with sqlite3.connect(DB_PATH) as conn:
        df_export_sql = df_table1.copy()
        df_export_sql["timestamp_utc7"] = df_export_sql["timestamp_utc7"].astype(str)
        df_export_sql["city"] = df_export_sql["city"].astype(str)
        df_export_sql.to_sql("raw_hourly_merged", conn, if_exists="replace", index=False)

    print("\n" + "=" * 70)
    print(f"HOÀN TẤT! Tổng kích thước Bảng 1: {df_table1.shape[0]:,} dòng x {df_table1.shape[1]} cột")
    print(f"Đã lưu tại: {CSV_PATH} và {DB_PATH}")
    print("=" * 70)

    # Báo cáo trung thực điều kiện Go/No-Go dựa trên số đo trạm gốc OpenAQ
    for loc_id, grp in df_table1.groupby("location_id"):
        total_hours = len(grp)
        valid_pm25 = grp["pm25"].notna().sum()
        valid_pct = (valid_pm25 / total_hours) * 100
        status = "ĐẠT (>= 80%)" if valid_pct >= 80 else "KHÔNG ĐẠT (< 80%)"
        print(f"Trạm {loc_id} ({grp['station_name'].iloc[0]}): {valid_pm25:,}/{total_hours:,} giờ hợp lệ ({valid_pct:.2f}%) -> {status}")