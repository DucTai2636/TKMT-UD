import sys
from pathlib import Path
import pandas as pd

Q_MAP = {"1": "dang_tin", "2": "loi", "3": "chua_xac_dinh"}
E_MAP = {"1": "trong_dot", "2": "ngoai_dot", "3": "chua_xac_dinh"}

def detect_hints(row: pd.Series) -> str:
    hints = []
    if pd.notna(row.get("valid_hours")) and row["valid_hours"] < 18:
        hints.append(f"thieu_gio({int(row['valid_hours'])}h)")
    if pd.notna(row.get("pm25_daily_std")) and row["pm25_daily_std"] == 0:
        hints.append("ket_cam_bien(std=0)")
    if pd.notna(row.get("pm25_cams_ref_mean")) and row["pm25_cams_ref_mean"] > 0:
        ratio = row["pm25_daily_mean"] / row["pm25_cams_ref_mean"]
        if ratio > 2.2 or ratio < 0.35:
            hints.append(f"lech_CAMS(x{ratio:.2f})")
    if pd.notna(row.get("rain_sum")) and row["rain_sum"] >= 10 and row["pm25_daily_mean"] > 60:
        hints.append(f"mua_lon({row['rain_sum']:.1f}mm)_PM25_cao")
    if pd.notna(row.get("pm25_daily_mean")) and row["pm25_daily_mean"] > 50:
        hints.append("vuot_50_ug/m3")
    return ", ".join(hints) if hints else "binh_thuong"

def main(csv_path: Path) -> None:
    df = pd.read_csv(csv_path, dtype={"quality_label": str, "episode_label": str, "evidence_note": str})
    for col in ["quality_label", "episode_label", "evidence_note"]:
        df[col] = df[col].fillna("")

    for idx, row in df.iterrows():
        if row["quality_label"].strip() in Q_MAP.values() and row["episode_label"].strip() in E_MAP.values():
            continue
        print("\n" + "=" * 70)
        print(f"[{idx + 1}/{len(df)}] {row.get('station_id')} | Ngay: {row.get('date')} | Gio hop le: {row.get('valid_hours')}")
        print(f"PM2.5: prev={row.get('prev_pm25'):.1f} -> HIEN TAI={row.get('pm25_daily_mean'):.1f} (std={row.get('pm25_daily_std', float('nan')):.2f}) -> next={row.get('next_pm25'):.1f}")
        print(f"Doi chieu: CAMS={row.get('pm25_cams_ref_mean', float('nan')):.1f} | Gio={row.get('wind_speed_mean', float('nan')):.1f} m/s | Mua={row.get('rain_sum', float('nan')):.1f} mm")
        print(f"Goi y: {detect_hints(row)}")

        while (q := input("  1) Chat luong [1=dang_tin, 2=loi, 3=chua_xac_dinh, q=thoat]: ").strip().lower()) not in Q_MAP:
            if q == "q":
                df.to_csv(csv_path, index=False, encoding="utf-8")
                print("Da luu tien do.")
                return
        while (e := input("  2) Dot o nhiem [1=trong_dot, 2=ngoai_dot, 3=chua_xac_dinh]: ").strip()) not in E_MAP:
            pass
        note = input("  3) Ghi chu ngan (Enter de lay goi y): ").strip()

        df.at[idx, "quality_label"] = Q_MAP[q]
        df.at[idx, "episode_label"] = E_MAP[e]
        df.at[idx, "evidence_note"] = note if note else detect_hints(row)
        df.to_csv(csv_path, index=False, encoding="utf-8")

    print(f"\nDa cham xong 100% ({len(df)} dong) tai {csv_path}!")

if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("golden_labels/.."))