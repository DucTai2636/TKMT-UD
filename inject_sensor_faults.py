from pathlib import Path
import numpy as np
import pandas as pd

OUT_DIR = Path("data/synthetic_faults")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_clean_series(csv_path: Path, station_id: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    date_col = next(c for c in ["date", "timestamp", "datetime", "time"] if c in df.columns)
    pm_col = next(c for c in ["pm25_daily_mean", "pm25_station", "pm25", "pm2_5", "pm25_mean", "value"] if c in df.columns)
    df = df.rename(columns={date_col: "date", pm_col: "pm25_clean"}).sort_values("date").reset_index(drop=True)
    df["station_id"] = station_id
    if "valid_hours" in df.columns:
        df = df[df["valid_hours"] >= 12].copy()
    df = df[df["pm25_clean"].notna() & (df["pm25_clean"] > 0)].reset_index(drop=True)
    return df


def inject_faults_cao_wu_wang(df: pd.DataFrame, fault_rate: float = 0.15, seed: int = 42) -> pd.DataFrame:
    """
    Bơm 4 kịch bản lỗi cảm biến theo Cao, Wu & Wang trên chuỗi sạch:
    1. stuck: kẹt giá trị không đổi (std = 0)
    2. drift: trôi điểm 0 cộng dồn theo thời gian
    3. spike: xung gai đơn điểm/cụm điểm
    4. precision_deg: tăng phương sai nhiễu trắng
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    n = len(out)
    out["pm25_observed"] = out["pm25_clean"].astype(float)
    out["fault_type"] = "none"
    out["is_fault_gt"] = 0

    occupied = np.zeros(n, dtype=bool)
    target_fault_days = int(round(n * fault_rate))
    fault_types = ["stuck", "drift", "spike", "precision_deg"]
    per_type_budget = max(1, target_fault_days // len(fault_types))

    # 1. Stuck (kẹt cảm biến 3-5 ngày liên tiếp, std = 0)
    count = 0
    while count < per_type_budget:
        start = int(rng.integers(5, n - 10))
        length = int(rng.integers(3, 6))
        if not occupied[start - 1 : start + length + 1].any():
            stuck_val = float(out.loc[start - 1, "pm25_clean"])
            out.loc[start : start + length - 1, "pm25_observed"] = stuck_val
            if "pm25_daily_std" in out.columns:
                out.loc[start : start + length - 1, "pm25_daily_std"] = 0.0
            if "pm25_daily_max" in out.columns:
                out.loc[start : start + length - 1, "pm25_daily_max"] = stuck_val
            out.loc[start : start + length - 1, "fault_type"] = "stuck"
            out.loc[start : start + length - 1, "is_fault_gt"] = 1
            occupied[start : start + length] = True
            count += length

    # 2. Drift (trôi điểm 0 cộng dồn 5-8 ngày liên tiếp)
    count = 0
    while count < per_type_budget:
        start = int(rng.integers(5, n - 12))
        length = int(rng.integers(5, 9))
        if not occupied[start - 1 : start + length + 1].any():
            direction = rng.choice([-1.0, 1.0])
            step_bias = direction * float(rng.uniform(4.5, 8.0))
            biases = step_bias * np.arange(1, length + 1)
            new_vals = np.clip(out.loc[start : start + length - 1, "pm25_clean"].values + biases, 1.0, None)
            out.loc[start : start + length - 1, "pm25_observed"] = new_vals
            out.loc[start : start + length - 1, "fault_type"] = "drift"
            out.loc[start : start + length - 1, "is_fault_gt"] = 1
            occupied[start : start + length] = True
            count += length

    # 3. Spike (xung gai đơn điểm hoặc 2 điểm nhọn)
    count = 0
    while count < per_type_budget:
        idx = int(rng.integers(2, n - 2))
        if not occupied[idx - 1 : idx + 2].any():
            spike_mag = float(rng.uniform(65.0, 140.0))
            out.loc[idx, "pm25_observed"] = out.loc[idx, "pm25_clean"] + spike_mag
            if "pm25_daily_max" in out.columns:
                out.loc[idx, "pm25_daily_max"] = max(float(out.loc[idx, "pm25_daily_max"]), out.loc[idx, "pm25_observed"] * 1.4)
            out.loc[idx, "fault_type"] = "spike"
            out.loc[idx, "is_fault_gt"] = 1
            occupied[idx] = True
            count += 1

    # 4. Precision degradation (nhiễu trắng phương sai lớn kéo dài 4-6 ngày)
    count = 0
    while count < per_type_budget:
        start = int(rng.integers(5, n - 10))
        length = int(rng.integers(4, 7))
        if not occupied[start - 1 : start + length + 1].any():
            noise = rng.normal(0.0, 22.0, size=length)
            new_vals = np.clip(out.loc[start : start + length - 1, "pm25_clean"].values + noise, 1.0, None)
            out.loc[start : start + length - 1, "pm25_observed"] = new_vals
            if "pm25_daily_std" in out.columns:
                out.loc[start : start + length - 1, "pm25_daily_std"] = out.loc[start : start + length - 1, "pm25_daily_std"].fillna(10.0) + 18.0
            out.loc[start : start + length - 1, "fault_type"] = "precision_deg"
            out.loc[start : start + length - 1, "is_fault_gt"] = 1
            occupied[start : start + length] = True
            count += length

    # Cập nhật lại biến trễ trên chuỗi quan sát (để mô hình không nhìn trộm giá trị sạch)
    out["prev_pm25_obs"] = out["pm25_observed"].shift(1)
    out["next_pm25_obs"] = out["pm25_observed"].shift(-1)
    return out


if __name__ == "__main__":
    all_parts = []
    for st_id, p, sd in [
        ("hn_2161292", Path("data/processed/hn_2161292_train_dev_fixed.csv"), 101),
        ("cmt8_3276359", Path("data/processed/cmt8_3276359_train_dev.csv"), 202),
    ]:
        clean_df = load_clean_series(p, st_id)
        # Chỉ bơm nhiễu trên 30% đuôi chuỗi (vùng Test) để giữ tập Train/Calib sạch hoặc có kiểm soát
        split_idx = int(len(clean_df) * 0.70)
        train_cal = clean_df.iloc[:split_idx].copy()
        train_cal["pm25_observed"] = train_cal["pm25_clean"]
        train_cal["fault_type"] = "none"
        train_cal["is_fault_gt"] = 0
        train_cal["prev_pm25_obs"] = train_cal["pm25_observed"].shift(1)
        train_cal["next_pm25_obs"] = train_cal["pm25_observed"].shift(-1)

        test_faulted = inject_faults_cao_wu_wang(clean_df.iloc[split_idx:].reset_index(drop=True), fault_rate=0.18, seed=sd)
        combined = pd.concat([train_cal, test_faulted], ignore_index=True)
        combined.to_csv(OUT_DIR / f"{st_id}_with_synthetic_faults.csv", index=False)
        all_parts.append(test_faulted)
        print(f"[{st_id}] Test rows={len(test_faulted)} | Fault breakdown:\n{test_faulted['fault_type'].value_counts().to_dict()}")

    pd.concat(all_parts, ignore_index=True).to_csv(OUT_DIR / "vn_test_synthetic_faults_all.csv", index=False)
    print("\nDa xuat xong bo du lieu bom loi tong hop tai: data/synthetic_faults/")