import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

VALID_QUALITY = {"dang_tin", "loi", "chua_xac_dinh"}
VALID_EPISODE = {"trong_dot", "ngoai_dot", "chua_xac_dinh"}


def cohens_kappa_with_ci(y1: pd.Series, y2: pd.Series, n_boot: int = 2000, seed: int = 42) -> dict:
    s1 = y1.astype(str).str.strip().str.lower()
    s2 = y2.astype(str).str.strip().str.lower()
    valid_set = VALID_QUALITY | VALID_EPISODE
    valid = s1.isin(valid_set) & s2.isin(valid_set)
    a, b = s1[valid].values, s2[valid].values
    n = len(a)
    if n == 0:
        return {"n": 0, "kappa": None, "ci_analytical_95": None, "ci_boot_95": None}

    labels = sorted(set(a) | set(b))
    k = len(labels)
    idx_map = {lbl: i for i, lbl in enumerate(labels)}
    conf = np.zeros((k, k), dtype=float)
    for x, y in zip(a, b):
        conf[idx_map[x], idx_map[y]] += 1.0

    p_mat = conf / n
    po = float(np.trace(p_mat))
    row_m, col_m = p_mat.sum(axis=1), p_mat.sum(axis=0)
    pe = float(np.sum(row_m * col_m))

    if np.isclose(1.0 - pe, 0.0):
        kappa, se_k = 1.0, 0.0
    else:
        kappa = (po - pe) / (1.0 - pe)
        t1 = sum(p_mat[i, i] * (1.0 - (row_m[i] + col_m[i]) * (1.0 - kappa)) ** 2 for i in range(k))
        t2 = ((1.0 - kappa) ** 2) * sum(
            p_mat[i, j] * (col_m[i] + row_m[j]) ** 2 for i in range(k) for j in range(k) if i != j
        )
        t3 = (kappa - pe * (1.0 - kappa)) ** 2
        se_k = float(np.sqrt(max(0.0, (t1 + t2 - t3) / (n * ((1.0 - pe) ** 2)))))

    ci_ana = [round(max(-1.0, kappa - 1.96 * se_k), 4), round(min(1.0, kappa + 1.96 * se_k), 4)]

    rng = np.random.default_rng(seed)
    boot_k = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ba, bb = a[idx], b[idx]
        b_po = np.mean(ba == bb)
        b_pe = sum(np.mean(ba == lbl) * np.mean(bb == lbl) for lbl in labels)
        boot_k.append(1.0 if np.isclose(1.0 - b_pe, 0.0) else (b_po - b_pe) / (1.0 - b_pe))
    ci_boot = [round(float(np.percentile(boot_k, 2.5)), 4), round(float(np.percentile(boot_k, 97.5)), 4)]

    return {
        "n": int(n),
        "po": round(po, 4),
        "pe": round(pe, 4),
        "kappa": round(float(kappa), 4),
        "ci_analytical_95": ci_ana,
        "ci_boot_95": ci_boot,
    }


def load_station_clean(csv_path: Path, default_station_id: str) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Khong tim thay tep: {csv_path}")
    df = pd.read_csv(csv_path)

    date_col = next((c for c in ["date", "timestamp", "datetime", "time"] if c in df.columns), None)
    pm_col = next(
        (c for c in ["pm25_daily_mean", "pm25_station", "pm25", "pm2_5", "pm25_mean", "value"] if c in df.columns),
        None,
    )
    if date_col is None or pm_col is None:
        raise KeyError(f"Thieu cot ngay hoac PM2.5 trong {csv_path.name}. Cot hien co: {list(df.columns)}")

    if date_col != "date":
        df = df.rename(columns={date_col: "date"})
    if pm_col != "pm25_daily_mean":
        df = df.rename(columns={pm_col: "pm25_daily_mean"})
    df["station_id"] = default_station_id

    df = df.sort_values("date").reset_index(drop=True)
    df["prev_pm25"] = df["pm25_daily_mean"].shift(1)
    df["next_pm25"] = df["pm25_daily_mean"].shift(-1)

    display_cols = [
        "station_id", "station_name", "city", "date", "valid_hours",
        "prev_pm25", "pm25_daily_mean", "next_pm25",
        "pm25_daily_max", "pm25_daily_std", "pm25_cams_ref_mean",
        "temp_mean", "rh_mean", "rain_sum", "wind_speed_mean",
    ]
    keep_cols = [c for c in display_cols if c in df.columns]
    return df[keep_cols].copy()


def make_pilot_v2_50(
    hn_csv: Path,
    hcm_csv: Path,
    out_dir: Path,
    exclude_csvs: list[Path],
    dev_tail_days: int = 365,
    seed: int = 2026,
) -> None:
    rng = np.random.default_rng(seed)

    used_keys = set()
    for ex_path in exclude_csvs:
        if ex_path.exists():
            ex_df = pd.read_csv(ex_path)
            used_keys.update(zip(ex_df["station_id"].astype(str), ex_df["date"].astype(str).str[:10]))

    pilot_parts = []
    for st_id, path in [("hn_2161292", hn_csv), ("cmt8_3276359", hcm_csv)]:
        df = load_station_clean(path, st_id)
        if dev_tail_days > 0 and len(df) > dev_tail_days:
            df = df.iloc[-dev_tail_days:].reset_index(drop=True)

        # Loai bo toan bo ngay da dung o Pilot V1
        df["_day"] = df["date"].astype(str).str[:10]
        df = df[~df.apply(lambda r: (r["station_id"], r["_day"]) in used_keys, axis=1)].drop(columns=["_day"]).reset_index(drop=True)

        valid_h = df["valid_hours"] if "valid_hours" in df.columns else pd.Series(24, index=df.index)
        pm = df["pm25_daily_mean"]
        std = df["pm25_daily_std"] if "pm25_daily_std" in df.columns else pd.Series(np.nan, index=df.index)
        cams = df["pm25_cams_ref_mean"] if "pm25_cams_ref_mean" in df.columns else pd.Series(np.nan, index=df.index)
        rain = df["rain_sum"] if "rain_sum" in df.columns else pd.Series(0.0, index=df.index)
        ratio = pm / cams.replace(0, np.nan)

        # Tang 1: Nghi loi cam bien (ket std=0, am/vo ly, hoac lech CAMS cuc doan khi troi kho)
        m_fault = (valid_h >= 12) & (
            (std == 0) | (pm <= 0) | (pm > 220) | ((ratio > 2.5) & (rain.fillna(0) == 0)) | ((ratio < 0.20) & (cams > 50))
        )
        # Tang 2: Vuot nguong o nhiem (>50 ug/m3)
        m_high = (valid_h >= 12) & (~m_fault) & (pm > 50)
        # Tang 3: Thieu gio (<12h)
        m_lowh = valid_h < 12
        # Tang 4: Ngay binh thuong con lai
        m_norm = (valid_h >= 12) & (~m_fault) & (~m_high)

        def pick(mask, k):
            pool_idx = df[mask].index.to_numpy()
            if len(pool_idx) == 0:
                return np.array([], dtype=int)
            return rng.choice(pool_idx, size=min(k, len(pool_idx)), replace=False)

        idx_f = pick(m_fault, 4)
        idx_h = pick(m_high, 7)
        idx_l = pick(m_lowh, 3)
        picked = np.concatenate([idx_f, idx_h, idx_l])

        rem_norm = np.setdiff1d(df[m_norm].index.to_numpy(), picked)
        idx_n = rng.choice(rem_norm, size=min(25 - len(picked), len(rem_norm)), replace=False)
        chosen = np.sort(np.concatenate([picked, idx_n]))

        print(f"[{st_id}] Da chon {len(chosen)} ngay (nghi_loi={len(idx_f)}, >50={len(idx_h)}, <12h={len(idx_l)}, thuong={len(idx_n)})")
        pilot_parts.append(df.iloc[chosen])

    pilot = pd.concat(pilot_parts, ignore_index=True)
    pilot["quality_label"] = ""
    pilot["episode_label"] = ""
    pilot["evidence_note"] = ""

    out_dir.mkdir(parents=True, exist_ok=True)
    pilot.to_csv(out_dir / "pilot_v2_50_rater1.csv", index=False)
    pilot.to_csv(out_dir / "pilot_v2_50_rater2.csv", index=False)
    print(f"Da xuat phieu Pilot V2 ({len(pilot)} ngay doc lap) tai: {out_dir}")


def run_kappa_and_diff(r1_csv: Path, r2_csv: Path, out_dir: Path, prefix: str) -> None:
    r1 = pd.read_csv(r1_csv)
    r2 = pd.read_csv(r2_csv)
    m = pd.merge(
        r1,
        r2[["station_id", "date", "quality_label", "episode_label", "evidence_note"]],
        on=["station_id", "date"],
        suffixes=("_r1", "_r2"),
        validate="one_to_one",
    )

    rep = {
        "stage": prefix,
        "kappa_quality": cohens_kappa_with_ci(m["quality_label_r1"], m["quality_label_r2"]),
        "kappa_episode": cohens_kappa_with_ci(m["episode_label_r1"], m["episode_label_r2"]),
    }
    (out_dir / f"{prefix}_kappa_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

    diff = m[
        (m["quality_label_r1"].astype(str).str.strip() != m["quality_label_r2"].astype(str).str.strip())
        | (m["episode_label_r1"].astype(str).str.strip() != m["episode_label_r2"].astype(str).str.strip())
    ].copy()
    diff["final_quality_label"] = ""
    diff["final_episode_label"] = ""
    diff["adjudication_note"] = ""
    diff.to_csv(out_dir / f"{prefix}_disagreements.csv", index=False)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    print(f"So dong can phan xu: {len(diff)} -> {out_dir / f'{prefix}_disagreements.csv'}")


def freeze_adjudicated(r1_csv: Path, r2_csv: Path, diff_csv: Path, out_dir: Path, out_name: str) -> None:
    r1 = pd.read_csv(r1_csv)
    r2 = pd.read_csv(r2_csv)
    m = pd.merge(
        r1,
        r2[["station_id", "date", "quality_label", "episode_label", "evidence_note"]],
        on=["station_id", "date"],
        suffixes=("_r1", "_r2"),
        validate="one_to_one",
    ).set_index(["station_id", "date"])

    m["final_quality_label"] = m["quality_label_r1"].astype(str).str.strip().str.lower()
    m["final_episode_label"] = m["episode_label_r1"].astype(str).str.strip().str.lower()
    m["adjudication_note"] = m["evidence_note_r1"].fillna("").astype(str)

    if diff_csv.exists():
        adj = pd.read_csv(diff_csv)
        if len(adj) > 0:
            adj["final_quality_label"] = adj["final_quality_label"].astype(str).str.strip().str.lower()
            adj["final_episode_label"] = adj["final_episode_label"].astype(str).str.strip().str.lower()
            if (set(adj["final_quality_label"]) - VALID_QUALITY) or (set(adj["final_episode_label"]) - VALID_EPISODE):
                raise ValueError("Con dong chua dien nhan hop le trong file phan xu!")
            adj["adjudication_note"] = adj["adjudication_note"].fillna("").astype(str)
            m.update(adj.set_index(["station_id", "date"])[["final_quality_label", "final_episode_label", "adjudication_note"]])

    frozen = m.reset_index()
    out_file = out_dir / out_name
    frozen.to_csv(out_file, index=False)
    sha = hashlib.sha256(out_file.read_bytes()).hexdigest()
    print(f"Da dong bang Golden Labels tai {out_file} | SHA256: {sha}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--step", choices=["pilot_v2", "kappa", "freeze"], default="pilot_v2")
    p.add_argument("--hn_csv", type=Path, default=Path("data/processed/hn_2161292_train_dev_fixed.csv"))
    p.add_argument("--hcm_csv", type=Path, default=Path("data/processed/cmt8_3276359_train_dev.csv"))
    p.add_argument("--r1_csv", type=Path, default=Path("golden_labels/pilot_50_rater1.csv"))
    p.add_argument("--r2_csv", type=Path, default=Path("golden_labels/pilot_50_rater2.csv"))
    p.add_argument("--diff_csv", type=Path, default=Path("golden_labels/pilot_disagreements.csv"))
    p.add_argument("--exclude_csvs", type=Path, nargs="*", default=[Path("golden_labels/pilot_50_rater1.csv")])
    p.add_argument("--out_dir", type=Path, default=Path("golden_labels"))
    p.add_argument("--out_name", type=str, default="golden_labels_v1_frozen.csv")
    p.add_argument("--prefix", type=str, default="pilot_v2")
    args = p.parse_args()

    if args.step == "pilot_v2":
        make_pilot_v2_50(args.hn_csv, args.hcm_csv, args.out_dir, args.exclude_csvs)
    elif args.step == "kappa":
        run_kappa_and_diff(args.r1_csv, args.r2_csv, args.out_dir, args.prefix)
    else:
        freeze_adjudicated(args.r1_csv, args.r2_csv, args.diff_csv, args.out_dir, args.out_name)