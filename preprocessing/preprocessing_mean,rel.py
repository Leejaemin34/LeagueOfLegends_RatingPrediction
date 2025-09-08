# -*- coding: utf-8 -*-

# 유저 10 경기 지표 + 티어 별 평균 + 지표 - 티어 평균

"""
Pre-processing pipeline (v14)
- Output per tier is a 3D tensor: (num_users, num_samples_per_user, num_features)
- Each user forms a block (2nd dim = that user's number of samples, padded to S_max with NaN)
- Each sample vector = concat(10 matches × per-step features) + tier mean vector
- We also save a boolean mask with the same first two dims: True=valid sample
- Train/Test split by cutoff; saved separately per tier
"""

from __future__ import annotations
from pathlib import Path
import json
import re
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
from datetime import datetime, date
import warnings
from pandas.errors import PerformanceWarning, SettingWithCopyWarning

warnings.simplefilter("ignore", category=PerformanceWarning)
warnings.simplefilter("ignore", category=SettingWithCopyWarning)

# ------------------------------ Logging -----------------------------------

def log(msg: str):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")

# ------------------------------ Config ------------------------------------
DATA_ROOT    = Path(r"C:/Users/firej/OneDrive/바탕 화면/python/selenium/daily_tracking")
TIER_PKL_DIR = DATA_ROOT / "tier_match_pkl"      # IRON.pkl, GOLD.pkl, ...
MATCH_ROOT   = DATA_ROOT / "match_data"          # .../<date>/candidates_<TIER>/<name#TAG>/*.json
CAND_DIR     = DATA_ROOT / "candidates_lists"    # candidate_<TIER>.csv, ...
OUTPUT_DIR   = DATA_ROOT / "processed" / "mean-rel"

TRAIN_END_DATE = pd.Timestamp("2025-07-30", tz="Asia/Seoul")
TIERS_EXPECTED = ["IRON", "BRONZE", "SILVER", "GOLD", "STREAMER"]
HIST_LEN = 10
FUT_LEN  = 5

# Numeric fields to ignore when computing means
SKIP_FIELDS_NUMERIC = {
    "participantId", "teamId", "championId", "puuid", "summonerId",
    "spell1Id", "spell2Id", "item0", "item1", "item2", "item3",
    "item4", "item5", "item6", "perks", "challenges", "individualPosition"
}

# ---------------------- Utility: name + robust JSON loader -----------------

def norm_name(name: str) -> str:
    return str(name).strip()

def load_json_utf8(fp: Path):
    last_err = None
    for enc in ("utf-8-sig", "utf-8"):
        try:
            with open(fp, "r", encoding=enc) as fh:
                return json.load(fh)
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"decode-failed {fp}: {last_err}")

# ---------------------- Tier reference (tier-only) -------------------------

def build_tier_reference(pkl_dir: Path):
    log("Building tier reference (tier-level means only)...")
    dfs, numeric_cols = [], set()
    for fp in pkl_dir.glob("*.pkl"):
        tier = fp.stem.upper()
        df = pd.read_pickle(fp)
        df["tier"] = tier
        dfs.append(df)
        log(f"  loaded {fp.name} with {len(df):,} rows")
    big = pd.concat(dfs, ignore_index=True)

    # Detect numeric columns, coerce numeric-looking object columns
    for col in big.columns:
        if col in SKIP_FIELDS_NUMERIC:
            continue
        if big[col].dtype.kind in "if":
            numeric_cols.add(col)
        elif big[col].dtype == "O":
            coerced = pd.to_numeric(big[col], errors="coerce")
            if coerced.notna().sum() >= max(100, int(0.1 * len(big))):
                big[col] = coerced
                numeric_cols.add(col)

    if not numeric_cols:
        raise RuntimeError("No numeric columns found in tier PKLs. Check PKL schema.")

    agg = {c: "mean" for c in numeric_cols}
    ref = big.groupby(["tier"], as_index=False).agg(agg)
    ref = ref.rename(columns={c: f"{c}_avg" for c in numeric_cols})
    log(f"  reference ready: {len(ref):,} rows | numeric columns: {len(numeric_cols)} | group key: tier")
    return ref, sorted(numeric_cols)

# --------- Candidate CSVs -> score lookup and name->json path mapping ------

def build_score_lookup_and_paths(match_root: Path, cand_dir: Path):
    log("Building score lookup and JSON path map from candidate CSVs...")
    date_re = re.compile(r"(\d{4}-\d{2}-\d{2})")
    score_lookup: dict[date, dict[str, int]] = {}
    tier_paths: dict[str, dict[str, list[Path]]] = {}

    def read_csv_robust(path: Path) -> pd.DataFrame:
        for enc in ("utf-8-sig", "utf-8", "cp949"):
            try:
                return pd.read_csv(path, encoding=enc)
            except Exception:
                continue
        return pd.read_csv(path)

    csv_pattern = "candidates_*.csv"
    csv_files: list[Path] = []
    csv_files.extend(cand_dir.glob(csv_pattern))
    if not csv_files:
        log(f"WARNING: no candidate CSVs found in {cand_dir}")

    for csv_file in csv_files:
        parts = csv_file.stem.split("_")
        tier = parts[1].upper() if len(parts) > 1 else ""
        df = read_csv_robust(csv_file)

        name_col = "유저 명" if "유저 명" in df.columns else df.columns[0]
        log(f"  processing {csv_file.name} with name column '{name_col}' ({len(df):,} rows)")

        # 1) Build score lookup: date -> {name#tag: score}
        score_cols = [c for c in df.columns if date_re.search(c)]
        if not score_cols:
            log(f"    WARNING: no date columns detected in {csv_file.name}")
        for _, row in df.iterrows():
            name_full = norm_name(row[name_col])
            for col in score_cols:
                m = date_re.search(col)
                if not m:
                    continue
                d_key = pd.to_datetime(m.group(1)).date()
                val = row[col]
                score = pd.to_numeric(val, errors="coerce")
                if pd.isna(score):
                    continue
                score_lookup.setdefault(d_key, {})[name_full] = int(score)

        # 2) Map this tier's names -> JSON file paths by exact folder name
        names = set(norm_name(x) for x in df[name_col].dropna().astype(str).unique())
        path_map: dict[str, list[Path]] = {nm: [] for nm in names}

        for d in match_root.rglob(f"candidates_{tier}/*"):
            if not d.is_dir():
                continue
            nm = norm_name(d.name)
            if nm in names:
                jsons = list(d.rglob("*.json"))
                if jsons:
                    path_map[nm].extend(jsons)
        tier_paths[tier] = {k: v for k, v in path_map.items() if v}
        log(f"    {tier}: matched {len(tier_paths[tier])} users with JSON files by exact folder name")

    all_dates = sorted(score_lookup.keys())
    if all_dates:
        log(f"  score lookup dates: {len(all_dates)} unique days | range: {all_dates[0]} ~ {all_dates[-1]}")
    else:
        log("  score lookup dates: NONE")
    return score_lookup, tier_paths

# ---------------- as-of attach: forward-fill by name -----------------------

def attach_tier_scores_asof(df: pd.DataFrame, score_df: pd.DataFrame) -> pd.DataFrame:
    if score_df is None or score_df.empty:
        df["tier_score"] = np.nan
        return df
    df_tmp = df.copy()
    df_tmp["day_ts"] = pd.to_datetime(df_tmp["date"].dt.date)
    df_tmp.sort_values(["name", "day_ts"], inplace=True)
    sub = score_df[score_df["name"].isin(df_tmp["name"].unique())].copy()
    if sub.empty:
        df["tier_score"] = np.nan
        return df
    sub = sub.rename(columns={"day": "day_ts"}).sort_values(["name", "day_ts"])
    merged = pd.merge_asof(
        df_tmp,
        sub[["name", "day_ts", "tier_score"]],
        by="name",
        left_on="day_ts",
        right_on="day_ts",
        direction="backward",
        allow_exact_matches=True,
    )
    df["tier_score"] = merged["tier_score"].values
    return df

# ---------------- Feature engineering & sequence flatten -------------------

def build_sequences_flat(df_u: pd.DataFrame, ref: pd.DataFrame, num_cols: list[str], hist=HIST_LEN, fut=FUT_LEN):
    m = df_u.merge(ref, on=["tier"], how="left").copy()

    # Determine usable numeric columns present on both sides
    left_cols  = [c for c in num_cols if c in m.columns]
    right_cols = [f"{c}_avg" for c in left_cols if f"{c}_avg" in m.columns]
    paired     = [(c, f"{c}_avg") for c in left_cols if f"{c}_avg" in m.columns]

    # Coerce to numeric in batch
    if left_cols:
        m[left_cols] = m[left_cols].apply(pd.to_numeric, errors="coerce")
    if right_cols:
        m[right_cols] = m[right_cols].apply(pd.to_numeric, errors="coerce")
    m["tier_score"] = pd.to_numeric(m["tier_score"], errors="coerce")

    # Residuals (vectorized)
    rel_cols = []
    if paired:
        L = m[[c for c, _ in paired]].to_numpy(dtype=np.float32, copy=False)
        R = m[[ca for _, ca in paired]].to_numpy(dtype=np.float32, copy=False)
        delta = L - R
        rel_cols = [f"rel_{c}" for c, _ in paired]
        rel_df = pd.DataFrame(delta, columns=rel_cols, index=m.index)
        m = pd.concat([m, rel_df], axis=1)

    used_num_cols = [c for c, _ in paired]
    step_cols = ["tier_score"] + used_num_cols + rel_cols

    # Precompute tier mean vector (constant per row) for used_num_cols only
    if used_num_cols:
        tier_mean_vec = m[[f"{c}_avg" for c in used_num_cols]].iloc[0].to_numpy(dtype=np.float32)
    else:
        tier_mean_vec = np.empty((0,), dtype=np.float32)

    # Flatten windows: each sample row is [hist*step_cols] (+ tier_mean)
    X_list, y_list, ts_list = [], [], []
    vals = m.sort_values("start_ts").reset_index(drop=True)

    for i in range(len(vals) - hist - 1):
        hist_df  = vals.iloc[i:i+hist]
        last_row = hist_df.iloc[-1]
        next_day = last_row["date"] + pd.Timedelta(days=1)

        fut_after = vals.iloc[i+hist:]
        fut_after = fut_after[fut_after["date"] >= next_day]
        if len(fut_after) < fut:
            continue
        fut_df = fut_after.iloc[:fut]
        if fut_df["tier_score"].isna().any() or pd.isna(last_row["tier_score"]):
            continue

        block = hist_df[step_cols].to_numpy(dtype=np.float32, copy=False).reshape(-1)
        if tier_mean_vec.size:
            feat_vec = np.concatenate([block, tier_mean_vec], axis=0)
        else:
            feat_vec = block

        X_list.append(feat_vec)
        y_list.append(float(fut_df["tier_score"].mean()))
        ts_list.append(last_row["start_ts"])

    # feature names (for reference)
    flat_feat_names = [f"t{t}_{c}" for t in range(HIST_LEN) for c in step_cols]
    flat_feat_names += [f"tier_avg_{c}" for c in used_num_cols]

    return X_list, y_list, ts_list, flat_feat_names

# -------------------------- Padding helpers --------------------------------

def pad_pack_user_blocks(user_blocks: list[np.ndarray], feat_dim: int):
    """Pad variable-length [S_i, F] blocks to [U, S_max, F] with NaN and return (X, mask)."""
    U = len(user_blocks)
    S_max = max((b.shape[0] for b in user_blocks), default=0)
    X = np.full((U, S_max, feat_dim), np.nan, dtype=np.float32)
    M = np.zeros((U, S_max), dtype=bool)
    for u, b in enumerate(user_blocks):
        if b.size == 0:
            continue
        s = b.shape[0]
        X[u, :s, :] = b
        M[u, :s] = True
    return X, M


def pack_y(y_blocks: list[np.ndarray], S_max: int):
    U = len(y_blocks)
    Y = np.full((U, S_max), np.nan, dtype=np.float32)
    for u, yb in enumerate(y_blocks):
        if yb.size == 0:
            continue
        s = yb.shape[0]
        Y[u, :s] = yb
    return Y

# -------------------------- Per-tier processing ----------------------------

def process_tier(tier: str, paths_map: dict[str, list[Path]], ref: pd.DataFrame,
                 num_cols: list[str], score_df: pd.DataFrame):
    log(f"Processing {tier} ({len(paths_map):,} users)...")
    if not paths_map:
        log(f"  {tier}: no users with JSON data; skipped")
        return

    users = sorted(list(paths_map.keys()))

    # Per-user blocks (train/test separated)
    train_blocks_X: list[np.ndarray] = []
    train_blocks_y: list[np.ndarray] = []
    test_blocks_X:  list[np.ndarray] = []
    test_blocks_y:  list[np.ndarray] = []

    feature_names = None

    for name in tqdm(users, desc=f"users in {tier}"):
        paths = paths_map[name]
        rows = []
        for fp in paths:
            try:
                j = load_json_utf8(fp)
            except Exception:
                continue
            info = j.get("info", {})
            parts = info.get("participants", [])
            target = norm_name(name)
            pick = None
            for p in parts:
                g = p.get("riotIdGameName")
                t = p.get("riotIdTagline")
                if g and t and norm_name(f"{g}#{t}") == target:
                    pick = p; break
                sn = p.get("summonerName", "")
                if isinstance(sn, str) and "#" in sn and norm_name(sn) == target:
                    pick = p; break
            if pick is None:
                continue
            r = {
                "name": target,
                "tier": tier,
                "start_ts": pd.to_datetime(info.get("gameStartTimestamp"), unit="ms", utc=True),
            }
            for c in num_cols:
                if c.startswith("ch_"):
                    r[c] = (pick.get("challenges", {}) or {}).get(c[3:], np.nan)
                else:
                    r[c] = pick.get(c, np.nan)
            rows.append(r)
        if not rows:
            # append empty placeholders for alignment
            train_blocks_X.append(np.empty((0, 0), dtype=np.float32))
            train_blocks_y.append(np.empty((0,), dtype=np.float32))
            test_blocks_X.append(np.empty((0, 0), dtype=np.float32))
            test_blocks_y.append(np.empty((0,), dtype=np.float32))
            continue

        df_u = pd.DataFrame(rows)
        df_u["date"] = df_u["start_ts"].dt.tz_convert("Asia/Seoul").dt.floor("D")
        df_u.sort_values("start_ts", inplace=True, ignore_index=True)

        # as-of attach score by name
        df_u = attach_tier_scores_asof(df_u, score_df)
        if df_u["tier_score"].isna().all():
            train_blocks_X.append(np.empty((0, 0), dtype=np.float32))
            train_blocks_y.append(np.empty((0,), dtype=np.float32))
            test_blocks_X.append(np.empty((0, 0), dtype=np.float32))
            test_blocks_y.append(np.empty((0,), dtype=np.float32))
            continue

        X_u, y_u, ts_u, feat_cols = build_sequences_flat(df_u, ref, num_cols)
        if not X_u:
            train_blocks_X.append(np.empty((0, 0), dtype=np.float32))
            train_blocks_y.append(np.empty((0,), dtype=np.float32))
            test_blocks_X.append(np.empty((0, 0), dtype=np.float32))
            test_blocks_y.append(np.empty((0,), dtype=np.float32))
            continue

        if feature_names is None:
            feature_names = feat_cols
        X_u = np.asarray(X_u, dtype=np.float32)
        y_u = np.asarray(y_u, dtype=np.float32)
        ts_u = pd.to_datetime(pd.Series(ts_u))

        cutoff_utc = TRAIN_END_DATE.tz_convert("UTC")
        is_test  = ts_u >= cutoff_utc
        is_train = ~is_test

        train_blocks_X.append(X_u[is_train])
        train_blocks_y.append(y_u[is_train])
        test_blocks_X.append(X_u[is_test])
        test_blocks_y.append(y_u[is_test])

    if not feature_names:
        log(f"  {tier}: no valid sequences; skipped")
        return

    # Determine feature dimension
    feat_dim = 0
    for blk in train_blocks_X + test_blocks_X:
        if blk.size > 0:
            feat_dim = blk.shape[1]
            break
    if feat_dim == 0:
        log(f"  {tier}: no valid sequences; skipped (empty feature dim)")
        return

    # Replace empty (0,0) with (0, F) to enable padding
    def fix_shape(blocks):
        fixed = []
        for b in blocks:
            if b.size == 0:
                fixed.append(np.empty((0, feat_dim), dtype=np.float32))
            else:
                fixed.append(b)
        return fixed

    train_blocks_X = fix_shape(train_blocks_X)
    test_blocks_X  = fix_shape(test_blocks_X)

    # Pad-pack to 3D (U, S_max, F) and pack y/mask
    Xtr, Mtr = pad_pack_user_blocks(train_blocks_X, feat_dim)
    Xte, Mte = pad_pack_user_blocks(test_blocks_X,  feat_dim)
    Ytr = pack_y(train_blocks_y, Xtr.shape[1])
    Yte = pack_y(test_blocks_y,  Xte.shape[1])

    users = sorted(list(paths_map.keys()))

    tier_out = OUTPUT_DIR / tier.lower()
    tier_out.mkdir(parents=True, exist_ok=True)

    payload_tr = {
        "X": Xtr,                 # (U, S_max_tr, F)
        "y": Ytr,                 # (U, S_max_tr)
        "mask": Mtr,              # (U, S_max_tr)
        "users": users,           # (U,)
        "feature_names": feature_names,
        "hist_len": HIST_LEN,
        "fut_len": FUT_LEN,
    }
    payload_te = {
        "X": Xte,                 # (U, S_max_te, F)
        "y": Yte,                 # (U, S_max_te)
        "mask": Mte,              # (U, S_max_te)
        "users": users,
        "feature_names": feature_names,
        "hist_len": HIST_LEN,
        "fut_len": FUT_LEN,
    }

    joblib.dump(payload_tr, tier_out / f"mean-rel_seq10_next5_{tier.lower()}_train.pkl", compress=3)
    joblib.dump(payload_te, tier_out / f"mean-rel_seq10_next5_{tier.lower()}_test.pkl",  compress=3)

    log(f"  {tier}: saved train {payload_tr['X'].shape}, test {payload_te['X'].shape} | users={len(users)} | F={len(feature_names)}")

# --------------------------------- Main -----------------------------------

def main():
    log("==== Starting preprocessing ====")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ref, num_cols = build_tier_reference(TIER_PKL_DIR)
    score_lookup, tier_paths = build_score_lookup_and_paths(MATCH_ROOT, CAND_DIR)

    # Build score dataframe for as-of merge
    score_rows = []
    for d, name_map in score_lookup.items():
        for nm, sc in name_map.items():
            score_rows.append({"name": nm, "day": pd.to_datetime(d), "tier_score": sc})
    score_df = pd.DataFrame(score_rows)
    if not score_df.empty:
        score_df = score_df.sort_values(["name", "day"]).reset_index(drop=True)

    for tier in TIERS_EXPECTED:
        process_tier(tier, tier_paths.get(tier, {}), ref, num_cols, score_df)

    log("==== Preprocessing complete ====")

if __name__ == "__main__":
    main()
