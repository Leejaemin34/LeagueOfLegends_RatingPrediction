# -*- coding: utf-8 -*-
"""
Pre-processing pipeline (v20)

[파이프라인 요약]
1. (개선) 신뢰할 수 있는 핵심 수치 피처를 명시적으로 정의하여 사용. (자동 탐지 방식 폐기)
2. 모든 Tier의 경기 데이터를 종합하여 정의된 핵심 피처들의 Tier별 통계(평균, 표준편차)를 생성.
3. 사용자별 경기 데이터(.json)를 읽고, 일별 점수(.csv)와 매칭.
4. 이동 평균 피처 및 범주형(라인, 챔피언) 원-핫 인코딩 피처 생성.
5. 이동 평균 계산이 불가능한 초기 경기 및 점수 데이터가 없는 경기는 제거.
6. 각 사용자의 시계열 경기 기록을 일정 길이(HIST_LEN)의 시퀀스로 변환.
7. 각 시퀀스(X)는 Z-score로 정규화되고, Tier 정보가 One-hot 벡터로 추가.
8. 최종적으로 모든 사용자의 (X, y) 데이터를 Tier별, Train/Test 세트별로 나누어 .pkl 파일로 저장.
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

def log(msg: str):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")

# ------------------------------ Config ------------------------------------
DATA_ROOT    = Path(r"C:/Users/firej/OneDrive/바탕 화면/python/selenium/daily_tracking")
TIER_PKL_DIR = DATA_ROOT / "tier_match_pkl"
MATCH_ROOT   = DATA_ROOT / "match_data"
CAND_DIR     = DATA_ROOT / "candidates_lists"
OUTPUT_DIR   = DATA_ROOT / "processed/z-score_v20_final"

TRAIN_END_DATE = pd.Timestamp("2025-08-06", tz="Asia/Seoul")
TIERS_EXPECTED = ["IRON", "BRONZE", "SILVER", "GOLD", "STREAMER"]
HIST_LEN = 10
FUT_LEN  = 5
FUT_POINT = 15

TARGET_FUTURE = "mean_next5"
TARGET_TYPE   = "delta"
MAX_ABS_DELTA = 200

# ==============================================================================
# ======[[ FIX: 신뢰할 수 있는 핵심 수치 피처 목록 명시적 정의 ]] ======
# ==============================================================================
# 자동으로 모든 numeric 컬럼을 가져오는 대신, 분석에 사용할 핵심 지표만 직접 선택합니다.
CORE_NUMERIC_FEATURES = [
    'assists', 'champExperience', 'champLevel', 'championId', 'consumablesPurchased',
    'damageDealtToBuildings', 'damageDealtToObjectives', 'damageDealtToTurrets',
    'damageSelfMitigated', 'deaths', 'detectorWardsPlaced', 'doubleKills',
    'dragonKills', 'firstBloodAssist', 'firstBloodKill', 'firstTowerAssist',
    'firstTowerKill', 'goldEarned', 'goldSpent', 'individualPosition',
    'inhibitorKills', 'inhibitorTakedowns', 'inhibitorsLost', 'itemsPurchased',
    'killingSprees', 'kills', 'largestCriticalStrike', 'largestKillingSpree',
    'largestMultiKill', 'longestTimeSpentLiving', 'magicDamageDealt',
    'magicDamageDealtToChampions', 'magicDamageTaken', 'neutralMinionsKilled',
    'pentaKills', 'physicalDamageDealt', 'physicalDamageDealtToChampions',
    'physicalDamageTaken', 'quadraKills', 'sightWardsBoughtInGame',
    'spell1Casts', 'spell2Casts', 'summoner1Casts', 'summoner2Casts',
    'teamId', 'timeCCingOthers', 'timePlayed', 'totalDamageDealt',
    'totalDamageDealtToChampions', 'totalDamageShieldedOnTeammates',
    'totalDamageTaken', 'totalHeal', 'totalHealsOnTeammates',
    'totalMinionsKilled', 'totalTimeCCDealt', 'totalTimeSpentDead',
    'totalUnitsHealed', 'tripleKills', 'trueDamageDealt',
    'trueDamageDealtToChampions', 'trueDamageTaken', 'turretKills',
    'turretTakedowns', 'turretsLost', 'visionScore', 'visionWardsBoughtInGame',
    'wardsKilled', 'wardsPlaced', 'win'
]

MA_WINDOW_SIZE = 3
MA_TARGET_COLS = ['kills', 'deaths', 'assists', 'goldEarned', 'totalDamageDealtToChampions', 'totalMinionsKilled', 'visionScore']
OHE_TARGET_COLS = ['individualPosition', 'championId']
# ==============================================================================

def norm_name(name: str) -> str: return str(name).strip()
def load_json_utf8(fp: Path):
    last_err = None
    for enc in ("utf-8-sig", "utf-8"):
        try:
            with open(fp, "r", encoding=enc) as fh: return json.load(fh)
        except Exception as e: last_err = e; continue
    raise RuntimeError(f"decode-failed {fp}: {last_err}")

def build_tier_reference(pkl_dir: Path, feature_list: list[str]) -> tuple[pd.DataFrame, list[str]]:
    log("1단계: Tier별 통계 레퍼런스(평균/표준편차) 생성 시작...")
    dfs = []
    for fp in pkl_dir.glob("*.pkl"):
        tier = fp.stem.upper()
        df = pd.read_pickle(fp)
        df["tier"] = tier
        dfs.append(df)
    
    if not dfs: raise FileNotFoundError(f"PKL 파일을 찾을 수 없습니다: {pkl_dir}")
    big = pd.concat(dfs, ignore_index=True)
    
    numeric_cols = sorted(list(set(feature_list) - set(OHE_TARGET_COLS)))
    log(f"  - 통계 계산에 사용할 수치형 컬럼 {len(numeric_cols)}개 선택 완료.")
    
    agg = {c: ["mean", "std"] for c in numeric_cols if c in big.columns}
    ref = big.groupby(["tier"]).agg(agg)
    ref.columns = [f"{c}_{stat}" for (c, stat) in ref.columns]
    ref = ref.reset_index()
    return ref, numeric_cols

def build_score_lookup_and_paths(match_root: Path, cand_dir: Path) -> tuple[dict, dict]:
    log("2단계: 일별 점수 및 경기 데이터 경로 취합 시작...")
    date_re = re.compile(r"(\d{4}-\d{2}-\d{2})(?:_(\d{4}))?")
    score_lookup: dict[date, dict[str, int]] = {}
    tier_paths: dict[str, dict[str, list[Path]]] = {}

    def read_csv_robust(path: Path) -> pd.DataFrame:
        for enc in ("utf-8-sig", "utf-8", "cp949"):
            try: return pd.read_csv(path, encoding=enc)
            except Exception: continue
        return pd.read_csv(path)

    csv_files = [p for pat in ["candidate_*.csv", "candidates_*.csv", "*_candidates.csv"] for p in cand_dir.glob(pat)]
    for csv_file in csv_files:
        parts = csv_file.stem.split("_")
        tier = parts[1].upper() if len(parts) > 1 else ""
        df = read_csv_robust(csv_file)
        name_col = "유저 명" if "유저 명" in df.columns else df.columns[0]
        score_cols = [c for c in df.columns if date_re.search(c)]
        for _, row in df.iterrows():
            name_full = norm_name(row[name_col])
            for col in score_cols:
                m = date_re.search(col)
                if not m: continue
                d_key = pd.to_datetime(m.group(1)).date()
                val = row[col]
                if isinstance(val, str): val = val.replace(",", "")
                score = pd.to_numeric(val, errors="coerce")
                if pd.isna(score): continue
                score_lookup.setdefault(d_key, {})[name_full] = int(score)

        names = set(norm_name(x) for x in df[name_col].dropna().astype(str).unique())
        path_map: dict[str, list[Path]] = {nm: [] for nm in names}
        for d in match_root.rglob(f"candidates_{tier}/*"):
            if not d.is_dir(): continue
            nm = norm_name(d.name)
            if nm in names:
                jsons = list(d.rglob("*.json"))
                if jsons: path_map[nm].extend(jsons)
        tier_paths[tier] = {k: v for k, v in path_map.items() if v}
    return score_lookup, tier_paths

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
    merged = pd.merge_asof(df_tmp, sub[["name", "day_ts", "tier_score"]], by="name", left_on="day_ts", right_on="day_ts", direction="backward")
    df["tier_score"] = merged["tier_score"].values
    return df

def build_sequences_flat(df_u: pd.DataFrame, ref: pd.DataFrame, num_cols: list[str], all_ohe_cols: list[str], **kwargs):
    m = df_u.merge(ref, on=["tier"], how="left")
    eps, z_cols, step_cols = 1e-6, [], []
    cols_to_normalize = list(num_cols)
    for c in MA_TARGET_COLS:
        if c in num_cols: cols_to_normalize.append(f"{c}_ma{MA_WINDOW_SIZE}")
    for c in cols_to_normalize:
        if c not in m.columns: continue
        is_ma = f"_ma{MA_WINDOW_SIZE}" in c
        base_col = c.split(f"_ma{MA_WINDOW_SIZE}")[0] if is_ma else c
        if f"{base_col}_mean" not in m.columns: continue
        mu_series, std_series = m[f"{base_col}_mean"], m[f"{base_col}_std"]
        m[c] = pd.to_numeric(m[c], errors="coerce")
        z_col_name = f"z_{c}"
        m[z_col_name] = (m[c] - mu_series) / (std_series + eps)
        z_cols.append(z_col_name)
    if kwargs.get('include_raw_tier_score', True) and "tier_score" in m.columns:
        m["tier_score"] = pd.to_numeric(m["tier_score"], errors="coerce")
        step_cols.append("tier_score")
    step_cols += z_cols
    step_cols += all_ohe_cols
    
    tname = str(m["tier"].iloc[0])
    try: tier_idx = TIERS_EXPECTED.index(tname)
    except ValueError: tier_idx = -1
    oh_dim = len(TIERS_EXPECTED)
    tier_onehot = np.zeros((oh_dim,), dtype=np.float32)
    if tier_idx >= 0: tier_onehot[tier_idx] = 1.0

    X_list, y_list, ts_list = [], [], []
    vals = m.sort_values("start_ts").reset_index(drop=True)
    flat_feat_names = [f"t{t}_{c}" for t in range(kwargs.get('hist', HIST_LEN)) for c in step_cols]
    flat_feat_names += [f"tier_oh_{t}" for t in TIERS_EXPECTED]

    for i in range(len(vals) - kwargs.get('hist', HIST_LEN)):
        hist_df = vals.iloc[i:i+kwargs.get('hist', HIST_LEN)]
        fut_after = vals.iloc[i+kwargs.get('hist', HIST_LEN):]
        if len(fut_after) < kwargs.get('fut_len', FUT_LEN): continue
        if hist_df[step_cols].isnull().values.any(): continue
        
        last_row, future_val = hist_df.iloc[-1], None
        if TARGET_FUTURE == "mean_next5":
            fut_df = fut_after.iloc[:kwargs.get('fut_len', FUT_LEN)]
            if fut_df["tier_score"].isna().any(): continue
            future_val = float(fut_df["tier_score"].mean())
        elif TARGET_FUTURE == "point_t+15":
            if len(fut_after) < kwargs.get('fut_point', FUT_POINT): continue
            row15 = fut_after.iloc[kwargs.get('fut_point', FUT_POINT) - 1]
            if pd.isna(row15["tier_score"]): continue
            future_val = float(row15["tier_score"])
        
        if pd.isna(last_row["tier_score"]) or future_val is None: continue
        current = float(last_row["tier_score"])
        target = future_val - current if TARGET_TYPE == "delta" else future_val
        if MAX_ABS_DELTA is not None and TARGET_TYPE == "delta" and abs(target) > float(MAX_ABS_DELTA): continue
        
        block = hist_df[step_cols].to_numpy(dtype=np.float32).reshape(-1)
        feat_vec = np.concatenate([block, tier_onehot], axis=0)
        X_list.append(feat_vec)
        y_list.append(target)
        ts_list.append(last_row["start_ts"])
    
    stats = {
        "kept": len(X_list)
    }
    return X_list, y_list, ts_list, flat_feat_names, stats

def pad_pack_user_blocks(user_blocks: list[np.ndarray], feat_dim: int):
    U = len(user_blocks)
    S_max = max((b.shape[0] for b in user_blocks), default=0)
    X = np.full((U, S_max, feat_dim), np.nan, dtype=np.float32)
    M = np.zeros((U, S_max), dtype=bool)
    for u, b in enumerate(user_blocks):
        if b.size > 0:
            s = b.shape[0]
            X[u, :s, :] = b
            M[u, :s] = True
    return X, M

def pack_y(y_blocks: list[np.ndarray], S_max: int):
    # <<<<< FIX: UnboundLocalError 수정 >>>>>
    U = len(y_blocks)
    Y = np.full((U, S_max), np.nan, dtype=np.float32)
    for u, yb in enumerate(y_blocks):
        if yb.size > 0:
            s = yb.shape[0]
            Y[u, :s] = yb
    return Y

def process_tier(tier: str, paths_map: dict, ref: pd.DataFrame, num_cols: list[str], score_df: pd.DataFrame, all_positions: list, all_champions: list):
    log(f"===== Tier '{tier}' 처리 시작 ({len(paths_map):,} 명) =====")
    if not paths_map: return

    train_blocks_X, train_blocks_y, users_train = [], [], []
    test_blocks_X, test_blocks_y, users_test = [], [], []
    feature_names = None

    for name in tqdm(paths_map.keys(), desc=f"  {tier} Tier 사용자"):
        paths = paths_map.get(name, [])
        if not paths: continue
        
        load_cols = set(CORE_NUMERIC_FEATURES) | set(OHE_TARGET_COLS)
        rows = []
        for fp in paths:
            json_data = load_json_utf8(fp)
            if not json_data: continue
            info, participants = json_data.get("info", {}), json_data.get("info", {}).get("participants", [])
            pick = next((p for p in participants if norm_name(f'{p.get("riotIdGameName", "")}#{p.get("riotIdTagline", "")}') == name or norm_name(p.get("summonerName", "")) == name), None)
            if pick is None: continue
            r = {"name": name, "tier": tier, "start_ts": pd.to_datetime(info.get("gameStartTimestamp"), unit="ms", utc=True, errors='coerce')}
            
            challenges = pick.get("challenges", {})
            for col in load_cols:
                if col.startswith("ch_"):
                    r[col] = challenges.get(col[3:], np.nan)
                else:
                    r[col] = pick.get(col, np.nan)
            rows.append(r)
        
        if not rows: continue
        df_u = pd.DataFrame(rows).dropna(subset=['start_ts'])
        df_u.sort_values("start_ts", inplace=True, ignore_index=True)
        df_u["date"] = df_u["start_ts"].dt.tz_convert("Asia/Seoul").dt.floor("D")
        
        for col in MA_TARGET_COLS:
            df_u[col] = pd.to_numeric(df_u[col], errors='coerce')
        df_u.dropna(subset=MA_TARGET_COLS, inplace=True)
        for col in MA_TARGET_COLS:
            df_u[f"{col}_ma{MA_WINDOW_SIZE}"] = df_u[col].rolling(window=MA_WINDOW_SIZE, min_periods=MA_WINDOW_SIZE).mean()
        
        ma_cols = [f"{c}_ma{MA_WINDOW_SIZE}" for c in MA_TARGET_COLS]
        df_u.dropna(subset=[c for c in ma_cols if c in df_u.columns], inplace=True)
        
        df_u = attach_tier_scores_asof(df_u, score_df)
        df_u.dropna(subset=['tier_score'], inplace=True)
        
        if len(df_u) < HIST_LEN + FUT_LEN: continue

        all_ohe_cols = []
        if 'individualPosition' in OHE_TARGET_COLS:
            pos_cols = [f"pos_{p}" for p in all_positions]
            all_ohe_cols.extend(pos_cols)
            df_u['individualPosition'] = pd.Categorical(df_u['individualPosition'], categories=all_positions)
            df_u = pd.concat([df_u, pd.get_dummies(df_u['individualPosition'], prefix='pos')], axis=1)
        
        if 'championId' in OHE_TARGET_COLS:
            champ_cols = [f"champ_{c}" for c in all_champions]
            all_ohe_cols.extend(champ_cols)
            df_u['championId'] = pd.Categorical(df_u['championId'], categories=all_champions)
            df_u = pd.concat([df_u, pd.get_dummies(df_u['championId'], prefix='champ')], axis=1)

        X_u, y_u, ts_u, feat_cols, _ = build_sequences_flat(df_u, ref, num_cols, all_ohe_cols, hist=HIST_LEN, fut_len=FUT_LEN)
        if not X_u: continue
        if feature_names is None: feature_names = feat_cols
        
        X_u, y_u, ts_u = np.array(X_u), np.array(y_u), pd.Series(ts_u, dtype='datetime64[ns, UTC]')
        cutoff_utc = TRAIN_END_DATE.tz_convert("UTC")
        
        # <<<<< FIX: UnboundLocalError 수정을 위해 두 줄로 분리 >>>>>
        is_train = ts_u < cutoff_utc
        is_test = ~is_train
        
        if is_train.any():
            train_blocks_X.append(X_u[is_train]); train_blocks_y.append(y_u[is_train]); users_train.append(name)
        if is_test.any():
            test_blocks_X.append(X_u[is_test]); test_blocks_y.append(y_u[is_test]); users_test.append(name)

    if not train_blocks_X and not test_blocks_X:
        log(f"  - '{tier}': 유효한 데이터 샘플이 생성되지 않았습니다."); return [], []
        
    log(f"  - '{tier}': 샘플 생성 완료. Train 사용자: {len(users_train)}, Test 사용자: {len(users_test)}")

    # =====[ NEW: Tier별 타겟(y) 값 분포 통계 출력 ]=====
    log(f"\n  --- '{tier}' Tier 타겟(점수 변화량) 분포 통계 ---")
    all_y_blocks_tier = train_blocks_y + test_blocks_y
    if all_y_blocks_tier:
        tier_y_values = np.concatenate(all_y_blocks_tier)
        y_series = pd.Series(tier_y_values)
        print("    점수 변화량(y) 기술 통계:")
        print(y_series.describe().round(4))
        print(f"\n    평균 절대 변화량 (MAE의 Baseline): {y_series.abs().mean():.4f}")
        print("    ---------------------------------------------------\n")
    else:
        log("  - 생성된 샘플이 없어 통계를 계산할 수 없습니다.\n")
    # =======================================================
    
    feat_dim = len(feature_names)
    Xtr, Mtr = pad_pack_user_blocks(train_blocks_X, feat_dim)
    Ytr = pack_y(train_blocks_y, Xtr.shape[1])
    Xte, Mte = pad_pack_user_blocks(test_blocks_X, feat_dim)
    Yte = pack_y(test_blocks_y, Xte.shape[1])

    out_dir = OUTPUT_DIR / tier.lower()
    out_dir.mkdir(parents=True, exist_ok=True)
    target_spec = { "future": TARGET_FUTURE, "type": TARGET_TYPE, "hist_len": HIST_LEN, "fut_len": FUT_LEN }
    payload_tr = { "X": Xtr, "y": Ytr, "mask": Mtr, "users": users_train, "feature_names": feature_names, "target_spec": target_spec }
    payload_te = { "X": Xte, "y": Yte, "mask": Mte, "users": users_test, "feature_names": feature_names, "target_spec": target_spec }
    joblib.dump(payload_tr, out_dir/"train.pkl", compress=3)
    joblib.dump(payload_te, out_dir/"test.pkl", compress=3)
    log(f"  - 파일 저장 완료: {out_dir}")
    
    return train_blocks_y, test_blocks_y

def main():
    log("==== 데이터 전처리 파이프라인 시작 ====")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    ref, num_cols = build_tier_reference(TIER_PKL_DIR, CORE_NUMERIC_FEATURES)
    score_lookup, tier_paths = build_score_lookup_and_paths(MATCH_ROOT, CAND_DIR)

    score_rows = [{"name": nm, "day": pd.to_datetime(d), "tier_score": sc} for d, name_map in score_lookup.items() for nm, sc in name_map.items()]
    score_df = pd.DataFrame(score_rows)
    if not score_df.empty:
        score_df = score_df.sort_values(["name", "day"]).reset_index(drop=True)

    unique_vals = {c: set() for c in OHE_TARGET_COLS}
    for fp in TIER_PKL_DIR.glob("*.pkl"):
        df = pd.read_pickle(fp)
        for col in OHE_TARGET_COLS:
            if col in df.columns: unique_vals[col].update(df[col].dropna().unique())
    all_positions = sorted(list(unique_vals.get('individualPosition', set())))
    all_champion_ids = sorted(list(unique_vals.get('championId', set())))

    for tier in TIERS_EXPECTED:
        process_tier(tier, tier_paths.get(tier, {}), ref, num_cols, score_df, all_champion_ids, all_positions)

    log("==== 모든 Tier 데이터 전처리 완료 ====")

if __name__ == "__main__":
    main()