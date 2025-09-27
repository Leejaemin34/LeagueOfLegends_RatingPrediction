# -*- coding: utf-8 -*-
"""
Pre-processing pipeline (v25) - 최종 완성본 (NaT 값 처리 및 정렬 문제 최종 해결)

[주요 변경 사항]
1. (FIX) attach_tier_scores_asof 함수 내에서 NaT(Not a Time) 값을 가진 행을 명시적으로 제거하여
   'left keys must be sorted' ValueError를 근본적으로 해결.
2. 전체 코드 흐름 및 안정성 최종 검토 완료.
"""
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

# ============================== Config ==============================
DATA_ROOT    = Path(r"C:/Users/firej/OneDrive/바탕 화면/python/selenium/daily_tracking")
TIER_PKL_DIR = DATA_ROOT / "tier_match_pkl"
MATCH_ROOT   = DATA_ROOT / "match_data"
CAND_DIR     = DATA_ROOT / "candidates_lists"
OUTPUT_DIR   = DATA_ROOT / "processed/z-score_v25_final"

TRAIN_END_DATE = pd.Timestamp("2025-08-06", tz="Asia/Seoul") 
TIERS_EXPECTED = ["IRON", "BRONZE", "SILVER", "GOLD", "STREAMER"]

HIST_LEN = 10
FUT_LEN  = 5

TARGET_FUTURE = "mean_next5"
TARGET_TYPE   = "delta"
MAX_ABS_DELTA = 200

REQUIRED_RAW_FEATURES = [
    'championId', 'individualPosition', 'win', 'assists', 'bountyLevel', 'champExperience', 
    'champLevel', 'consumablesPurchased', 'damageDealtToBuildings', 'damageDealtToObjectives', 
    'damageDealtToTurrets', 'damageSelfMitigated', 'deaths', 'detectorWardsPlaced', 
    'doubleKills', 'dragonKills', 'firstBloodAssist', 'firstBloodKill', 'firstTowerAssist', 
    'firstTowerKill', 'goldEarned', 'goldSpent', 'inhibitorKills', 'inhibitorTakedowns', 
    'inhibitorsLost', 'itemsPurchased', 'killingSprees', 'kills', 'largestCriticalStrike', 
    'largestKillingSpree', 'largestMultiKill', 'longestTimeSpentLiving', 'magicDamageDealt', 
    'magicDamageDealtToChampions', 'magicDamageTaken', 'neutralMinionsKilled', 'pentaKills', 
    'physicalDamageDealt', 'physicalDamageDealtToChampions', 'physicalDamageTaken', 
    'quadraKills', 'sightWardsBoughtInGame', 'spell1Casts', 'spell2Casts', 
    'summoner1Casts', 'summoner2Casts', 'teamId', 'timeCCingOthers', 'timePlayed', 
    'totalDamageDealt', 'totalDamageDealtToChampions', 'totalDamageShieldedOnTeammates', 
    'totalDamageTaken', 'totalHeal', 'totalHealsOnTeammates', 'totalMinionsKilled', 
    'totalTimeCCDealt', 'totalTimeSpentDead', 'totalUnitsHealed', 'tripleKills', 
    'trueDamageDealt', 'trueDamageDealtToChampions', 'trueDamageTaken', 'turretKills', 
    'turretTakedowns', 'turretsLost', 'visionScore', 'visionWardsBoughtInGame', 
    'wardsKilled', 'wardsPlaced'
]
CORE_NUMERIC_FEATURES = [
    'assists', 'bountyLevel', 'champExperience', 'champLevel', 'consumablesPurchased',
    'damageDealtToBuildings', 'damageDealtToObjectives', 'damageDealtToTurrets',
    'damageSelfMitigated', 'deaths', 'detectorWardsPlaced', 'doubleKills',
    'dragonKills', 'firstBloodAssist', 'firstBloodKill', 'firstTowerAssist',
    'firstTowerKill', 'goldEarned', 'goldSpent', 'inhibitorKills',
    'inhibitorTakedowns', 'inhibitorsLost', 'itemsPurchased', 'killingSprees',
    'kills', 'largestCriticalStrike', 'largestKillingSpree', 'largestMultiKill',
    'longestTimeSpentLiving', 'magicDamageDealt', 'magicDamageDealtToChampions',
    'magicDamageTaken', 'neutralMinionsKilled', 'pentaKills', 'physicalDamageDealt',
    'physicalDamageDealtToChampions', 'physicalDamageTaken', 'quadraKills',
    'sightWardsBoughtInGame', 'spell1Casts', 'spell2Casts', 'summoner1Casts',
    'summoner2Casts', 'teamId', 'timeCCingOthers', 'timePlayed', 'totalDamageDealt',
    'totalDamageDealtToChampions', 'totalDamageShieldedOnTeammates',
    'totalDamageTaken', 'totalHeal', 'totalHealsOnTeammates', 'totalMinionsKilled',
    'totalTimeCCDealt', 'totalTimeSpentDead', 'totalUnitsHealed', 'tripleKills',
    'trueDamageDealt', 'trueDamageDealtToChampions', 'trueDamageTaken',
    'turretKills', 'turretTakedowns', 'turretsLost', 'visionScore',
    'visionWardsBoughtInGame', 'wardsKilled', 'wardsPlaced', 'win',
    'championId_winrate'
]
MA_WINDOW_SIZE = 3
MA_TARGET_COLS = ['kills', 'deaths', 'assists', 'goldEarned', 'totalDamageDealtToChampions', 'totalMinionsKilled', 'visionScore']
OHE_TARGET_COLS = ['individualPosition']

# ============================== Helper Functions ==============================
def log(msg: str):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")

def norm_name(name: str) -> str:
    return str(name).strip()

def load_json_utf8(fp: Path):
    last_err = None
    for enc in ("utf-8-sig", "utf-8", "cp949"):
        try:
            with open(fp, "r", encoding=enc) as fh: return json.load(fh)
        except Exception as e: last_err = e; continue
    if fp.is_file(): print(f"Warning: Failed to decode {fp}: {last_err}")
    return None

def precompute_target_encoding(pkl_dir: Path) -> tuple[pd.Series, float]:
    log("타겟 인코딩(챔피언별 승률) 맵 생성 시작...")
    dfs = []
    for fp in pkl_dir.glob("*.pkl"):
        try:
            df = pd.read_pickle(fp)
            if 'championId' in df.columns and 'win' in df.columns:
                dfs.append(df[['championId', 'win']])
        except Exception as e: log(f"Warning: Failed to read PKL {fp}: {e}"); continue
    if not dfs: raise FileNotFoundError(f"타겟 인코딩을 위한 PKL 파일을 찾을 수 없습니다: {pkl_dir}")
    big_df = pd.concat(dfs, ignore_index=True).dropna(subset=['championId', 'win'])
    champion_winrate_map = big_df.groupby('championId')['win'].mean()
    global_winrate_mean = big_df['win'].mean()
    log(f"  - {len(champion_winrate_map)}개 챔피언의 평균 승률 계산 완료 (전역 평균: {global_winrate_mean:.4f}).")
    return champion_winrate_map, global_winrate_mean

def build_tier_reference(pkl_dir: Path, feature_list: list[str]) -> tuple[pd.DataFrame, list[str]]:
    log("1단계: Tier별 통계 레퍼런스(평균/표준편차) 생성 시작...")
    dfs = []
    for fp in pkl_dir.glob("*.pkl"):
        try:
            tier, df = fp.stem.upper(), pd.read_pickle(fp)
            df["tier"] = tier; dfs.append(df)
        except Exception as e: log(f"Warning: Failed to read PKL {fp}: {e}"); continue
    if not dfs: raise FileNotFoundError(f"PKL 파일을 찾을 수 없습니다: {pkl_dir}")
    big = pd.concat(dfs, ignore_index=True)
    numeric_cols = sorted([col for col in feature_list if col in big.columns and col not in OHE_TARGET_COLS])
    log(f"  - 통계 계산에 사용할 수치형 컬럼 {len(numeric_cols)}개 선택 완료.")
    agg = {c: ["mean", "std"] for c in numeric_cols}
    ref = big.groupby(["tier"]).agg(agg)
    ref.columns = [f"{c}_{stat}" for (c, stat) in ref.columns]
    return ref.reset_index(), numeric_cols

def build_score_df(cand_dir: Path) -> pd.DataFrame:
    log("2단계: 일별 점수 데이터 로드 시작...")
    date_re, score_rows = re.compile(r"(\d{4}-\d{2}-\d{2})"), []
    csv_files = [p for pat in ["candidate_*.csv", "candidates_*.csv", "*_candidates.csv"] for p in cand_dir.glob(pat)]
    for csv_file in csv_files:
        try: df = pd.read_csv(csv_file, encoding='utf-8')
        except UnicodeDecodeError: df = pd.read_csv(csv_file, encoding='cp949')
        name_col = "유저 명" if "유저 명" in df.columns else df.columns[0]
        score_cols = [c for c in df.columns if date_re.search(c)]
        for _, row in df.iterrows():
            name_full = norm_name(row[name_col])
            for col in score_cols:
                m = date_re.search(col)
                if not m: continue
                d_key, val = pd.to_datetime(m.group(1)).date(), row[col]
                if isinstance(val, str): val = val.replace(",", "")
                score = pd.to_numeric(val, errors="coerce")
                if not pd.isna(score): score_rows.append({"name": name_full, "day": pd.to_datetime(d_key), "tier_score": int(score)})
    score_df = pd.DataFrame(score_rows)
    if not score_df.empty: score_df = score_df.sort_values(["name", "day"]).reset_index(drop=True)
    log(f"  - 총 {len(score_df):,}개의 점수 데이터 로드 완료.")
    return score_df

def load_all_match_data(match_root: Path, tiers: list[str]) -> pd.DataFrame:
    log("3단계: 모든 유저의 경기 데이터 통합 로드 시작...")
    all_rows = []
    for tier in tiers:
        log(f"  - {tier} Tier 스캔 중...")
        user_dirs = list(match_root.rglob(f"candidates_{tier}/*/"))
        if not user_dirs: log(f"    - 경고: {tier} Tier에 해당하는 사용자 디렉토리를 찾을 수 없습니다."); continue
        for user_dir in tqdm(user_dirs, desc=f"  {tier} Tier 사용자"):
            user_name = norm_name(user_dir.name)
            for fp in user_dir.glob("*.json"):
                json_data = load_json_utf8(fp)
                if not json_data: continue
                info, participants = json_data.get("info", {}), json_data.get("info", {}).get("participants", [])
                pick = next((p for p in participants if norm_name(f'{p.get("riotIdGameName", "")}#{p.get("riotIdTagline", "")}') == user_name or norm_name(p.get("summonerName", "")) == user_name), None)
                if pick is None: continue
                r = {"name": user_name, "tier": tier, "start_ts": pd.to_datetime(info.get("gameStartTimestamp"), unit="ms", utc=True, errors='coerce')}
                for c in REQUIRED_RAW_FEATURES: r[c] = pick.get(c, np.nan)
                all_rows.append(r)
    if not all_rows: log("경고: 통합 로드된 경기 데이터가 없습니다."); return pd.DataFrame()
    df = pd.DataFrame(all_rows).dropna(subset=['start_ts']) # NaT가 된 start_ts를 여기서 사전 제거
    df.sort_values(["name", "start_ts"], inplace=True, ignore_index=True)
    log(f"  - 총 {df.shape[0]:,}개의 경기 데이터 로드 완료.")
    return df

def attach_tier_scores_asof(df: pd.DataFrame, score_df: pd.DataFrame) -> pd.DataFrame:
    if score_df is None or score_df.empty:
        df["tier_score"] = np.nan
        return df

    # Prepare left DataFrame
    df_tmp = df[['name', 'start_ts']].copy()
    df_tmp["day_ts"] = df_tmp["start_ts"].dt.tz_convert("Asia/Seoul").dt.floor("D").dt.tz_localize(None)
    
    # <<<<< FIX: merge_asof를 위해 NaT 값을 가진 행을 명시적으로 제거 >>>>>
    df_tmp.dropna(subset=['name', 'day_ts'], inplace=True)
    
    # 정렬 전 원래 순서를 보존하기 위해 인덱스를 저장
    original_index = df_tmp.index
    df_tmp = df_tmp.sort_values(by=["name", "day_ts"])

    # Prepare right DataFrame
    sub = score_df[score_df["name"].isin(df_tmp["name"].unique())].copy()
    if sub.empty:
        df["tier_score"] = np.nan
        return df
    sub = sub.rename(columns={"day": "day_ts"}).sort_values(["name", "day_ts"])

    # Perform the merge
    # merge_asof는 왼쪽 df의 인덱스를 보존합니다.
    merged = pd.merge_asof(
        df_tmp,
        sub[["name", "day_ts", "tier_score"]],
        on="day_ts",
        by="name",
        direction="backward"
    )

    # 정렬되었던 merged 결과를 원래 순서로 되돌리기 위해 인덱스를 맞춤
    merged = merged.set_index(df_tmp.index)
    
    # 원래 df의 인덱스(original_index)를 사용하여 tier_score를 올바르게 할당
    df['tier_score'] = merged.loc[original_index, 'tier_score']
    
    return df

def pad_pack_user_blocks(user_blocks: list, feat_dim: int) -> tuple[np.ndarray, np.ndarray]:
    if not user_blocks: return np.empty((0, 0, feat_dim), dtype=np.float32), np.empty((0, 0), dtype=bool)
    num_users = len(user_blocks)
    max_sequences = max(b.shape[0] for b in user_blocks)
    X = np.full((num_users, max_sequences, feat_dim), np.nan, dtype=np.float32)
    M = np.zeros((num_users, max_sequences), dtype=bool)
    for i, b in enumerate(user_blocks):
        num_seqs = b.shape[0]
        X[i, :num_seqs, :] = b
        M[i, :num_seqs] = True
    return X, M

def pack_y(y_blocks: list, S_max: int) -> np.ndarray:
    num_users = len(y_blocks)
    Y = np.full((num_users, S_max), np.nan, dtype=np.float32)
    for i, b in enumerate(y_blocks):
        num_seqs = b.shape[0]
        Y[i, :num_seqs] = b
    return Y

# ============================== Main Logic ==============================
def main():
    log("==== 데이터 전처리 파이프라인 시작 (v25 최종) ====")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    champion_winrate_map, global_winrate_mean = precompute_target_encoding(TIER_PKL_DIR)
    ref, numeric_cols_for_stats = build_tier_reference(TIER_PKL_DIR, CORE_NUMERIC_FEATURES)
    score_df = build_score_df(CAND_DIR)
    
    df_all_raw = load_all_match_data(MATCH_ROOT, TIERS_EXPECTED)
    if df_all_raw.empty:
        log("로드된 데이터가 없어 처리를 중단합니다."); return

    log("4단계: 피처 엔지니어링 시작 (타겟 인코딩, 이동 평균)...")
    df_all_raw['championId_winrate'] = df_all_raw['championId'].map(champion_winrate_map).fillna(global_winrate_mean)
    for col in MA_TARGET_COLS:
        if col in df_all_raw.columns:
            df_all_raw[col] = pd.to_numeric(df_all_raw[col], errors='coerce')
    for col in tqdm(MA_TARGET_COLS, desc="  - 이동 평균 계산"):
        if col in df_all_raw.columns:
            df_all_raw[f"{col}_ma{MA_WINDOW_SIZE}"] = df_all_raw.groupby('name')[col].transform(lambda x: x.rolling(window=MA_WINDOW_SIZE, min_periods=MA_WINDOW_SIZE).mean())

    log("5단계: 데이터 정제 시작 (점수 병합, NaN 제거)...")
    initial_rows = len(df_all_raw)
    df_all_raw = attach_tier_scores_asof(df_all_raw, score_df)
    
    cols_to_check_for_nan = MA_TARGET_COLS + [f"{c}_ma{MA_WINDOW_SIZE}" for c in MA_TARGET_COLS] + ['tier_score']
    df_all_processed = df_all_raw.dropna(subset=cols_to_check_for_nan).copy()
    log(f"  - 정제 후 {len(df_all_processed):,} / {initial_rows:,}개의 경기 데이터 남음.")
    if df_all_processed.empty:
        log("정제 후 남은 데이터가 없어 처리를 중단합니다."); return

    log("6단계: OHE 및 Z-Score 정규화 시작...")
    unique_positions = sorted(df_all_processed['individualPosition'].dropna().unique())
    df_all_processed['individualPosition'] = pd.Categorical(df_all_processed['individualPosition'], categories=unique_positions)
    df_all_processed = pd.concat([df_all_processed, pd.get_dummies(df_all_processed['individualPosition'], prefix='pos')], axis=1)
    ohe_pos_cols = [f"pos_{p}" for p in unique_positions]
    df_all_processed = df_all_processed.merge(ref, on="tier", how="left")
    
    cols_to_normalize_for_zscore = [col for col in numeric_cols_for_stats if col in df_all_processed.columns] + [f"{c}_ma{MA_WINDOW_SIZE}" for c in MA_TARGET_COLS if f"{c}_ma{MA_WINDOW_SIZE}" in df_all_processed.columns]
    z_score_cols = []
    for c in tqdm(cols_to_normalize_for_zscore, desc="  - Z-Score 계산"):
        base_col = c.split(f"_ma{MA_WINDOW_SIZE}")[0] if f"_ma{MA_WINDOW_SIZE}" in c else c
        if f"{base_col}_mean" in df_all_processed.columns and f"{base_col}_std" in df_all_processed.columns:
            z_col_name = f"z_{c}"
            df_all_processed[z_col_name] = (df_all_processed[c] - df_all_processed[f"{base_col}_mean"]) / (df_all_processed[f"{base_col}_std"] + 1e-6)
            z_score_cols.append(z_col_name)

    final_step_cols = ['tier_score'] + ohe_pos_cols + z_score_cols

    log("7단계: 최종 시퀀스 생성 시작...")
    train_blocks_X, train_blocks_y, users_train = [], [], []
    test_blocks_X, test_blocks_y, users_test = [], [], []
    feature_names = None
    
    all_users = df_all_processed['name'].unique()
    tqdm_users = tqdm(all_users, desc="  - 사용자별 시퀀스 생성")
    
    for name in tqdm_users:
        df_u = df_all_processed[df_all_processed['name'] == name].sort_values("start_ts").reset_index(drop=True)
        if len(df_u) < HIST_LEN + FUT_LEN: continue
        X_u_list, y_u_list, ts_u_list = [], [], []
        tier_onehot_val = pd.get_dummies(df_u['tier'].iloc[0], columns=TIERS_EXPECTED).reindex(columns=TIERS_EXPECTED, fill_value=0).values.astype(np.float32).flatten()
        
        for i in range(len(df_u) - HIST_LEN - FUT_LEN + 1):
            hist_df = df_u.iloc[i : i + HIST_LEN]
            fut_df = df_u.iloc[i + HIST_LEN : i + HIST_LEN + FUT_LEN]
            if hist_df[final_step_cols].isnull().values.any(): continue
            current_score, future_score = hist_df['tier_score'].iloc[-1], fut_df['tier_score'].mean()
            if pd.isna(current_score) or pd.isna(future_score): continue
            target = future_score - current_score if TARGET_TYPE == 'delta' else future_score
            if MAX_ABS_DELTA is not None and TARGET_TYPE == 'delta' and abs(target) > MAX_ABS_DELTA: continue
            block_features = hist_df[final_step_cols].to_numpy(dtype=np.float32).flatten()
            feat_vec = np.concatenate([block_features, tier_onehot_val])
            X_u_list.append(feat_vec); y_u_list.append(target); ts_u_list.append(hist_df['start_ts'].iloc[-1])
        
        if not X_u_list: continue
        X_u, y_u, ts_u = np.array(X_u_list), np.array(y_u_list), pd.Series(ts_u_list, dtype='datetime64[ns, UTC]')
        if feature_names is None:
            flat_feat_names = [f"t{t}_{c}" for t in range(HIST_LEN) for c in final_step_cols]
            flat_feat_names += [f"tier_oh_{t}" for t in TIERS_EXPECTED]
            feature_names = flat_feat_names

        cutoff_utc = TRAIN_END_DATE.tz_convert("UTC")
        is_train, is_test = ts_u < cutoff_utc, ~is_train
        if is_train.any():
            train_blocks_X.append(X_u[is_train]); train_blocks_y.append(y_u[is_train]); users_train.append(name)
        if is_test.any():
            test_blocks_X.append(X_u[is_test]); test_blocks_y.append(y_u[is_test]); users_test.append(name)

    if not train_blocks_X and not test_blocks_X:
        log("처리 후 유효한 데이터 샘플이 생성되지 않았습니다."); return
        
    log("\n===== 최종 데이터 패딩 및 저장 시작 =====")
    feat_dim = len(feature_names)
    log(f"  - 최종 피처 차원: {feat_dim}, Train 사용자: {len(users_train)}, Test 사용자: {len(users_test)}")

    Xtr, Mtr = pad_pack_user_blocks(train_blocks_X, feat_dim)
    Ytr = pack_y(train_blocks_y, Xtr.shape[1])
    Xte, Mte = pad_pack_user_blocks(test_blocks_X, feat_dim)
    Yte = pack_y(test_blocks_y, Xte.shape[1])

    out_dir = OUTPUT_DIR / "all_tiers"
    out_dir.mkdir(parents=True, exist_ok=True)
    target_spec = { "future": TARGET_FUTURE, "type": TARGET_TYPE, "hist_len": HIST_LEN, "fut_len": FUT_LEN }
    payload_tr = { "X": Xtr, "y": Ytr, "mask": Mtr, "users": users_train, "feature_names": feature_names, "target_spec": target_spec }
    payload_te = { "X": Xte, "y": Yte, "mask": Mte, "users": users_test, "feature_names": feature_names, "target_spec": target_spec }

    joblib.dump(payload_tr, out_dir/"train.pkl", compress=3)
    joblib.dump(payload_te, out_dir/"test.pkl", compress=3)
    log(f"  - 파일 저장 완료: {out_dir}")
    log("==== 모든 데이터 전처리 완료 ====")

if __name__ == "__main__":
    main()