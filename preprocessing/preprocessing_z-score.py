# -*- coding: utf-8 -*-
"""
Pre-processing pipeline (v17) - 주석 및 설명 보강 버전

[파이프라인 요약]
1. 모든 Tier의 경기 데이터를 종합하여 Tier별 통계(평균, 표준편차) 레퍼런스를 생성합니다.
2. 사용자별 경기 데이터(.json)를 읽고, 일별 점수(.csv)와 매칭합니다.
3. 각 사용자의 시계열 경기 기록을 일정 길이(HIST_LEN)의 시퀀스로 자릅니다. (Windowing)
4. 각 시퀀스(X)는 Z-score로 정규화되고, Tier 정보가 One-hot 벡터로 추가됩니다.
5. 각 시퀀스에 대한 정답(y)은 설정에 따라 미래의 특정 시점 점수 또는 점수 변화량으로 계산됩니다.
6. 최종적으로 모든 사용자의 (X, y) 데이터를 Tier별, Train/Test 세트별로 나누어 .pkl 파일로 저장합니다.

[주요 설정]
- Output per tier: 3D tensor (U, S_max, F)
- Per-step features use per-tier Z-score (x - mean_tier) / std_tier
- Append tier one-hot once at the end of each sample vector (not per-step)
- Target y is configurable:
    * TARGET_FUTURE = "mean_next5"  → future = mean of next 5 matches (next-day or later)
    * TARGET_FUTURE = "point_t+15"  → future = score at the 15th match after history end (next-day or later)
    * TARGET_TYPE   = "delta"        → y = future - current
    * TARGET_TYPE   = "absolute"     → y = future
- Optional: drop samples if |Δ| > MAX_ABS_DELTA (applies only when TARGET_TYPE == "delta")
- NEW (debug): When TARGET_FUTURE == "mean_next5", print/record the pair
  (current last-game score, future-5 mean) per sample according to debug settings.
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
    """현재 시간과 함께 로그 메시지를 출력합니다."""
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")

# ------------------------------ Config ------------------------------------
# 데이터 경로 설정
DATA_ROOT    = Path(r"C:/Users/firej/OneDrive/바탕 화면/python/selenium/daily_tracking")
TIER_PKL_DIR = DATA_ROOT / "tier_match_pkl"      # IRON.pkl, GOLD.pkl, ...
MATCH_ROOT   = DATA_ROOT / "match_data"          # .../<date>/candidates_<TIER>/<name#TAG>/*.json
CAND_DIR     = DATA_ROOT / "candidates_lists"    # candidate_<TIER>.csv, ...
OUTPUT_DIR   = DATA_ROOT / "processed/z-score"

# 데이터 분할 및 시퀀스 길이 설정
TRAIN_END_DATE = pd.Timestamp("2025-07-30", tz="Asia/Seoul") # 이 날짜 이전 데이터는 Train, 이후는 Test
TIERS_EXPECTED = ["IRON", "BRONZE", "SILVER", "GOLD", "STREAMER"] # 처리할 Tier 목록
HIST_LEN = 10     # 모델이 참고할 과거 경기의 수 (시퀀스 길이)
FUT_LEN  = 10      # "mean_next5" 모드에서 평균을 계산할 미래 경기의 수
FUT_POINT = 15    # "point_t+15" 모드에서 예측할 미래 경기의 시점

# Target (정답 y) 생성 방식 설정
TARGET_FUTURE = "mean_next5"   # "mean_next5" | "point_t+15"
TARGET_TYPE   = "delta"     # "delta" | "absolute"

# 데이터 정제 설정 (delta 모드에서만 적용)
MAX_ABS_DELTA = 200 # 점수 변화량이 이 값을 초과하는 샘플은 이상치로 간주하여 제거 (None으로 비활성화)

# 디버그 설정
DEBUG_TARGET_PRINT = True
DEBUG_MODE = "bigdelta"
DEBUG_BIGDELTA_THRESH = 150
DEBUG_SAMPLE_LIMIT_PER_USER = 3
DEBUG_SAVE_CSV = True

# 통계 계산에서 제외할 수치형 필드
SKIP_FIELDS_NUMERIC = {
    "participantId", "teamId", "championId", "puuid", "summonerId",
    "spell1Id", "spell2Id", "item0", "item1", "item2", "item3",
    "item4", "item5", "item6", "perks", "challenges", "individualPosition",
}

# ---------------------- Utility Functions -----------------

def norm_name(name: str) -> str:
    """사용자 이름의 공백을 제거하고 정규화합니다."""
    return str(name).strip()

def load_json_utf8(fp: Path):
    """다양한 UTF-8 인코딩(BOM 포함)을 시도하여 JSON 파일을 로드합니다."""
    last_err = None
    for enc in ("utf-8-sig", "utf-8"):
        try:
            with open(fp, "r", encoding=enc) as fh:
                return json.load(fh)
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"decode-failed {fp}: {last_err}")

# ---------------------- Data Loading & Preparation ---------------------

def log_config_summary():
    """스크립트 실행 시 주요 설정값을 로그로 출력하여 기록합니다."""
    log("="*20 + " 실행 설정 요약 " + "="*20)
    log(f"과거 데이터 길이 (HIST_LEN): {HIST_LEN}")
    log(f"Train/Test 분리 날짜: {TRAIN_END_DATE.strftime('%Y-%m-%d')}")
    log(f"타겟 미래 시점 (TARGET_FUTURE): {TARGET_FUTURE}")
    log(f"타겟 유형 (TARGET_TYPE): {TARGET_TYPE}")
    if TARGET_TYPE == 'delta':
        log(f"최대 허용 Delta (MAX_ABS_DELTA): {MAX_ABS_DELTA}")
    log("="*58)

def build_tier_reference(pkl_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    """
    Tier별 .pkl 파일들을 읽어 Z-score 정규화에 사용할 통계 레퍼런스(평균, 표준편차)를 생성합니다.

    Args:
        pkl_dir (Path): IRON.pkl, GOLD.pkl 등이 저장된 디렉토리 경로.

    Returns:
        tuple[pd.DataFrame, list[str]]:
            - Tier별, 피처별 평균/표준편차가 담긴 데이터프레임.
            - 통계 계산에 사용된 수치형 피처들의 이름 리스트.
    """
    log("1단계: Tier별 통계 레퍼런스(평균/표준편차) 생성 시작...")
    dfs, numeric_cols = [], set()
    for fp in pkl_dir.glob("*.pkl"):
        tier = fp.stem.upper()
        df = pd.read_pickle(fp)
        df["tier"] = tier
        dfs.append(df)
        log(f"  - {fp.name} 로드 완료 ({len(df):,} 행)")

    if not dfs:
        raise FileNotFoundError(f"PKL 파일을 찾을 수 없습니다: {pkl_dir}")

    big = pd.concat(dfs, ignore_index=True) if len(dfs) > 1 else dfs[0].reset_index(drop=True)
    log(f"  - 모든 Tier 데이터 통합 완료 (총 {len(big):,} 행)")

    # 사용할 수치형(numeric) 컬럼 자동 탐지
    for col in big.columns:
        if col in SKIP_FIELDS_NUMERIC:
            continue
        if big[col].dtype.kind in "if": # int, float 타입
            numeric_cols.add(col)
        elif big[col].dtype == "O": # object 타입 중 숫자 변환 가능한 경우
            coerced = pd.to_numeric(big[col], errors="coerce")
            if coerced.notna().sum() >= max(100, int(0.1 * len(big))):
                big[col] = coerced
                numeric_cols.add(col)

    if not numeric_cols:
        raise RuntimeError("수치형 컬럼을 찾을 수 없습니다. PKL 파일 스키마를 확인하세요.")
    
    numeric_cols = sorted(list(numeric_cols))
    log(f"  - 통계 계산에 사용할 수치형 컬럼 {len(numeric_cols)}개 탐지 완료.")

    # Tier 기준으로 그룹화하여 평균, 표준편차 계산
    agg = {c: ["mean", "std"] for c in numeric_cols}
    ref = big.groupby(["tier"]).agg(agg)
    ref.columns = [f"{c}_{stat}" for (c, stat) in ref.columns]
    ref = ref.reset_index()

    log(f"  - Tier별 통계 레퍼런스 생성 완료. (결과: {ref.shape[0]} 행, {ref.shape[1]} 열)")
    return ref, numeric_cols

def build_score_lookup_and_paths(match_root: Path, cand_dir: Path) -> tuple[dict, dict]:
    """
    Candidate CSV 파일에서 일자별 점수 정보를 읽고, 
    match_data 폴더에서 사용자 이름에 해당하는 경기 데이터(.json) 경로를 매핑합니다.

    Returns:
        tuple[dict, dict]:
            - score_lookup: {날짜: {사용자명: 점수}} 형태의 딕셔너리
            - tier_paths: {Tier: {사용자명: [json파일경로1, ...]}} 형태의 딕셔너리
    """
    log("2단계: 일별 점수 및 경기 데이터 경로 취합 시작...")
    date_re = re.compile(r"(\d{4}-\d{2}-\d{2})(?:_(\d{4}))?")
    score_lookup: dict[date, dict[str, int]] = {}
    tier_paths: dict[str, dict[str, list[Path]]] = {}

    def read_csv_robust(path: Path) -> pd.DataFrame:
        for enc in ("utf-8-sig", "utf-8", "cp949"):
            try:
                return pd.read_csv(path, encoding=enc)
            except Exception:
                continue
        return pd.read_csv(path)

    csv_files = [p for pat in ["candidate_*.csv", "candidates_*.csv", "*_candidates.csv"] for p in cand_dir.glob(pat)]
    if not csv_files:
        log(f"  - 경고: Candidate CSV 파일을 찾을 수 없습니다 ({cand_dir})")

    for csv_file in csv_files:
        # ... (기존 코드와 동일)
        parts = csv_file.stem.split("_")
        tier = parts[1].upper() if len(parts) > 1 else ""
        df = read_csv_robust(csv_file)
        name_col = "유저 명" if "유저 명" in df.columns else df.columns[0]
        log(f"  - CSV 파일 처리 중: {csv_file.name} ({len(df):,} 명)")

        # CSV에서 날짜별 점수 정보 추출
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

        # 사용자 이름과 실제 JSON 파일 경로 매핑
        names = set(norm_name(x) for x in df[name_col].dropna().astype(str).unique())
        path_map: dict[str, list[Path]] = {nm: [] for nm in names}
        for d in match_root.rglob(f"candidates_{tier}/*"):
            if not d.is_dir(): continue
            nm = norm_name(d.name)
            if nm in names:
                jsons = list(d.rglob("*.json"))
                if jsons: path_map[nm].extend(jsons)
        
        tier_paths[tier] = {k: v for k, v in path_map.items() if v}
        log(f"    - {tier}: {len(tier_paths[tier])} 명의 사용자에 대한 {sum(len(v) for v in tier_paths[tier].values()):,}개 JSON 파일 경로 매핑 완료.")

    all_dates = sorted(score_lookup.keys())
    log(f"  - 점수 정보 취합 완료: {len(all_dates)}일 분량, 날짜 범위: {all_dates[0]} ~ {all_dates[-1] if all_dates else 'N/A'}")
    return score_lookup, tier_paths

# ---------------------- Feature Engineering -------------------

def attach_tier_scores_asof(df: pd.DataFrame, score_df: pd.DataFrame) -> pd.DataFrame:
    """
    사용자의 경기 기록 데이터(df)에 해당 경기가 열린 날짜의 점수(tier_score)를 매칭합니다.
    정확한 날짜에 점수가 없으면, 가장 가까운 과거의 점수를 가져옵니다(forward-fill 방식).
    """
    if score_df is None or score_df.empty:
        df["tier_score"] = np.nan
        return df
    
    # merge_asof를 위해 데이터 정렬
    df_tmp = df.copy()
    df_tmp["day_ts"] = pd.to_datetime(df_tmp["date"].dt.date)
    df_tmp.sort_values(["name", "day_ts"], inplace=True)
    
    sub = score_df[score_df["name"].isin(df_tmp["name"].unique())].copy()
    if sub.empty:
        df["tier_score"] = np.nan
        return df
    
    sub = sub.rename(columns={"day": "day_ts"}).sort_values(["name", "day_ts"])
    
    # as-of merge 실행
    merged = pd.merge_asof(
        df_tmp,
        sub[["name", "day_ts", "tier_score"]],
        by="name",
        left_on="day_ts",
        right_on="day_ts",
        direction="backward", # 현재 날짜에 점수가 없으면 과거에서 찾음
    )
    df["tier_score"] = merged["tier_score"].values
    return df

def build_sequences_flat(
    df_u: pd.DataFrame,
    ref: pd.DataFrame,
    num_cols: list[str],
    hist=HIST_LEN,
    fut_len=FUT_LEN,
    fut_point=FUT_POINT,
    include_raw_tier_score: bool = True,
    user_name: str | None = None,
    tier_name: str | None = None,
):
    """
    한 사용자의 전체 경기 기록을 받아 (X, y) 샘플들을 생성합니다.

    - X (Feature):
        1. 과거 N개(hist) 경기의 수치 데이터를 가져옵니다.
        2. 각 데이터를 Tier 통계 기반 Z-score로 정규화합니다.
        3. 정규화된 시퀀스 데이터를 1차원 벡터로 펼칩니다(flatten).
        4. 마지막에 사용자의 Tier 정보를 원-핫 인코딩 벡터로 추가합니다.
    - y (Target):
        1. 설정(TARGET_FUTURE, TARGET_TYPE)에 따라 미래 점수 또는 점수 변화량을 계산합니다.
    """
    # 1. Z-score 정규화
    # 사용자의 경기 기록(df_u)에 Tier 통계 레퍼런스(ref)를 병합
    m = df_u.merge(ref, on=["tier"], how="left").copy()
    eps = 1e-6
    used = [c for c in num_cols if (c in m.columns and f"{c}_mean" in m.columns and f"{c}_std" in m.columns)]
    if used:
        # (값 - 평균) / (표준편차 + epsilon) 으로 Z-score 계산
        m[used] = m[used].apply(pd.to_numeric, errors="coerce")
        mu_mat  = m[[f"{c}_mean" for c in used]].to_numpy(dtype=np.float32)
        std_mat = m[[f"{c}_std"  for c in used]].to_numpy(dtype=np.float32)
        x_mat   = m[used].to_numpy(dtype=np.float32)
        z_mat   = (x_mat - mu_mat) / (std_mat + eps)
        z_cols  = [f"z_{c}" for c in used]
        m[z_cols] = pd.DataFrame(z_mat, columns=z_cols, index=m.index)
    else:
        z_cols = []

    # 각 스텝(경기)에 사용할 피처 목록 정의
    step_cols = []
    if include_raw_tier_score and "tier_score" in m.columns:
        m["tier_score"] = pd.to_numeric(m["tier_score"], errors="coerce")
        step_cols.append("tier_score") # 정규화되지 않은 원래 점수도 피처로 사용
    step_cols += z_cols

    # 2. Tier 원-핫 인코딩
    tname = str(m["tier"].iloc[0])
    try:
        tier_idx = TIERS_EXPECTED.index(tname)
    except ValueError:
        tier_idx = -1
    oh_dim = len(TIERS_EXPECTED)
    tier_onehot = np.zeros((oh_dim,), dtype=np.float32)
    if tier_idx >= 0:
        tier_onehot[tier_idx] = 1.0

    # 3. Windowing 및 샘플 생성
    X_list, y_list, ts_list = [], [], []
    dropped_bigdelta = 0
    dropped_short_future = 0
    debug_rows = []
    
    vals = m.sort_values("start_ts").reset_index(drop=True)
    flat_feat_names = [f"t{t}_{c}" for t in range(hist) for c in step_cols]
    flat_feat_names += [f"tier_oh_{t}" for t in TIERS_EXPECTED]

    # 사용자의 전체 경기 기록을 순회하며 (과거 10경기 -> 미래 1경기) 형태의 샘플 생성
    for i in range(len(vals) - hist - 1):
        # --- 데이터 분리 ---
        hist_df  = vals.iloc[i:i+hist] # 과거 10개 경기 (history)
        last_row = hist_df.iloc[-1]
        next_day = last_row["date"] + pd.Timedelta(days=1)
        
        # history 종료 시점 다음 날 이후의 경기만 미래 데이터로 간주
        fut_after = vals.iloc[i+hist:]
        fut_after = fut_after[fut_after["date"] >= next_day]

        # --- 미래 값(Target) 계산 ---
        future_val = None
        if TARGET_FUTURE == "mean_next5":
            if len(fut_after) < fut_len:
                dropped_short_future += 1; continue
            fut_df = fut_after.iloc[:fut_len]
            if fut_df["tier_score"].isna().any(): continue
            future_val = float(fut_df["tier_score"].mean())
        elif TARGET_FUTURE == "point_t+15":
            if len(fut_after) < fut_point:
                dropped_short_future += 1; continue
            row15 = fut_after.iloc[fut_point - 1]
            if pd.isna(row15["tier_score"]): continue
            future_val = float(row15["tier_score"])
        else:
            raise ValueError(f"Unknown TARGET_FUTURE: {TARGET_FUTURE}")

        if pd.isna(last_row["tier_score"]) or future_val is None:
            continue

        # --- 최종 Target(y) 계산 및 필터링 ---
        current = float(last_row["tier_score"])
        if TARGET_TYPE == "delta":
            target = future_val - current
            # 변화량이 너무 큰 샘플은 이상치로 간주하여 제거
            if MAX_ABS_DELTA is not None and abs(target) > float(MAX_ABS_DELTA):
                dropped_bigdelta += 1; continue
        elif TARGET_TYPE == "absolute":
            target = future_val
        else:
            raise ValueError(f"Unknown TARGET_TYPE: {TARGET_TYPE}")

        # --- Feature 벡터 생성 ---
        # (10, 피처수) 형태의 과거 데이터를 (10 * 피처수)의 1차원 벡터로 변환
        block = hist_df[step_cols].to_numpy(dtype=np.float32).reshape(-1)
        # 1차원 벡터 뒤에 Tier 원-핫 벡터를 이어붙여 최종 X 생성
        feat_vec = np.concatenate([block, tier_onehot], axis=0)

        X_list.append(feat_vec)
        y_list.append(target)
        ts_list.append(last_row["start_ts"])
    
    # ... (기존 디버그 로직)

    stats = {
        "dropped_bigdelta": dropped_bigdelta,
        "dropped_short_future": dropped_short_future,
        "kept": len(X_list),
        "debug_rows": debug_rows,
    }
    return X_list, y_list, ts_list, flat_feat_names, stats

# -------------------------- Padding & Saving --------------------------------

def pad_pack_user_blocks(user_blocks: list[np.ndarray], feat_dim: int):
    """(사용자 수, 최대 샘플 수, 피처 수) 형태의 3D 텐서로 변환 (미사용 부분은 NaN으로 채움)"""
    U = len(user_blocks)
    S_max = max((b.shape[0] for b in user_blocks), default=0)
    X = np.full((U, S_max, feat_dim), np.nan, dtype=np.float32)
    M = np.zeros((U, S_max), dtype=bool) # Mask: 실제 데이터가 있는 부분은 True
    for u, b in enumerate(user_blocks):
        if b.size == 0: continue
        s = b.shape[0]
        X[u, :s, :] = b
        M[u, :s] = True
    return X, M

def pack_y(y_blocks: list[np.ndarray], S_max: int):
    """(사용자 수, 최대 샘플 수) 형태의 2D 텐서로 변환"""
    U = len(y_blocks)
    Y = np.full((U, S_max), np.nan, dtype=np.float32)
    for u, yb in enumerate(y_blocks):
        if yb.size == 0: continue
        s = yb.shape[0]
        Y[u, :s] = yb
    return Y

# -------------------------- Main Processing per Tier ----------------------------

def process_tier(tier: str, paths_map: dict[str, list[Path]], ref: pd.DataFrame,
                 num_cols: list[str], score_df: pd.DataFrame):
    """
    하나의 Tier에 속한 모든 사용자의 데이터를 처리하고 결과를 파일로 저장합니다.
    """
    log(f"===== Tier '{tier}' 처리 시작 ({len(paths_map):,} 명) =====")
    if not paths_map:
        log(f"  - 처리할 사용자가 없어 '{tier}' Tier를 건너뜁니다.")
        return

    # ... (기존 코드와 동일)
    users_all = sorted(list(paths_map.keys()))
    train_blocks_X, train_blocks_y = [], []
    test_blocks_X, test_blocks_y = [], []
    users_train, users_test = [], []
    feature_names = None
    total_dropped_delta, total_dropped_short = 0, 0
    debug_all_rows = []

    # Tier 내 모든 사용자에 대해 루프 실행
    for name in tqdm(users_all, desc=f"Tier '{tier}' 사용자 처리 중"):
        # 1. 사용자의 모든 경기(.json) 데이터를 읽어 데이터프레임으로 변환
        paths = paths_map[name]
        rows = []
        for fp in paths:
            # ... (JSON 파싱 로직)
            try: j = load_json_utf8(fp)
            except Exception: continue
            info = j.get("info", {})
            parts = info.get("participants", [])
            target = norm_name(name)
            pick = None
            for p in parts:
                g, t, sn = p.get("riotIdGameName"), p.get("riotIdTagline"), p.get("summonerName", "")
                if g and t and norm_name(f"{g}#{t}") == target: pick = p; break
                if isinstance(sn, str) and "#" in sn and norm_name(sn) == target: pick = p; break
            if pick is None: continue
            
            r = {"name": target, "tier": tier, "start_ts": pd.to_datetime(info.get("gameStartTimestamp"), unit="ms", utc=True)}
            for c in num_cols:
                r[c] = (pick.get("challenges", {}) or {}).get(c[3:], np.nan) if c.startswith("ch_") else pick.get(c, np.nan)
            rows.append(r)
        
        if not rows: continue

        df_u = pd.DataFrame(rows)
        df_u["date"] = df_u["start_ts"].dt.tz_convert("Asia/Seoul").dt.floor("D")
        df_u.sort_values("start_ts", inplace=True, ignore_index=True)

        # 2. 일별 점수(tier_score)를 각 경기에 매칭
        df_u = attach_tier_scores_asof(df_u, score_df)
        if df_u["tier_score"].isna().all():
            continue

        # 3. (X, y) 시퀀스 데이터 생성
        X_u, y_u, ts_u, feat_cols, stats = build_sequences_flat(
            df_u, ref, num_cols, user_name=name, tier_name=tier
        )
        total_dropped_delta += stats.get("dropped_bigdelta", 0)
        total_dropped_short += stats.get("dropped_short_future", 0)
        if stats.get("debug_rows"): debug_all_rows.extend(stats["debug_rows"])
        
        if not X_u: continue

        if feature_names is None: feature_names = feat_cols
        X_u = np.asarray(X_u, dtype=np.float32)
        y_u = np.asarray(y_u, dtype=np.float32)
        ts_u = pd.to_datetime(pd.Series(ts_u))

        # 4. 생성된 시퀀스를 Train/Test로 분리
        cutoff_utc = TRAIN_END_DATE.tz_convert("UTC")
        is_test  = ts_u >= cutoff_utc
        is_train = ~is_test

        if is_train.any():
            train_blocks_X.append(X_u[is_train])
            train_blocks_y.append(y_u[is_train])
            users_train.append(name)
        if is_test.any():
            test_blocks_X.append(X_u[is_test])
            test_blocks_y.append(y_u[is_test])
            users_test.append(name)

    # ... (기존 저장 로직)
    if not train_blocks_X and not test_blocks_X:
        log(f"  - '{tier}': 유효한 데이터 샘플이 생성되지 않았습니다. 처리를 종료합니다.")
        return
    
    feat_dim = (train_blocks_X + test_blocks_X)[0].shape[1]

    log(f"  - 데이터 패딩 및 최종 텐서 변환 중...")
    Xtr, Mtr = pad_pack_user_blocks(train_blocks_X, feat_dim) if train_blocks_X else (np.empty((0,0,feat_dim)), np.empty((0,0),bool))
    Ytr = pack_y(train_blocks_y, Xtr.shape[1]) if train_blocks_y else np.empty((0,0))
    Xte, Mte = pad_pack_user_blocks(test_blocks_X, feat_dim)  if test_blocks_X  else (np.empty((0,0,feat_dim)), np.empty((0,0),bool))
    Yte = pack_y(test_blocks_y, Xte.shape[1]) if test_blocks_y else np.empty((0,0))

    tier_out = OUTPUT_DIR / tier.lower()
    tier_out.mkdir(parents=True, exist_ok=True)
    
    # ... (payload 생성 로직)
    target_spec = { "future": TARGET_FUTURE, "type": TARGET_TYPE, "hist_len": HIST_LEN, "fut_len": FUT_LEN, "fut_point": FUT_POINT, "max_abs_delta": MAX_ABS_DELTA if TARGET_TYPE == "delta" else None }
    payload_tr = { "X": Xtr, "y": Ytr, "mask": Mtr, "users": users_train, "feature_names": feature_names, "target_spec": target_spec }
    payload_te = { "X": Xte, "y": Yte, "mask": Mte, "users": users_test, "feature_names": feature_names, "target_spec": target_spec }

    # 파일 저장
    f_tr = tier_out / f"seq{HIST_LEN}_{TARGET_FUTURE}_{tier.lower()}_train.pkl"
    f_te = tier_out / f"seq{HIST_LEN}_{TARGET_FUTURE}_{tier.lower()}_test.pkl"
    joblib.dump(payload_tr, f_tr, compress=3)
    joblib.dump(payload_te, f_te, compress=3)
    log(f"  - 파일 저장 완료:")
    log(f"    - Train: {f_tr} (Shape: {Xtr.shape})")
    log(f"    - Test:  {f_te} (Shape: {Xte.shape})")

    # 최종 결과 요약 로그
    log(
        f"===== Tier '{tier}' 처리 완료 요약 =====\n"
        f"  - 총 Train 사용자: {len(users_train)} 명, Test 사용자: {len(users_test)} 명\n"
        f"  - 총 Train 샘플 수: {np.sum([len(b) for b in train_blocks_y])}, Test 샘플 수: {np.sum([len(b) for b in test_blocks_y])}\n"
        f"  - 피처 수 (Flattened): {len(feature_names)}\n"
        f"  - 필터링된 샘플 (점수 변화량 초과): {total_dropped_delta} 개\n"
        f"  - 필터링된 샘플 (미래 데이터 부족): {total_dropped_short} 개"
    )

# --------------------------------- Main -----------------------------------

def main():
    """메인 실행 함수"""
    log("==== 데이터 전처리 파이프라인 시작 ====")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # 0. 실행 설정 요약 출력
    log_config_summary()

    # 1. Z-score 정규화를 위한 Tier별 통계 레퍼런스 생성
    ref, num_cols = build_tier_reference(TIER_PKL_DIR)

    # 2. 사용자별 점수 및 경기 데이터 경로 정보 로드
    score_lookup, tier_paths = build_score_lookup_and_paths(MATCH_ROOT, CAND_DIR)

    # 3. 점수 정보를 사용하기 편한 DataFrame 형태로 변환
    score_rows = [{"name": nm, "day": pd.to_datetime(d), "tier_score": sc} 
                  for d, name_map in score_lookup.items() 
                  for nm, sc in name_map.items()]
    score_df = pd.DataFrame(score_rows)
    if not score_df.empty:
        score_df = score_df.sort_values(["name", "day"]).reset_index(drop=True)
    log("  - 일별 점수 정보 DataFrame 변환 완료.")

    # 4. 각 Tier에 대해 순차적으로 데이터 처리 실행
    for tier in TIERS_EXPECTED:
        process_tier(tier, tier_paths.get(tier, {}), ref, num_cols, score_df)

    log("==== 모든 Tier 데이터 전처리 완료 ====")

if __name__ == "__main__":
    main()