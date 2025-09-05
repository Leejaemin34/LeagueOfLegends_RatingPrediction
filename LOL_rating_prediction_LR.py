# train_lr.py
import os
import joblib
import numpy as np
from pathlib import Path

from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score


# === 경로 설정: preprocessing.py의 OUTPUT_DIR과 동일하게 맞추세요 ===
# 예: C:/Users/.../selenium/daily_tracking/processed
OUTPUT_DIR = Path(r"C:\Users\firej\OneDrive\바탕 화면\python\selenium\daily_tracking\processed\mean-rel")

TIERS = ["iron","bronze","silver","gold","streamer"]
BASENAME = "mean-rel_seq10_next5_{tier}_"

def _flatten_valid(X3, y2, M2):
    """
    (U, S, F), (U, S), (U, S) -> (N, F), (N,)
    mask True인 위치만 선택
    """
    U, S, F = X3.shape
    X2 = X3.reshape(U*S, F)
    y1 = y2.reshape(U*S)
    m1 = M2.reshape(U*S)

    # 우선 mask가 True이고, 타깃이 NaN이 아닌 것만
    idx = m1 & ~np.isnan(y1)
    X = X2[idx]
    y = y1[idx]
    return X, y

def metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2


def safe_col_stats(X):
    """
    열별 평균/표준편차를 경고 없이 계산.
    - 유효값(=finite) 개수가 0인 열: mean=0, std=1 로 설정
    - ddof=0 (모집단 표준편차)
    """
    X = np.asarray(X, dtype=float)
    finite = np.isfinite(X)
    cnt = finite.sum(axis=0)                 # 각 열의 유효값 개수 (int)

    # 합계 (NaN/inf는 0으로 간주)
    s = np.where(finite, X, 0.0).sum(axis=0) # shape: (F,)

    mean = np.zeros_like(s)
    non_empty = cnt > 0
    mean[non_empty] = s[non_empty] / cnt[non_empty]

    # 제곱합 기반 분산: sum((x-mean)^2)/cnt
    diff = np.where(finite, X - mean, 0.0)
    ss = (diff * diff).sum(axis=0)

    var = np.zeros_like(ss)
    var[non_empty] = ss[non_empty] / cnt[non_empty]

    std = np.sqrt(var)
    # 표준편차가 0이거나 비어있는 열은 std=1로 만들어 Z-score 안정화
    std[(~non_empty) | (std == 0)] = 1.0
    return mean, std

def check_feature_extremes_no_warning(X_train, X_test, feature_names, z_threshold=50):
    mean, std = safe_col_stats(X_train)

    with np.errstate(divide='ignore', invalid='ignore'):
        z = (X_test - mean) / std

    # NaN/±inf는 0으로 치환 → 이상치 판정에서 제외
    z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)

    max_abs_z = np.max(np.abs(z), axis=0)
    extreme_idx = np.where(max_abs_z > z_threshold)[0]
    X_train = np.delete(X_train, extreme_idx, axis = 1)
    X_test = np.delete(X_test, extreme_idx, axis = 1)

    for j in extreme_idx:
        print(f"{j}: {feature_names[j]} | max|z|={max_abs_z[j]:.2f}")

def zero_all_nan_cols(X):
    X = np.asarray(X, dtype=np.float64).copy()
    # inf/-inf는 NaN으로 치환
    X[~np.isfinite(X)] = np.nan
    # 전체가 NaN인 열 탐지
    all_nan = np.isnan(X).all(axis=0)
    if np.any(all_nan):
        # 그 열들은 전부 0으로(상수 0 특성 → 모델 영향 0)
        X[:, all_nan] = 0.0
    return X

def load_split_for_tier(tier: str):
    tier_dir = OUTPUT_DIR / tier
    tr = joblib.load(tier_dir / f"{BASENAME.format(tier=tier)}train.pkl")
    te = joblib.load(tier_dir / f"{BASENAME.format(tier=tier)}test.pkl")
    # payload: X:(U,S,F), y:(U,S), mask:(U,S), feature_names, users, hist_len, fut_len

    Xtr, ytr = _flatten_valid(tr["X"], tr["y"], tr["mask"])
    Xte, yte = _flatten_valid(te["X"], te["y"], te["mask"])
    feat_names = tr["feature_names"]

    print(f"[{tier.upper()}]")

    check_feature_extremes_no_warning(Xtr, Xte, feat_names)

    print("Train Δ min/max:", np.nanmin(ytr), np.nanmax(ytr))
    print("Test Δ min/max:", np.nanmin(yte), np.nanmax(yte))

    return (Xtr, ytr, Xte, yte, feat_names)

def train_eval_lr_tier(tier: str):
    Xtr, ytr, Xte, yte, feat_names = load_split_for_tier(tier)

    # 간단 파이프라인: 결측치 평균대치 → 표준화 → 선형회귀
    pipe = make_pipeline(
        FunctionTransformer(zero_all_nan_cols, feature_names_out= "one-to-one"),
        SimpleImputer(strategy="mean"),
        StandardScaler(with_mean=True, with_std=True),
        LinearRegression()
    )
    pipe.fit(Xtr, ytr)

    pred_tr = pipe.predict(Xtr)
    pred_te = pipe.predict(Xte)

    tr_mae, tr_rmse, tr_r2 = metrics(ytr, pred_tr)
    te_mae, te_rmse, te_r2 = metrics(yte, pred_te)

    print(f"\n LR [미래 5 게임 평균]")
    print(f" - Train: MAE={tr_mae:.3f}, RMSE={tr_rmse:.3f}, R^2={tr_r2:.3f}  (N={len(ytr)})")
    print(f" - Test : MAE={te_mae:.3f}, RMSE={te_rmse:.3f}, R^2={te_r2:.3f}  (N={len(yte)})\n")

    # # === 절대 점수(다음 5경기 평균 점수)로 바꿔보고 싶다면 ===
    # # feature_names에 't9_tier_score'가 있을 가능성이 높음.
    # # 해당 피처(현재 시점 점수)를 예측 Δ에 더해서 절대 점수 예측으로 복원.
    # if "t9_tier_score" in feat_names:
    #     last_score_idx = feat_names.index("t9_tier_score")

    #     # Imputer/Scaler를 통과시키기 전의 원본 X를 다시 만들 수 없으므로,
    #     # 간단히 “현재 점수”만 별도 파이프라인 없이 원 데이터에서 꺼내서 더함.
    #     # (결측치가 있다면 평균대치가 아니라 원래 값 기준이므로 약간의 오차는 있을 수 있음)
    #     # 더 정확히 하고 싶으면 ColumnTransformer로 last_score 컬럼을 분리 보존하세요.
    #     def current_scores_from_raw(Xraw):
    #         return Xraw[:, last_score_idx]

    #     # 원본 X에서 현재 점수 추출
    #     Xtr_raw, _ = load_split_for_tier(tier)[:2]  # 다시 불러 임시로 원본 참조
    #     Xte_raw, _ = load_split_for_tier(tier)[2:4]

    #     cur_tr = current_scores_from_raw(Xtr_raw)
    #     cur_te = current_scores_from_raw(Xte_raw)

    #     abs_pred_tr = pred_tr + cur_tr
    #     abs_pred_te = pred_te + cur_te

    #     tr_mae_abs = mean_absolute_error(cur_tr + ytr, abs_pred_tr)  # GT=현재+Δ
    #     te_mae_abs = mean_absolute_error(cur_te + yte, abs_pred_te)
    #     tr_rmse_abs = root_mean_squared_error(cur_tr + ytr, abs_pred_tr)
    #     te_rmse_abs = root_mean_squared_error(cur_te + yte, abs_pred_te)

    #     print(f" - (Absolute) Train: MAE={tr_mae_abs:.3f}, RMSE={tr_rmse_abs:.3f}")
    #     print(f" - (Absolute) Test : MAE={te_mae_abs:.3f}, RMSE={te_rmse_abs:.3f}\n")

    return pipe  # 필요하면 모델을 받아 저장하세요


if __name__ == "__main__":
    models = {}
    for t in TIERS:
        try:
            models[t] = train_eval_lr_tier(t)
        except FileNotFoundError:
            print(f"[{t.upper()}] 데이터가 없어 건너뜁니다.")
