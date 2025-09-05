# train_svm.py
# SVM 버전 (ε-SVR) — LOL_rating_prediction_LR.py와 동일한 입출력/로깅 구조 유지
# -----------------------------------------------------------------------------
# 사용 전: preprocessing.py가 만든 processed/{tier}/seq10_next5_{tier}_{split}.pkl 필요
#           (tier: iron, bronze, silver, gold, streamer / split: train, test)
# 목적    : 미래 5경기 평균 티어 점수 변화(Δ)를 회귀로 예측
# 바꾼점  : LinearRegression → SVM(SVR / LinearSVR) 파이프라인
# -----------------------------------------------------------------------------

import os
from pathlib import Path
import joblib
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.svm import SVR, LinearSVR
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

# === 경로 설정: preprocessing.py의 OUTPUT_DIR과 동일하게 맞추세요 ===
# 예: C:/Users/.../selenium/daily_tracking/processed
OUTPUT_DIR = Path(r"C:\Users\firej\OneDrive\바탕 화면\python\selenium\daily_tracking\processed\z-score")
MODEL_DIR  = OUTPUT_DIR / "models_svm"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TIERS = ["iron","bronze","silver","gold","streamer"]
BASENAME = "seq10_next5_{tier}_"

# === 실행 옵션 ===
MODEL_KIND = "rbf"   # "rbf"(SVR) | "linear"(LinearSVR)
DO_GRID    = True     # 간단한 소형 그리드서치 수행 (Train set 내부 CV)
N_SPLITS   = 3        # CV 폴드 수
CLIP_PREDS = True     # 예측값을 훈련 Δ의 분위수 범위로 안전 클리핑
CLIP_Q     = (0.005, 0.995)

# -----------------------------------------------------------------------------
# 공용 유틸 (LR 코드와 동일한 시그니처 유지)
# -----------------------------------------------------------------------------

def _flatten_valid(X3, y2, M2):
    """
    (U, S, F), (U, S), (U, S) -> (N, F), (N,)
    mask True인 위치만 선택
    """
    U, S, F = X3.shape
    X2 = X3.reshape(U*S, F)
    y1 = y2.reshape(U*S)
    m1 = M2.reshape(U*S)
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
    """열별 평균/표준편차를 경고 없이 계산 (NaN/inf 안전)."""
    X = np.asarray(X, dtype=float)
    finite = np.isfinite(X)
    cnt = finite.sum(axis=0)
    s = np.where(finite, X, 0.0).sum(axis=0)
    mean = np.zeros_like(s)
    non_empty = cnt > 0
    mean[non_empty] = s[non_empty] / cnt[non_empty]
    diff = np.where(finite, X - mean, 0.0)
    ss = (diff * diff).sum(axis=0)
    var = np.zeros_like(ss)
    var[non_empty] = ss[non_empty] / cnt[non_empty]
    std = np.sqrt(var)
    std[(~non_empty) | (std == 0)] = 1.0
    return mean, std


def check_feature_extremes_no_warning(X_train, X_test, feature_names, z_threshold=100):
    mean, std = safe_col_stats(X_train)
    with np.errstate(divide='ignore', invalid='ignore'):
        z = (X_test - mean) / std
    z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
    max_abs_z = np.max(np.abs(z), axis=0)
    extreme_idx = np.where(max_abs_z > z_threshold)[0]
    for j in extreme_idx:
        print(f"{j}: {feature_names[j]} | max|z|={max_abs_z[j]:.2f}")


def zero_all_nan_cols(X):
    X = np.asarray(X, dtype=np.float64).copy()
    X[~np.isfinite(X)] = np.nan
    all_nan = np.isnan(X).all(axis=0)
    if np.any(all_nan):
        X[:, all_nan] = 0.0
    return X


def load_split_for_tier(tier: str):
    tier_dir = OUTPUT_DIR / tier
    tr = joblib.load(tier_dir / f"{BASENAME.format(tier=tier)}train.pkl")
    te = joblib.load(tier_dir / f"{BASENAME.format(tier=tier)}test.pkl")

    Xtr, ytr = _flatten_valid(tr["X"], tr["y"], tr["mask"]) 
    Xte, yte = _flatten_valid(te["X"], te["y"], te["mask"]) 
    feat_names = tr["feature_names"]

    print(f"[{tier.upper()}]")
    check_feature_extremes_no_warning(Xtr, Xte, feat_names)
    print("Train Δ min/max:", np.nanmin(ytr), np.nanmax(ytr))
    print("Test Δ min/max:",  np.nanmin(yte), np.nanmax(yte))

    return (Xtr, ytr, Xte, yte, feat_names)


def _clip_bounds_from_train(ytr, q_low, q_high):
    lo = float(np.quantile(ytr, q_low))
    hi = float(np.quantile(ytr, q_high))
    if not np.isfinite(lo): lo = float(np.nanmin(ytr))
    if not np.isfinite(hi): hi = float(np.nanmax(ytr))
    return lo, hi


# -----------------------------------------------------------------------------
# 학습/평가 루틴 (SVM)
# -----------------------------------------------------------------------------

def build_pipeline_and_grid():
    if MODEL_KIND == "rbf":
        base = SVR(kernel='rbf', cache_size=1024)
        step_name = 'svr'
        grid = {
            f'{step_name}__C':      [3, 10, 30],
            f'{step_name}__gamma':  ['scale', 0.03, 0.1],
            f'{step_name}__epsilon':[0.5, 1.0, 2.0],
        }
    elif MODEL_KIND == "linear":
        base = LinearSVR(random_state=42, max_iter=2000)
        step_name = 'linearsvr'
        grid = {
            f'{step_name}__C':      [0.5, 1.0, 5.0, 10.0],
            f'{step_name}__epsilon':[0.0, 0.5, 1.0],
        }
    else:
        raise ValueError("MODEL_KIND must be 'rbf' or 'linear'")

    pipe = Pipeline([
        ('nanfix', FunctionTransformer(zero_all_nan_cols, feature_names_out='one-to-one')),
        ('impute', SimpleImputer(strategy='mean')),
        ('scale',  StandardScaler(with_mean=True, with_std=True)),
        (step_name, base)
    ])
    return pipe, grid


def train_eval_svm_tier(tier: str):
    Xtr, ytr, Xte, yte, feat_names = load_split_for_tier(tier)

    # 파이프라인 & 파라미터 그리드 준비
    pipe, grid = build_pipeline_and_grid()

    if DO_GRID:
        cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
        gs = GridSearchCV(
            pipe,
            param_grid=grid,
            scoring='neg_mean_absolute_error',
            cv=cv,
            n_jobs=-1,
            refit=True,
            verbose=0
        )
        gs.fit(Xtr, ytr)
        model = gs.best_estimator_
        print(f"  ↳ Best params: {gs.best_params_}")
        print(f"  ↳ CV best MAE: {-gs.best_score_:.3f}")
    else:
        model = pipe.fit(Xtr, ytr)

    # 안전 클리핑 범위 (훈련 타깃 기준 분위수)
    clip_bounds = None
    if CLIP_PREDS:
        clip_bounds = _clip_bounds_from_train(ytr, *CLIP_Q)

    # 예측
    pred_tr = model.predict(Xtr)
    pred_te = model.predict(Xte)

    if clip_bounds is not None:
        lo, hi = clip_bounds
        pred_tr = np.clip(pred_tr, lo, hi)
        pred_te = np.clip(pred_te, lo, hi)
        print(f"  ↳ clip[{lo:.1f}, {hi:.1f}] 적용")

    # 지표
    tr_mae, tr_rmse, tr_r2 = metrics(ytr, pred_tr)
    te_mae, te_rmse, te_r2 = metrics(yte, pred_te)

    print(f"\n SV{'R' if MODEL_KIND=='rbf' else ' (Linear)'} [미래 5 게임 평균]")
    print(f" - Train: MAE={tr_mae:.3f}, RMSE={tr_rmse:.3f}, R^2={tr_r2:.3f}  (N={len(ytr)})")
    print(f" - Test : MAE={te_mae:.3f}, RMSE={te_rmse:.3f}, R^2={te_r2:.3f}  (N={len(yte)})\n")

    # 모델 저장
    out_path = MODEL_DIR / f"svm_{MODEL_KIND}_{tier}.joblib"
    joblib.dump(model, out_path)
    print(f"저장: {out_path}")

    return model


if __name__ == "__main__":
    models = {}
    for t in TIERS:
        try:
            models[t] = train_eval_svm_tier(t)
        except FileNotFoundError:
            print(f"[{t.upper()}] 데이터가 없어 건너뜁니다.")
        except Exception as e:
            print(f"[{t.upper()}] 오류: {e}")
