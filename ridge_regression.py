# LOL_rating_prediction_bench.py
import numpy as np
from pathlib import Path
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

# ===== 설정: preprocessing.py 의 OUTPUT_DIR 과 동일하게 맞추세요 =====
OUTPUT_DIR = Path(r"C:\Users\firej\OneDrive\바탕 화면\python\selenium\daily_tracking\processed\mean-rel")
TIERS = ["iron", "bronze", "silver", "gold", "streamer"]
BASENAME = "mean-rel_seq10_next5_{tier}_"

# ===== 유틸 =====
def _flatten_valid(X3, y2, M2):
    """(U,S,F),(U,S),(U,S)-> (N,F),(N,)  // mask True & y not NaN 만 선택"""
    U, S, F = X3.shape
    X2 = X3.reshape(U*S, F)
    y1 = y2.reshape(U*S)
    m1 = M2.reshape(U*S)
    idx = m1 & ~np.isnan(y1)
    return X2[idx], y1[idx]

def _sanitize(X, clip=1e9):
    """inf/-inf -> NaN, 너무 큰 값 클리핑 (수치 안전용)"""
    X = X.astype(np.float64, copy=True)
    X[~np.isfinite(X)] = np.nan
    return np.clip(X, -clip, clip)

def zero_all_nan_cols(X):
    """열이 전부 NaN이면 0으로 채워 shape 유지 + 경고 방지"""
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

    print("Train Δ min/max:", np.nanmin(ytr), np.nanmax(ytr))
    print("Test Δ min/max:", np.nanmin(yte), np.nanmax(yte))
    
    # 정리
    Xtr = _sanitize(Xtr)
    Xte = _sanitize(Xte)
    return Xtr, ytr, Xte, yte, feat_names

def metrics(y_true, y_pred):
    return (
        mean_absolute_error(y_true, y_pred),
        root_mean_squared_error(y_true, y_pred),
        r2_score(y_true, y_pred),
    )

def eval_and_print(ytr, yte, ptr, pte):
    tr_mae, tr_rmse, tr_r2 = metrics(ytr, ptr)
    te_mae, te_rmse, te_r2 = metrics(yte, pte)
    print(f"   - Train: MAE={tr_mae:.3f}, RMSE={tr_rmse:.3f}, R^2={tr_r2:.3f} (N={len(ytr)})")
    print(f"   - Test : MAE={te_mae:.3f}, RMSE={te_rmse:.3f}, R^2={te_r2:.3f} (N={len(yte)})")

# ===== 모델 팩토리 =====
def build_pipeline():

    ridge_pipe = make_pipeline(
        FunctionTransformer(zero_all_nan_cols, feature_names_out="one-to-one"),
        SimpleImputer(strategy="mean"),
        StandardScaler(with_mean=True, with_std=True),
        RidgeCV(alphas=np.logspace(-3, 3, 13))  # 1e-3 ~ 1e3
    )

    return ridge_pipe

# ===== 실행 =====
if __name__ == "__main__":
    for tier in TIERS:
        try:
            Xtr, ytr, Xte, yte, feat_names = load_split_for_tier(tier)
        except FileNotFoundError:
            print(f"[{tier.upper()}] 데이터 없음 → 스킵")
            continue

        # 안전장치: y 범위가 작으니, 예측 폭주 방지를 위한 선택적 클리핑 함수
        def safe_pred(pipe, X, clip=(-500, 500)):
            p = pipe.predict(X)
            # Δ 타깃 특성상 안전하게 클립
            return np.clip(p, clip[0], clip[1])

        print(f"\n=== [{tier.upper()}] 모델 비교 (target=Δ 5게임 평균) ===")
        print(f"  Train N={len(ytr)}, Test N={len(yte)} | F={Xtr.shape[1]}")

        pipe = build_pipeline()
            # 학습
        pipe.fit(Xtr, ytr)

            # 예측 (+ 안전 클리핑)
        pred_tr = safe_pred(pipe, Xtr)
        pred_te = safe_pred(pipe, Xte)

        eval_and_print(ytr, yte, pred_tr, pred_te)
