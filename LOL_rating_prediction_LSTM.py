# train_lstm.py
import os
import joblib
import numpy as np
from pathlib import Path
from typing import Tuple

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers

from sklearn.metrics import mean_absolute_error, r2_score

# === 경로 설정: preprocessing.py의 OUTPUT_DIR과 동일하게 맞추세요 ===
# 예: C:/Users/.../selenium/daily_tracking/processed
OUTPUT_DIR = Path(r"C:\Users\firej\OneDrive\바탕 화면\python\selenium\daily_tracking\processed\z-score")

TIERS = ["iron","bronze","silver","gold","streamer"]
BASENAME = "seq10_next5_{tier}_"

SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

# ----------------------------- 유틸 -----------------------------
def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def masked_flatten(y, m):
    """
    y: (U, S) 또는 (U, S, 1)
    m: (U, S)  True=유효
    -> (N,), (N,)  (유효 위치만 1D로 추출)
    """
    if y.ndim == 3:
        y = y[..., 0]
    idx = m.astype(bool)
    return y[idx], idx

def load_split_for_tier_3d(tier: str):
    """
    payload:
      X: (U,S,F), y:(U,S), mask:(U,S), feature_names
    """
    tier_dir = OUTPUT_DIR / tier
    tr = joblib.load(tier_dir / f"{BASENAME.format(tier=tier)}train.pkl")
    print(f"loaded {BASENAME.format(tier=tier)}train.pkl")
    te = joblib.load(tier_dir / f"{BASENAME.format(tier=tier)}test.pkl")
    print(f"loaded {BASENAME.format(tier=tier)}test.pkl")


    Xtr, ytr, Mtr = tr["X"].astype(np.float32), tr["y"].astype(np.float32), tr["mask"].astype(bool)
    Xte, yte, Mte = te["X"].astype(np.float32), te["y"].astype(np.float32), te["mask"].astype(bool)
    feat_names = tr.get("feature_names", [f"f{i}" for i in range(Xtr.shape[-1])])

    print(f"[{tier.upper()}]")
    print("Train Δ min/max:", np.nanmin(ytr[Mtr]), np.nanmax(ytr[Mtr]))
    print("Test  Δ min/max:", np.nanmin(yte[Mte]), np.nanmax(yte[Mte]))
    return (Xtr, ytr, Mtr), (Xte, yte, Mte), feat_names

def compute_feature_stats_from_masked(X: np.ndarray, M: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    X: (U,S,F), M: (U,S)
    유효 위치(M=True)만 사용하여 per-feature mean/std 계산 (ddof=0).
    비어있거나 std=0이면 std=1로.
    """
    U, S, F = X.shape
    stats_mean = np.zeros(F, dtype=np.float32)
    stats_std  = np.ones(F, dtype=np.float32)

    # (U,S,F) -> (N,F) with mask
    mask3 = M[..., None]  # (U,S,1)
    for j in range(F):
        col = X[..., j]
        valid = mask3[..., 0] & np.isfinite(col)
        if not np.any(valid):
            stats_mean[j] = 0.0
            stats_std[j]  = 1.0
            continue
        v = col[valid].astype(np.float64)
        mu = v.mean()
        sd = v.std(ddof=0)
        if sd == 0 or not np.isfinite(sd):
            sd = 1.0
        stats_mean[j] = mu
        stats_std[j]  = sd
    return stats_mean, stats_std

def apply_standardize_inplace(X: np.ndarray, M: np.ndarray, mean: np.ndarray, std: np.ndarray):
    """
    X: (U,S,F), M: (U,S)  -> 표준화 후 패딩(=M=False) 위치는 0.0으로 세팅
    """
    assert X.ndim == 3 and M.ndim == 2 and X.shape[:2] == M.shape, "X/M shape mismatch"
    X = X.astype(np.float32, copy=True)

    mean = np.asarray(mean, dtype=np.float32)
    std  = np.asarray(std,  dtype=np.float32)
    std  = np.where((~np.isfinite(std)) | (std == 0), 1.0, std)

    # (U,S,F) - (1,1,F) / (1,1,F)
    X = (X - mean[None, None, :]) / std[None, None, :]

    # 수치 안정화
    X[~np.isfinite(X)] = 0.0

    # ↓↓↓ 여기만 변경: 마스크 False 구간을 0으로 만드는 안전한 방법
    # 방법 A) 브로드캐스팅 곱
    X *= M[..., None].astype(np.float32)

    # (대안) 방법 B) 2D 마스크로 슬라이스 후 대입도 가능
    # X[~M] = 0.0

    return X


def prepare_targets(y: np.ndarray, M: np.ndarray):
    """
    y: (U,S) -> (U,S,1)
    마스킹되지 않은 위치의 NaN을 방지하기 위해 NaN을 0으로 치환.
    sample_weight로 M을 넘겨 손실에서 제외됨.
    """
    y = y.copy()
    y[~np.isfinite(y)] = 0.0
    return y[..., None].astype(np.float32)

def build_lstm_model(F: int, lstm_units=64, dense_units=64, dropout=0.1) -> tf.keras.Model:
    inp = layers.Input(shape=(None, F))
    x = layers.Masking(mask_value=0.0)(inp)
    x = layers.LSTM(lstm_units, return_sequences=True, dropout=dropout, recurrent_dropout=0.0)(x)
    x = layers.Dense(dense_units, activation="relu")(x)
    out = layers.Dense(1, activation="linear")(x)   # 각 시점의 Δ 점수 예측
    model = models.Model(inp, out)
    model.compile(
        optimizer=optimizers.Adam(1e-3),
        loss="mse",
        metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae")]
    )
    return model

def evaluate_masked(y_true_2d, y_pred_2d, M):
    """
    y_true_2d, y_pred_2d: (U,S)
    M: (U,S)
    """
    yt = y_true_2d[M]
    yp = y_pred_2d[M]
    te_mae = mean_absolute_error(yt, yp) if yt.size else np.nan
    te_rmse = rmse(yt, yp) if yt.size else np.nan
    te_r2 = r2_score(yt, yp) if yt.size >= 2 else np.nan
    return te_mae, te_rmse, te_r2

# ----------------------------- 학습/평가 -----------------------------
def train_eval_lstm_tier(tier: str, epochs=100, batch_size=32):
    (Xtr, ytr, Mtr), (Xte, yte, Mte), feat_names = load_split_for_tier_3d(tier)

    # 유효 샘플이 없으면 스킵
    if Mtr.sum() == 0 or Mte.sum() == 0:
        print(f"[{tier.upper()}] 유효 시계열이 없어 건너뜁니다.")
        return None

    U, S, F = Xtr.shape

    # 표준화 (train의 유효 위치만)
    mean, std = compute_feature_stats_from_masked(Xtr, Mtr)
    Xtr = apply_standardize_inplace(Xtr.astype(np.float32), Mtr, mean, std)
    Xte = apply_standardize_inplace(Xte.astype(np.float32), Mte, mean, std)

    # 타깃 / 샘플가중치 준비
    ytr3 = prepare_targets(ytr, Mtr)  # (U,S,1)
    yte3 = prepare_targets(yte, Mte)  # (U,S,1)
    sw_tr = Mtr.astype(np.float32)    # (U,S)
    sw_te = Mte.astype(np.float32)    # (U,S)

    # 모델
    model = build_lstm_model(F, lstm_units=64, dense_units=64, dropout=0.1)

    es = callbacks.EarlyStopping(monitor="val_mae", patience=8, restore_best_weights=True)
    rl = callbacks.ReduceLROnPlateau(monitor="val_mae", factor=0.5, patience=4, verbose=1)
    ckpt_path = OUTPUT_DIR / tier / "lstm_best.keras"
    mc = callbacks.ModelCheckpoint(str(ckpt_path), monitor="val_mae", save_best_only=True)

    hist = model.fit(
        Xtr, ytr3,
        sample_weight=sw_tr,                 # (batch, timesteps)
        validation_data=(Xte, yte3, sw_te),
        epochs=epochs,
        batch_size=batch_size,
        verbose=2,
        callbacks=[es, rl, mc]
    )

    # 예측 & 지표
    pred_tr = model.predict(Xtr, verbose=0)[..., 0]  # (U,S)
    pred_te = model.predict(Xte, verbose=0)[..., 0]

    tr_mae, tr_rmse, tr_r2 = evaluate_masked(ytr, pred_tr, Mtr)
    te_mae, te_rmse, te_r2 = evaluate_masked(yte, pred_te, Mte)

    print(f"\n LSTM [미래 5 게임 평균 Δ]")
    print(f" - Train: MAE={tr_mae:.3f}, RMSE={tr_rmse:.3f}, R^2={tr_r2:.3f}  (N={int(Mtr.sum())})")
    print(f" - Test : MAE={te_mae:.3f}, RMSE={te_rmse:.3f}, R^2={te_r2:.3f}  (N={int(Mte.sum())})\n")

    return model

# ----------------------------- 실행부 -----------------------------
if __name__ == "__main__":
    # GPU 메모리 증가 허용 (선택)
    try:
        gpus = tf.config.list_physical_devices("GPU")
        for g in gpus:
            tf.config.experimental.set_memory_growth(g, True)
    except Exception:
        pass

    models_by_tier = {}
    for t in TIERS:
        try:
            models_by_tier[t] = train_eval_lstm_tier(t)
        except FileNotFoundError:
            print(f"[{t.upper()}] 데이터가 없어 건너뜁니다.")
