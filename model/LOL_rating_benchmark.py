# LOL_rating_benchmark_all.py
# ─────────────────────────────────────────────────────────────────────────────
# Ridge, SVM(SVR), LSTM을 한 번에 학습/평가하고 결과를 CSV로 기록
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations
import os, time, csv, math
from pathlib import Path
from datetime import datetime
import numpy as np
import joblib

# ====== 1) Ridge ======
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV

# ====== 2) SVM (SVR) ======
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR, LinearSVR
from sklearn.model_selection import GridSearchCV, KFold

# ====== 3) LSTM ======
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers

# ====== 경로/데이터 설정 ======
OUTPUT_DIR = Path(r"C:\Users\firej\OneDrive\바탕 화면\python\selenium\daily_tracking\processed\z-score")
TARGET_FUTURE = "mean_next5"
RESULT_CSV = OUTPUT_DIR / f"{TARGET_FUTURE}_benchmark_results.csv"
SVM_MODEL_DIR = OUTPUT_DIR / "models_svm"; SVM_MODEL_DIR.mkdir(parents=True, exist_ok=True)


TIERS = ["iron","bronze","silver","gold","streamer"]
# BASENAME = "seq10_{TARGET_FUTURE}_{tier}_"
BASENAME = "seq10_mean_next5_{tier}_"

# ================================= 공통 유틸 ============================================
from sklearn.metrics import mean_absolute_error, r2_score
def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, float); y_pred = np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def _flatten_valid(X3, y2, M2):
    """(U,S,F),(U,S),(U,S)-> (N,F),(N,) // mask True & y not NaN"""
    U,S,F = X3.shape
    Xf = X3.reshape(U*S, F)
    yf = y2.reshape(U*S)
    mf = M2.reshape(U*S)
    idx = mf & ~np.isnan(yf)
    return Xf[idx].astype(np.float64), yf[idx].astype(np.float64)

def zero_all_nan_cols(X):
    X = np.asarray(X, dtype=np.float64).copy()
    X[~np.isfinite(X)] = np.nan
    all_nan = np.isnan(X).all(axis=0)
    if np.any(all_nan):
        X[:, all_nan] = 0.0
    return X

def load_split_flat(tier: str):
    tier_dir = OUTPUT_DIR / tier
    tr = joblib.load(tier_dir / f"{BASENAME.format(TARGET_FUTURE = TARGET_FUTURE, tier=tier)}train.pkl")
    te = joblib.load(tier_dir / f"{BASENAME.format(TARGET_FUTURE = TARGET_FUTURE, tier=tier)}test.pkl")
    Xtr, ytr = _flatten_valid(tr["X"], tr["y"], tr["mask"])
    Xte, yte = _flatten_valid(te["X"], te["y"], te["mask"])
    feat_names = tr.get("feature_names", [f"f{i}" for i in range(Xtr.shape[-1])])
    return (Xtr, ytr, Xte, yte, feat_names)

def load_split_3d(tier: str):
    tier_dir = OUTPUT_DIR / tier
    tr = joblib.load(tier_dir / f"{BASENAME.format(TARGET_FUTURE = TARGET_FUTURE, tier=tier)}train.pkl")
    te = joblib.load(tier_dir / f"{BASENAME.format(TARGET_FUTURE = TARGET_FUTURE, tier=tier)}test.pkl")
    Xtr, ytr, Mtr = tr["X"].astype(np.float32), tr["y"].astype(np.float32), tr["mask"].astype(bool)
    Xte, yte, Mte = te["X"].astype(np.float32), te["y"].astype(np.float32), te["mask"].astype(bool)
    feat_names = tr.get("feature_names", [f"f{i}" for i in range(Xtr.shape[-1])])
    return (Xtr, ytr, Mtr), (Xte, yte, Mte), feat_names

def write_result_row(rows: list[dict]):
    """결과 CSV에 누적 저장(헤더 자동)"""
    RESULT_CSV.parent.mkdir(parents=True, exist_ok=True)
    header = ["run_id","timestamp_start","timestamp_end","duration_sec","split","N","MAE","RMSE","R2"]
    newfile = not RESULT_CSV.exists()
    with open(RESULT_CSV, "a", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        if newfile: w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in header})

def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

#===================== ridge regression =============================

def run_ridge_for_tier(tier: str) -> list[dict]:
    Xtr, ytr, Xte, yte, _ = load_split_flat(tier)
    pipe = make_pipeline(
        FunctionTransformer(zero_all_nan_cols, feature_names_out="one-to-one"),
        SimpleImputer(strategy="mean"),
        StandardScaler(with_mean=True, with_std=True),
        RidgeCV(alphas=np.logspace(-3, 3, 13))
    )
    run_id = f"ridge_{tier}"
    t0 = time.perf_counter(); ts = now_str()
    pipe.fit(Xtr, ytr)
    pred_tr = pipe.predict(Xtr)
    pred_te = pipe.predict(Xte)
    te = now_str(); dt = time.perf_counter() - t0

    rows = []
    rows.append(dict(run_id=run_id, timestamp_start=ts, timestamp_end=te, duration_sec=f"{dt:.3f}",
                     model="Ridge", tier=tier, split="train", N=len(ytr),
                     MAE=f"{mean_absolute_error(ytr,pred_tr):.4f}",
                     RMSE=f"{rmse(ytr,pred_tr):.4f}",
                     R2=f"{r2_score(ytr,pred_tr):.4f}",
                     notes="alphas=1e-3..1e3"))
    rows.append(dict(run_id=run_id, timestamp_start=ts, timestamp_end=te, duration_sec=f"{dt:.3f}",
                     model="Ridge", tier=tier, split="test", N=len(yte),
                     MAE=f"{mean_absolute_error(yte,pred_te):.4f}",
                     RMSE=f"{rmse(yte,pred_te):.4f}",
                     R2=f"{r2_score(yte,pred_te):.4f}",
                     notes=""))
    return rows



SVM_KIND = "rbf"   # "rbf" | "linear"
SVM_GRID = True
SVM_CV_FOLDS = 3
SVM_CLIP_Q = (0.005, 0.995)
#============================== svm =====================================

def _clip_bounds_from_train(ytr, q_low, q_high):
    lo = float(np.quantile(ytr, q_low)); hi = float(np.quantile(ytr, q_high))
    if not np.isfinite(lo): lo = float(np.nanmin(ytr))
    if not np.isfinite(hi): hi = float(np.nanmax(ytr))
    return lo, hi

def run_svm_for_tier(tier: str) -> list[dict]:
    Xtr, ytr, Xte, yte, _ = load_split_flat(tier)

    if SVM_KIND == "rbf":
        base = SVR(kernel="rbf", cache_size=1024)
        step = "svr"
        grid = {f"{step}__C":[3,10,30], f"{step}__gamma":["scale",0.03,0.1], f"{step}__epsilon":[0.5,1.0,2.0]}
    else:
        base = LinearSVR(random_state=42, max_iter=2000)
        step = "linearsvr"
        grid = {f"{step}__C":[0.5,1,5,10], f"{step}__epsilon":[0.0,0.5,1.0]}

    pipe = Pipeline([
        ("nanfix", FunctionTransformer(zero_all_nan_cols, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="mean")),
        ("scale",  StandardScaler(with_mean=True, with_std=True)),
        (step, base)
    ])

    run_id = f"svm_{SVM_KIND}_{tier}_{int(time.time())}"
    t0 = time.perf_counter(); ts = now_str()

    if SVM_GRID:
        cv = KFold(n_splits=SVM_CV_FOLDS, shuffle=True, random_state=42)
        gs = GridSearchCV(pipe, grid, scoring="neg_mean_absolute_error", cv=cv, n_jobs=-1, refit=True, verbose=0)
        gs.fit(Xtr, ytr)
        model = gs.best_estimator_
        best_desc = str(gs.best_params_)
    else:
        model = pipe.fit(Xtr, ytr)
        best_desc = "(no grid)"

    pred_tr = model.predict(Xtr)
    pred_te = model.predict(Xte)

    lo, hi = _clip_bounds_from_train(ytr, *SVM_CLIP_Q)
    pred_tr = np.clip(pred_tr, lo, hi); pred_te = np.clip(pred_te, lo, hi)

    te = now_str(); dt = time.perf_counter() - t0

    # 저장
    out_path = SVM_MODEL_DIR / f"svm_{SVM_KIND}_{TARGET_FUTURE}_{tier}.joblib"
    joblib.dump(model, out_path)

    rows = []
    rows.append(dict(run_id=run_id, timestamp_start=ts, timestamp_end=te, duration_sec=f"{dt:.3f}",
                     model=f"SVM-{SVM_KIND.upper()}", tier=tier, split="train", N=len(ytr),
                     MAE=f"{mean_absolute_error(ytr,pred_tr):.4f}",
                     RMSE=f"{rmse(ytr,pred_tr):.4f}",
                     R2=f"{r2_score(ytr,pred_tr):.4f}",
                     notes=f"{best_desc} | clip[{lo:.1f},{hi:.1f}] | saved:{out_path.name}"))
    rows.append(dict(run_id=run_id, timestamp_start=ts, timestamp_end=te, duration_sec=f"{dt:.3f}",
                     model=f"SVM-{SVM_KIND.UPPER() if hasattr(str,'UPPER') else SVM_KIND.upper()}",
                     tier=tier, split="test", N=len(yte),
                     MAE=f"{mean_absolute_error(yte,pred_te):.4f}",
                     RMSE=f"{rmse(yte,pred_te):.4f}",
                     R2=f"{r2_score(yte,pred_te):.4f}",
                     notes=""))
    return rows

# ======================= LSTM =====================================

def compute_feature_stats_from_masked(X, M):
    U,S,F = X.shape
    stats_mean = np.zeros(F, dtype=np.float32)
    stats_std  = np.ones(F, dtype=np.float32)
    for j in range(F):
        col = X[..., j]
        valid = M & np.isfinite(col)
        if not np.any(valid):
            stats_mean[j] = 0.0; stats_std[j] = 1.0; continue
        v = col[valid].astype(np.float64)
        mu, sd = v.mean(), v.std(ddof=0)
        if (not np.isfinite(sd)) or sd == 0: sd = 1.0
        stats_mean[j] = mu; stats_std[j] = sd
    return stats_mean, stats_std

def apply_standardize_inplace(X, M, mean, std):
    X = X.astype(np.float32, copy=True)
    mean = np.asarray(mean, np.float32); std = np.asarray(std, np.float32)
    std = np.where((~np.isfinite(std)) | (std==0), 1.0, std)
    X = (X - mean[None,None,:]) / std[None,None,:]
    X[~np.isfinite(X)] = 0.0
    X *= M[..., None].astype(np.float32)
    return X

def prepare_targets(y, M):
    y = y.copy()
    y[~np.isfinite(y)] = 0.0
    return y[..., None].astype(np.float32)

def build_lstm_model(F: int, lstm_units=64, dense_units=64, dropout=0.1):
    inp = layers.Input(shape=(None, F))
    x = layers.Masking(mask_value=0.0)(inp)
    x = layers.LSTM(lstm_units, return_sequences=True, dropout=dropout)(x)
    x = layers.LSTM(lstm_units, return_sequences=True, dropout=dropout)(x)
    x = layers.LSTM(lstm_units, return_sequences=True, dropout=dropout)(x)
    x = layers.Dense(dense_units, activation="relu")(x)
    out = layers.Dense(1, activation="linear")(x)
    model = models.Model(inp, out)
    model.compile(optimizer=optimizers.Adam(1e-3), loss="mse", metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae")])
    return model

def evaluate_masked(y_true_2d, y_pred_2d, M):
    yt = y_true_2d[M]; yp = y_pred_2d[M]
    if yt.size == 0: return (math.nan, math.nan, math.nan)
    return (mean_absolute_error(yt, yp), rmse(yt, yp), (r2_score(yt, yp) if yt.size>=2 else math.nan))

def run_lstm_for_tier(tier: str, epochs=100, batch_size=32) -> list[dict]:
    (Xtr, ytr, Mtr), (Xte, yte, Mte), _ = load_split_3d(tier)
    if Mtr.sum()==0 or Mte.sum()==0:  # 유효 샘플 없음
        return []

    # GPU 메모리 증가 허용(있을 때만)
    try:
        gpus = tf.config.list_physical_devices("GPU")
        for g in gpus: tf.config.experimental.set_memory_growth(g, True)
    except Exception:
        pass

    U,S,F = Xtr.shape
    mean, std = compute_feature_stats_from_masked(Xtr, Mtr)
    Xtr = apply_standardize_inplace(Xtr, Mtr, mean, std)
    Xte = apply_standardize_inplace(Xte, Mte, mean, std)
    ytr3 = prepare_targets(ytr, Mtr)
    yte3 = prepare_targets(yte, Mte)
    sw_tr = Mtr.astype(np.float32); sw_te = Mte.astype(np.float32)

    model = build_lstm_model(F, lstm_units=64, dense_units=64, dropout=0.1)
    es = callbacks.EarlyStopping(monitor="val_mae", patience=8, restore_best_weights=True)
    rl = callbacks.ReduceLROnPlateau(monitor="val_mae", factor=0.5, patience=4, verbose=1)
    ckpt_path = OUTPUT_DIR / tier / "lstm_best.keras"
    mc = callbacks.ModelCheckpoint(str(ckpt_path), monitor="val_mae", save_best_only=True)

    run_id = f"lstm_{tier}_{int(time.time())}"
    t0 = time.perf_counter(); ts = now_str()
    model.fit(Xtr, ytr3, sample_weight=sw_tr,
              validation_data=(Xte, yte3, sw_te),
              epochs=epochs, batch_size=batch_size, verbose=2,
              callbacks=[es, rl, mc])
    te = now_str(); dt = time.perf_counter() - t0

    pred_tr = model.predict(Xtr, verbose=0)[...,0]
    pred_te = model.predict(Xte, verbose=0)[...,0]
    tr_mae, tr_rmse, tr_r2 = evaluate_masked(ytr, pred_tr, Mtr)
    te_mae, te_rmse, te_r2 = evaluate_masked(yte, pred_te, Mte)

    rows = []
    rows.append(dict(run_id=run_id, timestamp_start=ts, timestamp_end=te, duration_sec=f"{dt:.3f}",
                     model="LSTM", tier=tier, split="train", N=int(Mtr.sum()),
                     MAE=f"{tr_mae:.4f}", RMSE=f"{tr_rmse:.4f}", R2=f"{tr_r2:.4f}",
                     notes=f"saved:{ckpt_path.name}"))
    rows.append(dict(run_id=run_id, timestamp_start=ts, timestamp_end=te, duration_sec=f"{dt:.3f}",
                     model="LSTM", tier=tier, split="test", N=int(Mte.sum()),
                     MAE=f"{te_mae:.4f}", RMSE=f"{te_rmse:.4f}", R2=f"{te_r2:.4f}",
                     notes=""))
    return rows

# ====== 메인: 모든 모델/티어 실행 & 저장 ======
def main():
    all_rows: list[dict] = []

    print("\n=== Running Ridge ===")
    for t in TIERS:
        try:
            rows = run_ridge_for_tier(t); all_rows += rows
            for r in rows: print("[Ridge]", r["tier"], r["split"], r["MAE"], r["RMSE"], r["R2"])
        except FileNotFoundError:
            print(f"[{t.upper()}] 데이터 없음 → Ridge 스킵")

    print("\n=== Running SVM ===")
    for t in TIERS:
        try:
            rows = run_svm_for_tier(t); all_rows += rows
            for r in rows: print("[SVM]", r["tier"], r["split"], r["MAE"], r["RMSE"], r["R2"])
        except FileNotFoundError:
            print(f"[{t.upper()}] 데이터 없음 → SVM 스킵")
        except Exception as e:
            print(f"[{t.upper()}] SVM 오류: {e}")

    print("\n=== Running LSTM ===")
    for t in TIERS:
        try:
            rows = run_lstm_for_tier(t); all_rows += rows
            for r in rows: print("[LSTM]", r["tier"], r["split"], r["MAE"], r["RMSE"], r["R2"])
        except FileNotFoundError:
            print(f"[{t.upper()}] 데이터 없음 → LSTM 스킵")
        except Exception as e:
            print(f"[{t.upper()}] LSTM 오류: {e}")

    if all_rows:
        write_result_row(all_rows)
        print(f"\n저장 완료 → {RESULT_CSV}")
    else:
        print("\n기록할 결과가 없습니다.")

if __name__ == "__main__":
    main()
