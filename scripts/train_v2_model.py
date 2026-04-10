#!/usr/bin/env python3
"""
Train hybrid_v2 CNN on X_burst.npy / X_neg.npy (mono 48 kHz, 300 ms windows, RMS=0.1).

Recreates the pipeline that produced:
  Mel (N, 64, 57, 1), handcrafted (N, 9), 5-fold CV best-of-3 seeds, final model best-of-3.

Outputs:
  models/hybrid_v2/model.keras
  models/hybrid_v2/norm_params.json
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import librosa
import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

# --- Audio / feature constants (must match inference on saved model) ---
SR = 48_000
WIN = 14_400
RMS_TARGET = 0.1
N_FFT = 1024
HOP = 256
N_MELS = 64
FMIN, FMAX = 50, 8000
TARGET_FRAMES = 57

CV_SEEDS = (42, 17, 91)
FINAL_SEEDS = (42, 17, 91)
EPOCHS_CV = 55
EPOCHS_FINAL = 70
PATIENCE = 8
BATCH = 64


def set_seed(s: int) -> None:
    np.random.seed(s)
    tf.random.set_seed(s)


def rms_norm(y: np.ndarray, target: float = RMS_TARGET) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    rms = float(np.sqrt(np.mean(y * y)) + 1e-9)
    return (y * (target / rms)).astype(np.float32)


def logmel_raw(y_norm: np.ndarray) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=y_norm,
        sr=SR,
        n_fft=N_FFT,
        hop_length=HOP,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        power=2.0,
    )
    mel = np.log1p(mel)
    if mel.shape[1] < TARGET_FRAMES:
        mel = np.pad(mel, ((0, 0), (0, TARGET_FRAMES - mel.shape[1])))
    else:
        mel = mel[:, :TARGET_FRAMES]
    return mel.astype(np.float32)


def mel_for_model(y: np.ndarray) -> np.ndarray:
    y = rms_norm(y[:WIN])
    mel = logmel_raw(y)
    m = float(mel.mean())
    s = float(mel.std() + 1e-6)
    return ((mel - m) / s)[..., np.newaxis].astype(np.float32)


def handcrafted_raw(y: np.ndarray) -> np.ndarray:
    y = rms_norm(y[:WIN])
    mel = logmel_raw(y)
    gmean = float(np.mean(mel))
    gstd = float(np.std(mel))
    edges = np.linspace(0, N_MELS, 8, dtype=int)
    bands = [float(np.mean(mel[edges[i] : edges[i + 1], :])) for i in range(7)]
    return np.array([gmean, gstd] + bands, dtype=np.float32)


def build_model() -> tf.keras.Model:
    mel_in = tf.keras.Input(shape=(64, 57, 1), name="mel_input")
    x = mel_in
    x = tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)
    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)
    x = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    feat_in = tf.keras.Input(shape=(9,), name="feat_input")
    v = tf.keras.layers.Dense(32, activation="relu")(feat_in)
    v = tf.keras.layers.Dropout(0.2)(v)

    c = tf.keras.layers.Concatenate()([x, v])
    c = tf.keras.layers.Dense(64, activation="relu")(c)
    c = tf.keras.layers.Dropout(0.3)(c)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(c)
    return tf.keras.Model(inputs=[mel_in, feat_in], outputs=out)


def compute_features(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = len(X)
    mels = np.empty((n, 64, 57, 1), dtype=np.float32)
    feats = np.empty((n, 9), dtype=np.float32)
    for i in range(n):
        if (i + 1) % 500 == 0 or i == 0:
            print(f"  mel {i + 1}/{n}...", flush=True)
        y = X[i].astype(np.float32)
        mels[i] = mel_for_model(y)
        feats[i] = handcrafted_raw(y)
    return mels, feats


def best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.05, 0.995, 0.005):
        pred = (probs >= t).astype(np.int32)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


def zero_fp_threshold(y_true: np.ndarray, probs: np.ndarray) -> Tuple[float, float]:
    """Highest t with no FP on negatives (original script behavior)."""
    for t in np.arange(0.99, 0.45, -0.01):
        pred = (probs >= t).astype(np.int32)
        if int(np.sum((pred == 1) & (y_true == 0))) == 0:
            return float(t), float(recall_score(y_true, pred, zero_division=0))
    return 0.95, 0.0


def main() -> None:
    root = Path(__file__).resolve().parent
    mdir = root / "models" / "hybrid_v2"
    mdir.mkdir(parents=True, exist_ok=True)

    Xb = np.load(mdir / "X_burst.npy")
    Xn = np.load(mdir / "X_neg.npy")
    n_burst, n_neg = len(Xb), len(Xn)
    print(f"Burst: {n_burst}, Negative: {n_neg}", flush=True)

    print("Computing mel-spectrograms...", flush=True)
    mb, fb = compute_features(Xb)
    print("Computing handcrafted features...", flush=True)
    mn, fn = compute_features(Xn)

    X_mel = np.concatenate([mb, mn], axis=0)
    X_feat = np.concatenate([fb, fn], axis=0)
    y = np.concatenate([np.ones(n_burst), np.zeros(n_neg)]).astype(np.float32)
    n_total = len(y)
    print(f"Mel shape: {X_mel.shape}", flush=True)
    print(f"Features shape: {X_feat.shape}", flush=True)

    w_neg = n_total / (2.0 * n_neg)
    w_burst = n_total / (2.0 * n_burst)
    print(f"Class weights: neg={w_neg:.2f} burst={w_burst:.2f}", flush=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_rows: List[Dict[str, float]] = []
    oof = np.zeros(n_total, dtype=np.float32)

    print("\n5-Fold Cross-Validation (best of 3 seeds per fold):", flush=True)
    for fold, (tr, va) in enumerate(skf.split(X_mel, y)):
        scaler = StandardScaler()
        feat_tr = scaler.fit_transform(X_feat[tr])
        feat_va = scaler.transform(X_feat[va])

        best_auc = -1.0
        best_w = None
        best_pv = None

        for seed in CV_SEEDS:
            set_seed(seed)
            model = build_model()
            model.compile(
                optimizer=tf.keras.optimizers.Adam(1e-3),
                loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.02),
                metrics=[tf.keras.metrics.AUC(name="auc")],
            )
            es = tf.keras.callbacks.EarlyStopping(
                monitor="val_auc", mode="max", patience=PATIENCE, restore_best_weights=True
            )
            model.fit(
                {"mel_input": X_mel[tr], "feat_input": feat_tr},
                y[tr],
                validation_data=({"mel_input": X_mel[va], "feat_input": feat_va}, y[va]),
                epochs=EPOCHS_CV,
                batch_size=BATCH,
                class_weight={0: w_neg, 1: w_burst},
                callbacks=[es],
                verbose=0,
            )
            pv = model.predict({"mel_input": X_mel[va], "feat_input": feat_va}, verbose=0).reshape(-1)
            auc = float(roc_auc_score(y[va], pv))
            if auc > best_auc:
                best_auc = auc
                best_w = model.get_weights()
                best_pv = pv

        assert best_w is not None and best_pv is not None
        oof[va] = best_pv
        yva = y[va]
        t_star = best_f1_threshold(yva, best_pv)
        pred = (best_pv >= t_star).astype(np.int32)
        f1 = float(f1_score(yva, pred, zero_division=0))
        prec = float(precision_score(yva, pred, zero_division=0))
        rec = float(recall_score(yva, pred, zero_division=0))
        print(f"  Fold {fold}: AUC={best_auc:.4f} F1={f1:.4f} Prec={prec:.4f} Rec={rec:.4f}", flush=True)
        fold_rows.append({"auc": best_auc, "f1": f1, "t": t_star})

    mean_auc = float(np.mean([r["auc"] for r in fold_rows]))
    mean_f1 = float(np.mean([r["f1"] for r in fold_rows]))
    med_t = float(np.median([r["t"] for r in fold_rows]))
    zt, zrec = zero_fp_threshold(y, oof)

    print("\nCV Summary:", flush=True)
    print(f"  Avg AUC: {mean_auc:.4f}", flush=True)
    print(f"  Avg F1:  {mean_f1:.4f}", flush=True)
    print(f"  Best F1 threshold: {med_t:.3f}", flush=True)
    print(f"  Zero-FP threshold: {zt:.3f} (recall={zrec:.3f})", flush=True)

    # Final model: scaler on all features, 85/15 stratified holdout, best of 3 seeds by val_loss
    scaler_all = StandardScaler()
    X_feat_s = scaler_all.fit_transform(X_feat)

    idx = np.random.RandomState(0).permutation(n_total)
    cut = int(n_total * 0.85)
    tr, va = idx[:cut], idx[cut:]
    mel_tr, mel_va = X_mel[tr], X_mel[va]
    f_tr, f_va = X_feat_s[tr], X_feat_s[va]
    y_tr, y_va = y[tr], y[va]

    print("\nTraining final model (best of 3)...", flush=True)
    best_loss = 1e9
    best_weights = None
    for attempt, seed in enumerate(FINAL_SEEDS):
        set_seed(seed)
        model = build_model()
        model.compile(optimizer=tf.keras.optimizers.Adam(8e-4), loss="binary_crossentropy")
        es = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=PATIENCE, restore_best_weights=True
        )
        h = model.fit(
            {"mel_input": mel_tr, "feat_input": f_tr},
            y_tr,
            validation_data=({"mel_input": mel_va, "feat_input": f_va}, y_va),
            epochs=EPOCHS_FINAL,
            batch_size=BATCH,
            class_weight={0: w_neg, 1: w_burst},
            callbacks=[es],
            verbose=0,
        )
        vl = float(min(h.history["val_loss"]))
        print(f"  Attempt {attempt}: loss={vl:.4f}", flush=True)
        if vl < best_loss:
            best_loss = vl
            best_weights = model.get_weights()

    model = build_model()
    model.set_weights(best_weights)
    model.save(mdir / "model.keras")

    p_all = model.predict({"mel_input": X_mel, "feat_input": X_feat_s}, verbose=0).reshape(-1)
    t_f1 = best_f1_threshold(y, p_all)

    norm: Dict[str, object] = {
        "feat_mean": scaler_all.mean_.astype(float).tolist(),
        "feat_std": np.sqrt(scaler_all.var_ + 1e-12).astype(float).tolist(),
        "threshold": float(zt),
        "best_f1_threshold": float(t_f1),
        "cv_avg_auc": mean_auc,
        "cv_avg_f1": mean_f1,
        "n_burst": n_burst,
        "n_neg": n_neg,
    }
    with open(mdir / "norm_params.json", "w", encoding="utf-8") as f:
        json.dump(norm, f, indent=2)

    print("\n" + "=" * 60, flush=True)
    print(f"MODEL SAVED to models/hybrid_v2/", flush=True)
    print(f"  Threshold (zero-FP): {zt:.3f}", flush=True)
    print(f"  CV Avg AUC: {mean_auc:.4f}", flush=True)
    print(f"  CV Avg F1:  {mean_f1:.4f}", flush=True)
    print(f"  Training: {n_burst} burst + {n_neg} negative samples", flush=True)
    print("=" * 60, flush=True)
    print(
        "\nNote: If zero-FP threshold kills recall, use best_f1_threshold in norm_params.json for deployment.",
        flush=True,
    )


if __name__ == "__main__":
    cpu = os.cpu_count() or 2
    tf.config.threading.set_inter_op_parallelism_threads(max(1, cpu // 2))
    main()
