"""
Feature pipeline for models/hybrid_v2/model.keras (must match train_v2_model.py).

Factory / loud-machine note:
  Windows are scaled to fixed RMS before the CNN. A bag burst does **not** need to exceed
  the machine’s waveform peak to be classified; the model compares normalized spectral shape.

Audio: mono float32, 48 kHz, 14_400 samples = 300 ms.
Normalize waveform to RMS=0.1 before mel / stats (matches X_burst.npy / X_neg.npy).

Handcrafted vector (9): global mean of log1p-mel, global std, then mean log1p energy
in 7 equal mel-band slices (64 mel bins -> 8 edges -> 7 bands).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import librosa
import numpy as np


@dataclass(frozen=True)
class HybridV2FeatureConfig:
    sample_rate: int = 48_000
    window_samples: int = 14_400
    rms_target: float = 0.1
    n_mels: int = 64
    n_fft: int = 1024
    hop_length: int = 256
    fmin: int = 50
    fmax: int = 8000
    target_frames: int = 57


def load_norm_params(model_dir: Path) -> Dict[str, Any]:
    path = model_dir / "norm_params.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_rms(audio: np.ndarray, target: float = 0.1, eps: float = 1e-9) -> np.ndarray:
    y = np.asarray(audio, dtype=np.float32)
    rms = float(np.sqrt(np.mean(y * y)) + eps)
    return (y * (target / rms)).astype(np.float32)


def compute_logmel(y_norm: np.ndarray, cfg: HybridV2FeatureConfig) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=y_norm,
        sr=cfg.sample_rate,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        n_mels=cfg.n_mels,
        fmin=cfg.fmin,
        fmax=cfg.fmax,
        power=2.0,
    )
    mel = np.log1p(mel)
    t = cfg.target_frames
    if mel.shape[1] < t:
        mel = np.pad(mel, ((0, 0), (0, t - mel.shape[1])))
    else:
        mel = mel[:, :t]
    return mel.astype(np.float32)


def mel_for_model(audio: np.ndarray, cfg: HybridV2FeatureConfig) -> np.ndarray:
    """Shape (64, 57, 1) float32 — per-window global z-score on log1p-mel."""
    y = normalize_rms(audio[: cfg.window_samples], cfg.rms_target)
    mel = compute_logmel(y, cfg)
    m = float(mel.mean())
    s = float(mel.std() + 1e-6)
    mel_z = (mel - m) / s
    return mel_z[..., np.newaxis]


def handcrafted_for_model(audio: np.ndarray, cfg: HybridV2FeatureConfig) -> np.ndarray:
    """Shape (9,) float32 — raw stats (StandardScaler applied separately)."""
    y = normalize_rms(audio[: cfg.window_samples], cfg.rms_target)
    mel = compute_logmel(y, cfg)
    gmean = float(np.mean(mel))
    gstd = float(np.std(mel))
    edges = np.linspace(0, cfg.n_mels, 8, dtype=int)
    bands = [float(np.mean(mel[edges[i] : edges[i + 1], :])) for i in range(7)]
    return np.array([gmean, gstd] + bands, dtype=np.float32)


def standardize_feats(vec: np.ndarray, norm: Dict[str, Any]) -> np.ndarray:
    mean = np.asarray(norm["feat_mean"], dtype=np.float32)
    std = np.asarray(norm["feat_std"], dtype=np.float32)
    return ((vec - mean) / (std + 1e-6)).astype(np.float32)


def build_model_inputs(
    audio: np.ndarray, cfg: HybridV2FeatureConfig, norm: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray]:
    mel = mel_for_model(audio, cfg)[np.newaxis, ...]
    raw = handcrafted_for_model(audio, cfg)
    vec = standardize_feats(raw, norm)[np.newaxis, ...]
    return mel, vec
