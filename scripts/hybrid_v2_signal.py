"""
Signal-processing cues for factory audio: heavy clipping, loud machine bed, weak burst-on-peak.

All metrics are designed to fire on *spectral / impulsive novelty*, not on whether the waveform
peak exceeds the machine (bursts are often buried under clipping-level machine noise).
"""

from __future__ import annotations

import librosa
import numpy as np


def clip_fraction(y: np.ndarray, threshold: float = 0.94) -> float:
    """Fraction of samples near full scale (saturated ADC / limiter)."""
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0:
        return 0.0
    return float(np.mean(np.abs(y) >= threshold))


def stft_peak_factor(y: np.ndarray, sr: int, n_fft: int = 1024, hop: int = 256) -> float:
    """max(frame_energy) / mean(frame_energy) in STFT — impulsive / bursty vs steady noise."""
    y = np.asarray(y, dtype=np.float32)
    s = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop))
    e = np.mean(s * s, axis=0)
    if e.size == 0:
        return 1.0
    return float(np.max(e) / (np.mean(e) + 1e-12))


def band_energy_ratio(
    y: np.ndarray, sr: int, f_lo: float, f_hi: float, n_fft: int = 1024, hop: int = 256
) -> float:
    """Mean STFT magnitude in [f_lo, f_hi] Hz / mean full-band magnitude."""
    y = np.asarray(y, dtype=np.float32)
    stft = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    m = (freqs >= f_lo) & (freqs <= f_hi)
    band = float(np.mean(stft[m, :]) + 1e-12)
    full = float(np.mean(stft) + 1e-12)
    return band / full
