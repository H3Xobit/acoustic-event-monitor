#!/usr/bin/env python3
"""
Audit-cleaned data preparation for the hybrid burst detector (V1).

Extracts 300ms windows from recordings, normalizes to RMS=0.1, and saves
training data to training_data/{X,y,labels}.npy.

Key audit fixes:
  1. friction/burst_session_3min.wav excluded (near-silent, not burst or friction)
  2. recordings/clip_0078_150939.wav excluded (no burst event)
  3. newmic_bursts_machine_30s.wav excluded (fully saturated, 0 extractable events)
  4. live_recording_60s.wav treated as burst source (contains burst events)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Tuple

import librosa
import numpy as np

SR = 48_000
WIN_MS = 300
WIN = int(SR * WIN_MS / 1000)  # 14400 samples
RMS_TARGET = 0.1

EXCLUDED_FILES = {
    "friction/burst_session_3min.wav": "near-silent noise (peak 0.004), not burst or friction",
    "recordings/clip_0078_150939.wav": "no burst event (peak 0.025, ratio 1.7x)",
    "newmic_bursts_machine_30s.wav": "fully saturated, 0 extractable burst events",
}


def rms_norm(y: np.ndarray, target: float = RMS_TARGET) -> np.ndarray:
    rms = float(np.sqrt(np.mean(y * y)) + 1e-9)
    return (y * (target / rms)).astype(np.float32)


def load_audio(path: str | Path) -> np.ndarray:
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    return y


def extract_burst_events(y: np.ndarray, min_ratio: float = 3.0) -> List[np.ndarray]:
    """Extract windows centred on energy spikes (burst events).

    Uses short-frame peak detection (2048 samples ~ 43ms) to find impulsive
    spikes, then extracts the surrounding 300ms window. This catches bursts
    even in recordings where the whole-window RMS ratio is moderate.
    """
    frame = 2048
    frame_rms = []
    for i in range(0, len(y) - frame + 1, frame):
        frame_rms.append(float(np.sqrt(np.mean(y[i:i + frame] ** 2))))
    if not frame_rms:
        return []
    median_fr = float(np.median(frame_rms))
    if median_fr < 1e-8:
        return []

    events = []
    last_end = -WIN
    for fi, rms in enumerate(frame_rms):
        if rms / median_fr >= min_ratio:
            centre = fi * frame + frame // 2
            start = max(0, centre - WIN // 2)
            end = start + WIN
            if end > len(y):
                start = max(0, len(y) - WIN)
                end = start + WIN
            if start <= last_end:
                continue
            if end <= len(y):
                events.append(y[start:end].copy())
                last_end = end
    return events


def extract_random_windows(y: np.ndarray, n: int, seed: int = 42) -> List[np.ndarray]:
    rng = np.random.RandomState(seed)
    windows = []
    max_start = len(y) - WIN
    if max_start <= 0:
        return windows
    starts = rng.randint(0, max_start, size=min(n, max_start // WIN + 1))
    for s in starts[:n]:
        windows.append(y[s:s + WIN].copy())
    return windows


def main() -> None:
    root = Path(__file__).resolve().parent
    audio = root / "data" / "audio_files"
    out_dir = root / "training_data"
    out_dir.mkdir(exist_ok=True)

    print("=" * 70)
    print("AUDIT-CLEANED DATA PREPARATION V2")
    print("=" * 70)
    print()

    print("Excluded files:")
    for fn, reason in EXCLUDED_FILES.items():
        print(f"  EXCLUDED: {fn} — {reason}")
    print()

    all_windows: List[np.ndarray] = []
    all_labels: List[str] = []

    # --- BURST EVENTS ---
    print("=" * 70)
    print("BURST EVENTS")
    print("=" * 70)

    # recordings/ clips (5-second clips with burst inside)
    rec_dir = audio / "recordings"
    burst_from_clips = 0
    if rec_dir.is_dir():
        for wav in sorted(rec_dir.glob("*.wav")):
            if f"recordings/{wav.name}" in EXCLUDED_FILES:
                print(f"  SKIP {wav.name} (no burst event)")
                continue
            y = load_audio(wav)
            if len(y) >= WIN:
                all_windows.append(y[:WIN])
                all_labels.append("burst")
                burst_from_clips += 1
    print(f"  recordings/ clips: {burst_from_clips} events from {burst_from_clips} files")

    # Long burst recordings
    burst_long_files = [
        "bursts_no_machine_60s.wav",
        "newmic_bursts_nomachine_30s.wav",
        "edgepc_bursts_nomachine_30s.wav",
        "live_burst_session_2min.wav",
        "live_recording_60s.wav",
    ]
    total_long = 0
    for fn in burst_long_files:
        fp = audio / fn
        if not fp.is_file():
            continue
        y = load_audio(fp)
        events = extract_burst_events(y, min_ratio=5.0)
        print(f"  {fn}: {len(events)} events")
        for e in events:
            all_windows.append(e)
            all_labels.append("burst")
        total_long += len(events)
    print(f"  Long recordings: {total_long} events")

    # Weak-contrast edge PC recordings (lower threshold)
    weak_files = [
        "edgepc_bursts_30s.wav",
        "edgepc_bursts_60s.wav",
        "edgepc_bursts_machine_45s.wav",
    ]
    total_weak = 0
    for fn in weak_files:
        fp = audio / fn
        if not fp.is_file():
            continue
        y = load_audio(fp)
        events = extract_burst_events(y, min_ratio=3.0)
        print(f"  {fn} (weak contrast): {len(events)} events")
        for e in events:
            all_windows.append(e)
            all_labels.append("burst")
        total_weak += len(events)
    print(f"  Weak-contrast edge PC: {total_weak} events")

    n_burst = sum(1 for l in all_labels if l == "burst")
    print(f"\n  TOTAL BURST: {n_burst}")

    # --- MACHINE NOISE ---
    print()
    print("=" * 70)
    print("MACHINE NOISE")
    print("=" * 70)

    machine_dir = audio / "machine"
    mc_count = 0
    max_per_clip = 2
    n_machine_files = 0
    if machine_dir.is_dir():
        for wav in sorted(machine_dir.glob("*.wav")):
            n_machine_files += 1
            y = load_audio(wav)
            wins_from_clip = 0
            for i in range(0, len(y) - WIN + 1, WIN):
                if wins_from_clip >= max_per_clip:
                    break
                all_windows.append(y[i:i + WIN])
                all_labels.append("machine")
                mc_count += 1
                wins_from_clip += 1
    print(f"  machine/ clips: {mc_count} windows from {n_machine_files} files")

    machine_long_files = [
        "newmic_machine_only_30s.wav",
        "edgepc_machine_only_30s.wav",
    ]
    ml_count = 0
    for fn in machine_long_files:
        fp = audio / fn
        if not fp.is_file():
            continue
        y = load_audio(fp)
        wins = extract_random_windows(y, 50)
        print(f"  {fn}: {len(wins)} windows")
        for w in wins:
            all_windows.append(w)
            all_labels.append("machine")
        ml_count += len(wins)
    print(f"  Long recordings: {ml_count} windows")
    print(f"\n  TOTAL MACHINE: {mc_count + ml_count}")

    # --- FRICTION ---
    print()
    print("=" * 70)
    print("FRICTION")
    print("=" * 70)

    friction_files = [
        ("friction/friction.wav", "friction.wav", 32),
        ("friction/friction_3min.wav", "friction_3min.wav", 40),
        ("bag_friction_30s.wav", "bag_friction_30s.wav", 40),
        ("bag_friction_with_machine_30s.wav", "bag_friction_with_machine_30s.wav", 40),
        ("newmic_friction_machine_30s.wav", "newmic_friction_machine_30s.wav", 40),
        ("newmic_friction_nomachine_30s.wav", "newmic_friction_nomachine_30s.wav", 40),
        ("edgepc_friction_machine_30s.wav", "edgepc_friction_machine_30s.wav", 40),
        ("edgepc_friction_nomachine_30s.wav", "edgepc_friction_nomachine_30s.wav", 40),
    ]
    fr_total = 0
    for rel_path, display, n in friction_files:
        fp = audio / rel_path
        if not fp.is_file():
            continue
        y = load_audio(fp)
        wins = extract_random_windows(y, n)
        print(f"  {display}: {len(wins)} windows")
        for w in wins:
            all_windows.append(w)
            all_labels.append("friction")
        fr_total += len(wins)
    print(f"\n  TOTAL FRICTION: {fr_total}")

    # --- DISTANT BURSTS (augmented) ---
    print()
    print("=" * 70)
    print("DISTANT BURSTS (augmented)")
    print("=" * 70)

    dist_dir = audio / "distant_bursts_augmented"
    dist_count = 0
    if dist_dir.is_dir():
        for wav in sorted(dist_dir.glob("*.wav")):
            y = load_audio(wav)
            if len(y) >= WIN:
                all_windows.append(y[:WIN])
                all_labels.append("burst")
                dist_count += 1
    print(f"  distant_bursts_augmented/: {dist_count} clips")

    dist_orig_dir = audio / "distant_bursts"
    dist_orig_count = 0
    if dist_orig_dir.is_dir():
        for wav in sorted(dist_orig_dir.glob("*.wav")):
            if wav.stem.startswith("machine_"):
                continue
            y = load_audio(wav)
            if len(y) >= WIN:
                all_windows.append(y[:WIN])
                all_labels.append("burst")
                dist_orig_count += 1
    print(f"  distant_bursts/ (originals): {dist_orig_count} clips")
    print(f"\n  TOTAL DISTANT BURST: {dist_count + dist_orig_count}")

    n_burst_total = sum(1 for l in all_labels if l == "burst")
    print(f"\n  GRAND TOTAL BURST (close + distant): {n_burst_total}")

    # --- NEGATIVES ---
    print()
    print("=" * 70)
    print("NEGATIVES (public environmental sounds)")
    print("=" * 70)

    neg_dir = audio / "negatives_public"
    neg_count = 0
    max_neg = 600
    if neg_dir.is_dir():
        wavs = sorted(neg_dir.glob("*.wav"))[:max_neg]
        for wav in wavs:
            y = load_audio(wav)
            if len(y) < WIN:
                y = np.pad(y, (0, WIN - len(y)))
            all_windows.append(y[:WIN])
            all_labels.append("negative")
            neg_count += 1
    print(f"  negatives_public/: {neg_count} samples")

    # Machine windows from the distant burst session
    dist_mach_count = 0
    if dist_orig_dir.is_dir():
        for wav in sorted(dist_orig_dir.glob("machine_*.wav")):
            y = load_audio(wav)
            if len(y) >= WIN:
                all_windows.append(y[:WIN])
                all_labels.append("machine")
                dist_mach_count += 1
    print(f"  distant_bursts/ machine windows: {dist_mach_count} samples")

    # Extra machine windows from the distant burst full recording
    dist_session = audio / "distant_burst_session.wav"
    dist_session_mach = 0
    if dist_session.is_file():
        y_full = load_audio(dist_session)
        burst_zones = set()
        for bt in [8.6, 20.1, 25.4, 31.1, 36.5, 47.7, 113.8]:
            for off_s in np.arange(bt - 0.5, bt + 0.5, 0.3):
                burst_zones.add(int(off_s))
        for i in range(0, len(y_full) - WIN, WIN * 2):
            t_sec = i / SR
            if int(t_sec) in burst_zones:
                continue
            w = y_full[i:i + WIN]
            w_rms = float(np.sqrt(np.mean(w ** 2)))
            if w_rms > 0.01:
                all_windows.append(w)
                all_labels.append("machine")
                dist_session_mach += 1
                if dist_session_mach >= 80:
                    break
    print(f"  distant_burst_session.wav machine windows: {dist_session_mach} samples")
    print(f"\n  TOTAL NEGATIVES: {neg_count + dist_mach_count + dist_session_mach}")

    # --- NORMALIZE AND SAVE ---
    print()
    print("=" * 70)
    print("NORMALIZING AND SAVING")
    print("=" * 70)

    X_list = []
    for w in all_windows:
        w = w.astype(np.float32)
        if len(w) < WIN:
            w = np.pad(w, (0, WIN - len(w)))
        elif len(w) > WIN:
            w = w[:WIN]
        X_list.append(rms_norm(w))

    X = np.array(X_list, dtype=np.float32)
    labels = np.array(all_labels)
    y = (labels == "burst").astype(np.float32)

    print(f"\nVolume verification (should all be ~0.1):")
    for cls in ["burst", "machine", "friction", "negative"]:
        mask = labels == cls
        if mask.sum() == 0:
            continue
        rms_vals = np.sqrt(np.mean(X[mask] ** 2, axis=1))
        print(
            f"  {cls:12s}:  {mask.sum():>4d} samples | "
            f"RMS mean={rms_vals.mean():.4f} median={np.median(rms_vals):.4f} "
            f"min={rms_vals.min():.4f} max={rms_vals.max():.4f}"
        )

    np.save(out_dir / "X.npy", X)
    np.save(out_dir / "y.npy", y)
    np.save(out_dir / "labels.npy", labels)

    meta = {
        "version": "v2_audit_cleaned",
        "total_samples": len(X),
        "burst_count": int(y.sum()),
        "non_burst_count": int(len(y) - y.sum()),
        "window_ms": WIN_MS,
        "window_samples": WIN,
        "sample_rate": SR,
        "target_rms": RMS_TARGET,
        "excluded_files": EXCLUDED_FILES,
        "classes": {cls: int((labels == cls).sum()) for cls in ["burst", "machine", "friction", "negative"]},
    }
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved to: {out_dir}/")
    print(f"  X.npy: {X.shape}")
    print(f"  y.npy: {y.shape}")
    print(f"  Burst: {int(y.sum())}, Non-burst: {int(len(y) - y.sum())}")


if __name__ == "__main__":
    main()
