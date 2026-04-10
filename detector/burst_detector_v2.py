#!/usr/bin/env python3
"""
Hybrid Bag-Burst Detector v2 — SP pre-filter + ML brain + MQTT publishing.

No calibration. No machine dependency. Works with any machine pattern.
SP flags activity + checks burst shape, ML confirms it's a bag burst.
On detection, publishes JSON to MQTT broker.
"""
from __future__ import annotations

import os as _os
_os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import datetime
import json
import os
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Optional

warnings.filterwarnings("ignore")

import librosa
import numpy as np
from scipy.signal import butter, sosfilt

SR = 48_000
WIN = 14_400
N_FFT = 1024
HOP = 256
N_MELS = 64
FMIN, FMAX = 50, 8000
TARGET_FRAMES = 57
RMS_TARGET = 0.1

BP_LOW = 1000.0
BP_HIGH = 2000.0
SP_GATE = 1.5
SP_EMA_ALPHA = 0.01
SP_WARMUP_CHUNKS = 30
CHUNK_MS = 100
CHUNK_SAMPLES = int(SR * CHUNK_MS / 1000)

BURST_SHAPE_MIN = 0.03

ML_THRESHOLD = 0.60
SP_BURST_RATIO = 4.0
SP_BURST_WIDE = 0.35
SP_BURST_RMS = 0.35
SP_BURST_ML_FLOOR = 0.001
CLIP_THRESHOLD = 0.94
MIN_CLIP_RUN_MS = float(os.getenv("MIN_CLIP_RUN_MS", "12.0"))
MIN_CLIP_TOTAL_MS = float(os.getenv("MIN_CLIP_TOTAL_MS", "15.0"))
DEBOUNCE_SEC = 1.5

MQTT_BROKER = os.getenv("MQTT_BROKER", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
MQTT_TOPIC = os.getenv("MQTT_TOPIC", "burst_detector/events")
MQTT_RETRY_SEC = 60

try:
    import paho.mqtt.client as _paho_mqtt
    _HAS_MQTT = True
except ImportError:
    _HAS_MQTT = False


class _MQTTPublisher:
    """Non-blocking MQTT publisher with auto-reconnect."""

    def __init__(self, broker, port):
        self._broker = broker
        self._port = port
        self._connected = False
        self._client = None
        self._lock = threading.Lock()
        if not _HAS_MQTT:
            print("MQTT: paho-mqtt not installed, publishing disabled", flush=True)
            return
        self._client = _paho_mqtt.Client(_paho_mqtt.CallbackAPIVersion.VERSION2)
        self._client.on_connect = self._on_connect
        self._client.on_disconnect = self._on_disconnect
        self._do_connect()

    def _on_connect(self, client, userdata, flags, rc, properties=None):
        self._connected = (rc == 0)
        if rc == 0:
            print("MQTT: Connected to %s:%d" % (self._broker, self._port), flush=True)
        else:
            print("MQTT: Connection failed (rc=%d)" % rc, flush=True)

    def _on_disconnect(self, client, userdata, flags, rc, properties=None):
        self._connected = False
        if rc != 0:
            print("MQTT: Disconnected, will retry in %ds" % MQTT_RETRY_SEC, flush=True)

    def _do_connect(self):
        try:
            self._client.connect_async(self._broker, self._port, 60)
            self._client.loop_start()
        except Exception as e:
            print("MQTT: Connect error: %s" % e, flush=True)
            self._schedule_reconnect()

    def _schedule_reconnect(self):
        t = threading.Timer(MQTT_RETRY_SEC, self._do_connect)
        t.daemon = True
        t.start()

    def publish(self, payload: dict):
        if not _HAS_MQTT or self._client is None:
            return
        try:
            msg = json.dumps(payload, ensure_ascii=False)
            self._client.publish(MQTT_TOPIC, msg, qos=1)
        except Exception as e:
            print("MQTT: Publish error: %s" % e, flush=True)

    @property
    def status(self):
        if not _HAS_MQTT:
            return "disabled (no paho-mqtt)"
        return "connected" if self._connected else "disconnected"

    def stop(self):
        if self._client:
            self._client.loop_stop()
            self._client.disconnect()


def _make_mqtt_payload(burst_count, detection_type, ml_prob, sp_ratio, density):
    now = datetime.datetime.now()
    return {
        "line": "bja",
        "pno": "Sound Recognition",
        "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
        "burst_detected": True,
        "msg-type": "\u7834\u88c2\u691c\u51fa",
        "burst_number": burst_count,
        "detection_method": detection_type,
        "ml_probability": round(ml_prob, 4),
        "sp_ratio": round(sp_ratio, 4),
        "burst_density": round(density, 4),
        "ml_threshold": ML_THRESHOLD,
        "sp_gate": SP_GATE,
    }


def _bandpass(sr, order=4):
    return butter(order, [BP_LOW, BP_HIGH], btype="band", fs=sr, output="sos")


def _rms_norm(y):
    return (y * (RMS_TARGET / (float(np.sqrt(np.mean(y * y))) + 1e-9))).astype(np.float32)


def _logmel(y):
    mel = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=N_FFT, hop_length=HOP,
        n_mels=N_MELS, fmin=FMIN, fmax=FMAX, power=2.0)
    mel = np.log1p(mel)
    if mel.shape[1] < TARGET_FRAMES:
        mel = np.pad(mel, ((0, 0), (0, TARGET_FRAMES - mel.shape[1])))
    else:
        mel = mel[:, :TARGET_FRAMES]
    return mel.astype(np.float32)


def _mel_for_model(y):
    y = _rms_norm(y[:WIN])
    mel = _logmel(y)
    m, s = float(mel.mean()), float(mel.std() + 1e-6)
    return ((mel - m) / s)[..., np.newaxis].astype(np.float32)


def _handcrafted(y):
    y = _rms_norm(y[:WIN])
    mel = _logmel(y)
    gm, gs = float(np.mean(mel)), float(np.std(mel))
    edges = np.linspace(0, N_MELS, 8, dtype=int)
    bands = [float(np.mean(mel[edges[i]:edges[i+1], :])) for i in range(7)]
    sf = float(np.mean(np.sqrt(np.sum(np.diff(mel, axis=1)**2, axis=0))))
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=2048, hop_length=HOP)[0]
    zv = float(np.var(zcr))
    fl = 2048
    fe = [float(np.mean(y[i:i+fl]**2)) for i in range(0, len(y)-fl, fl)]
    ev = float(np.var(fe)) if fe else 0.0
    pr = float(np.max(np.abs(y)) / (np.mean(np.abs(y)) + 1e-9))
    return np.array([gm, gs] + bands + [sf, zv, ev, pr], dtype=np.float32)


def _is_clip(y):
    clipped = np.abs(y) >= CLIP_THRESHOLD
    mr = int(MIN_CLIP_RUN_MS * SR / 1000)
    mt = int(MIN_CLIP_TOTAL_MS * SR / 1000)
    lr = cr = tc = 0
    for c in clipped:
        if c:
            cr += 1; tc += 1; lr = max(lr, cr)
        else:
            cr = 0
    return lr >= mr and tc >= mt


def _burst_density(chunk):
    peak = float(np.max(np.abs(chunk)))
    if peak < 0.01:
        return 0.0
    return float(np.mean(np.abs(chunk) > peak * 0.5))


def _wideband_frac(chunk):
    fft = np.abs(np.fft.rfft(chunk))
    freqs = np.fft.rfftfreq(len(chunk), 1.0 / SR)
    mask = (freqs >= 500) & (freqs <= 4000)
    e_band = float(np.sum(fft[mask] ** 2))
    e_total = float(np.sum(fft ** 2))
    return e_band / max(e_total, 1e-9)


def _build_win(ring, n):
    if not ring:
        return np.zeros(n, dtype=np.float32)
    w = np.concatenate(ring[-3:]) if len(ring) >= 3 else np.concatenate(ring)
    if len(w) > n:
        w = w[-n:]
    elif len(w) < n:
        w = np.pad(w, (n - len(w), 0))
    return w.astype(np.float32)


class _ML:
    def __init__(self, model_dir=None):
        root = Path(__file__).resolve().parent
        d = Path(model_dir) if model_dir else root / "models" / "hybrid_v1"
        with open(d / "norm_params.json") as f:
            self.norm = json.load(f)
        self.fm = np.array(self.norm["feat_mean"], dtype=np.float32)
        self.fs = np.array(self.norm["feat_std"], dtype=np.float32)
        import tensorflow as tf
        self.model = tf.keras.models.load_model(str(d / "model.keras"), compile=False)

    def __call__(self, y):
        if len(y) < WIN:
            y = np.pad(y, (0, WIN - len(y)))
        mel = _mel_for_model(y)[np.newaxis, ...]
        feat = ((_handcrafted(y) - self.fm) / (self.fs + 1e-6))[np.newaxis, ...]
        p = self.model({"mel_input": mel, "feat_input": feat}, training=False)
        return float(np.asarray(p).reshape(-1)[0])


def run_mic():
    device = os.getenv("ARECORD_DEVICE", "plughw:1,0")
    verbose = "-v" in sys.argv or "--verbose" in sys.argv

    root = Path(__file__).resolve().parent
    logd = root / "logs"; logd.mkdir(exist_ok=True)
    clipd = root / "audio_clips"; clipd.mkdir(exist_ok=True)

    print("Loading model...", flush=True)
    ml = _ML()

    mqtt = _MQTTPublisher(MQTT_BROKER, MQTT_PORT)
    time.sleep(0.5)

    sos = _bandpass(SR)
    proc = subprocess.Popen(
        ["arecord", "-q", "-f", "S16_LE", "-c", "1", "-r", str(SR), "-t", "raw", "-D", device],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    show_viz = "--viz" in sys.argv
    VIZ_EVERY = 4

    print("Bag Burst Detector v2 | ML >= %.2f | MQTT: %s | Listening..." % (ML_THRESHOLD, mqtt.status), flush=True)
    if show_viz:
        print("Viz ON | scroll up to review history", flush=True)

    zi = np.zeros((sos.shape[0], 2))
    bl = None
    ci = 0
    last_t = -999.0
    ring = []
    ring_max = int(1.0 * SR / CHUNK_SAMPLES)
    burst_count = 0
    viz_n = 0
    peak_r = 0.0
    peak_tag = ""

    def _bar(ratio, width=40, cap=20.0):
        n = min(int(ratio / cap * width), width)
        return "|" * n

    try:
        while True:
            raw = proc.stdout.read(CHUNK_SAMPLES * 2)
            if not raw or len(raw) < CHUNK_SAMPLES * 2:
                break
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            ci += 1
            ring.append(audio.copy())
            if len(ring) > ring_max:
                ring.pop(0)

            bp, zi = sosfilt(sos, audio, zi=zi)
            bp_rms = float(np.sqrt(np.mean(bp ** 2)))

            if bl is None:
                bl = bp_rms
                continue
            if ci <= SP_WARMUP_CHUNKS:
                bl = 0.9 * bl + 0.1 * bp_rms
                continue

            ratio = bp_rms / max(bl, 1e-9)
            now = time.time()

            if _is_clip(audio):
                if (now - last_t) >= DEBOUNCE_SEC:
                    last_t = now
                    burst_count += 1
                    ts = datetime.datetime.now().strftime("%H:%M:%S")
                    print("[%s] %-40s r=%5.1f  <<< BURST #%d (clip) >>>" % (ts, _bar(ratio), ratio, burst_count), flush=True)
                    _save(clipd, logd, ring, 0.0, 1.0)
                    mqtt.publish(_make_mqtt_payload(burst_count, "clip", 1.0, ratio, 1.0))
                elif show_viz:
                    ts = datetime.datetime.now().strftime("%H:%M:%S")
                    print("[%s] %-40s r=%5.1f  (debounce)" % (ts, _bar(ratio), ratio), flush=True)
                continue

            if ratio >= SP_GATE:
                density = _burst_density(audio)
                if density < BURST_SHAPE_MIN:
                    if show_viz:
                        if ratio > peak_r:
                            peak_r = ratio
                            peak_tag = "low-dens"
                    continue

                if (now - last_t) < DEBOUNCE_SEC:
                    if show_viz:
                        if ratio > peak_r:
                            peak_r = ratio
                            peak_tag = "debounce"
                    continue

                raw_rms = float(np.sqrt(np.mean(audio ** 2)))
                wf = _wideband_frac(audio)
                w = _build_win(ring, WIN)
                p = ml(w)

                if ratio >= SP_BURST_RATIO and wf >= SP_BURST_WIDE and raw_rms >= SP_BURST_RMS and p >= SP_BURST_ML_FLOOR:
                    last_t = now
                    burst_count += 1
                    ts = datetime.datetime.now().strftime("%H:%M:%S")
                    print("[%s] %-40s r=%5.1f  <<< BURST #%d (sp+ml=%.3f) >>>" % (ts, _bar(ratio), ratio, burst_count, p), flush=True)
                    _save(clipd, logd, ring, ratio, p)
                    mqtt.publish(_make_mqtt_payload(burst_count, "SP+ML-wb", p, ratio, density))
                    continue
                need = ML_THRESHOLD if density >= 0.35 else 0.90
                if p >= need:
                    last_t = now
                    burst_count += 1
                    ts = datetime.datetime.now().strftime("%H:%M:%S")
                    print("[%s] %-40s r=%5.1f  <<< BURST #%d (ml=%.2f) >>>" % (ts, _bar(ratio), ratio, burst_count, p), flush=True)
                    _save(clipd, logd, ring, ratio, p)
                    mqtt.publish(_make_mqtt_payload(burst_count, "SP+ML", p, ratio, density))
                else:
                    if show_viz and p > 0.01:
                        ts = datetime.datetime.now().strftime("%H:%M:%S")
                        print("[%s] %-40s r=%5.1f  REJECT ml=%.2f<%.2f" % (ts, _bar(ratio), ratio, p, need), flush=True)
                    elif show_viz:
                        if ratio > peak_r:
                            peak_r = ratio
                            peak_tag = "ml=0"
                continue

            if show_viz:
                viz_n += 1
                if viz_n % VIZ_EVERY == 0:
                    ts = datetime.datetime.now().strftime("%H:%M:%S")
                    r_show = max(ratio, peak_r)
                    tag = ""
                    if peak_r > ratio:
                        tag = "  pk=%.1f %s" % (peak_r, peak_tag)
                    print("[%s] %-40s r=%5.1f%s" % (ts, _bar(r_show), r_show, tag), flush=True)
                    peak_r = 0.0
                    peak_tag = ""

            bl = (1 - SP_EMA_ALPHA) * bl + SP_EMA_ALPHA * bp_rms

    except KeyboardInterrupt:
        print("\nStopped. Total bursts: %d" % burst_count, flush=True)
    finally:
        mqtt.stop()
        proc.terminate()


def _save(clipd, logd, ring, ratio, prob):
    try:
        import soundfile as sf
        clip = np.concatenate(ring) if ring else np.zeros(100)
        sf.write(str(clipd / ("burst_%d.wav" % int(time.time() * 1000))), clip, SR)
    except Exception:
        pass
    try:
        with open(logd / "detections.log", "a") as f:
            f.write("%s  ml=%.3f\n" % (
                datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), prob))
    except OSError:
        pass


def score_wav(path: Path):
    ml = _ML()
    sos = _bandpass(SR)
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    zi = np.zeros((sos.shape[0], 2))
    bl = None; ci = 0; last_t = -999.0; results = []

    for start in range(0, len(y) - CHUNK_SAMPLES, CHUNK_SAMPLES):
        chunk = y[start:start + CHUNK_SAMPLES]
        bp_c, zi = sosfilt(sos, chunk, zi=zi)
        bp_rms = float(np.sqrt(np.mean(bp_c ** 2)))
        t = start / SR; ci += 1

        if bl is None: bl = bp_rms; continue
        if ci <= SP_WARMUP_CHUNKS: bl = 0.9 * bl + 0.1 * bp_rms; continue

        ratio = bp_rms / max(bl, 1e-9)

        if _is_clip(chunk):
            if (t - last_t) >= DEBOUNCE_SEC:
                last_t = t
                results.append((t, {"ratio": ratio, "prob": 1.0, "path": "clip"}))
            continue

        if ratio >= SP_GATE:
            density = _burst_density(chunk)
            if density < BURST_SHAPE_MIN:
                continue

            if (t - last_t) < DEBOUNCE_SEC:
                continue

            raw_rms = float(np.sqrt(np.mean(chunk ** 2)))
            wf = _wideband_frac(chunk)
            ws = max(0, start + CHUNK_SAMPLES - WIN)
            w = y[ws:ws + WIN]
            if len(w) < WIN: w = np.pad(w, (0, WIN - len(w)))
            p = ml(w.astype(np.float32))

            if ratio >= SP_BURST_RATIO and wf >= SP_BURST_WIDE and raw_rms >= SP_BURST_RMS and p >= SP_BURST_ML_FLOOR:
                last_t = t
                results.append((t, {"ratio": ratio, "prob": p, "path": "SP+ML-wb"}))
                continue
            need = ML_THRESHOLD if density >= 0.35 else 0.90
            if p >= need:
                last_t = t
                results.append((t, {"ratio": ratio, "prob": p, "path": "SP+ML"}))
            continue

        bl = (1 - SP_EMA_ALPHA) * bl + SP_EMA_ALPHA * bp_rms

    return results


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--wav":
        r = score_wav(Path(sys.argv[2]))
        print("Detections: %d" % len(r))
        for t, d in r[:50]:
            print("  t=%.2fs  ml=%.3f  [%s]" % (t, d["prob"], d["path"]))
        return
    run_mic()


if __name__ == "__main__":
    main()
