# Acoustic Event Monitor

Real-time industrial acoustic event detection system built for factory-floor deployment. Designed to detect high-energy transient events (bag bursts) on packaging lines using a hybrid signal processing and pattern classification pipeline.

Runs 24/7 on an edge PC with a USB microphone, publishing detections via MQTT.

---

## Architecture

```
USB Microphone
      │
      ▼
┌─────────────────────────────────────┐
│         Signal Processing           │
│  Bandpass Filter (1-2 kHz)          │
│  Adaptive EMA Baseline Tracking     │
│  Burst Shape / Density Analysis     │
│  Wideband Energy Fraction           │
│  Clip Detection                     │
├─────────────────────────────────────┤
│       Pattern Classifier (CNN)      │
│  Mel-spectrogram + Handcrafted      │
│  Features → Binary Classification   │
├─────────────────────────────────────┤
│        Decision Logic               │
│  Multi-path: Clip / SP+ML / SP+ML  │
│  Debounce · MQTT Publish · Logging  │
└─────────────────────────────────────┘
```

**Detection paths:**

| Path | Trigger | Confirmation |
|------|---------|-------------|
| **Clip** | ADC clipping detected | — |
| **SP+ML** | SP ratio ≥ gate, density ≥ threshold | ML probability ≥ threshold |
| **SP+ML-wb** | High SP ratio + wideband energy + RMS | ML sanity check (p > 0.001) |

## Project Structure

```
acoustic-event-monitor/
├── detector/
│   └── burst_detector_v2.py       # Production detector (mic + wav modes)
├── models/
│   └── hybrid_v1/
│       ├── model.keras             # Trained classifier
│       └── norm_params.json        # Feature normalization parameters
├── scripts/
│   ├── train_v2_model.py           # Model training pipeline
│   ├── prepare_training_data.py    # Dataset preparation
│   ├── hybrid_v2_features.py       # Feature extraction utilities
│   └── hybrid_v2_signal.py         # Signal processing utilities
├── config/
│   └── asound.conf                 # ALSA audio configuration
├── edge/
│   ├── protect-detector.sh         # OverlayFS filesystem protection
│   ├── protect-detector.service    # systemd unit for OverlayFS
│   └── DEPLOYMENT.md               # Edge PC deployment guide
├── requirements.txt                # Runtime dependencies
└── requirements-train.txt          # Training dependencies
```

## Quick Start

### Run on a WAV file

```bash
cd detector
python3 burst_detector_v2.py --wav /path/to/recording.wav
```

### Run live from microphone

```bash
cd detector
python3 burst_detector_v2.py --mic
```

### Run with terminal visualization

```bash
cd detector
python3 burst_detector_v2.py --mic --viz
```

### MQTT output

Detections are published to `burst_detector/events` as JSON:

```json
{
  "line": "bja",
  "pno": "Sound Recognition",
  "timestamp": "2026-04-10 14:30:00",
  "burst_detected": true,
  "msg-type": "破裂検出",
  "burst_number": 1,
  "detection_method": "SP+ML",
  "ml_probability": 0.9932,
  "sp_ratio": 6.2,
  "burst_density": 0.45
}
```

## Configuration

Key parameters in `burst_detector_v2.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `SP_GATE` | 1.5 | Minimum SP ratio to trigger analysis |
| `ML_THRESHOLD` | 0.60 | ML confidence threshold for standard path |
| `SP_BURST_RATIO` | 4.0 | SP ratio threshold for wideband path |
| `SP_BURST_WIDE` | 0.35 | Wideband energy fraction threshold |
| `SP_BURST_RMS` | 0.35 | Raw RMS threshold for wideband path |
| `DEBOUNCE_SEC` | 1.5 | Minimum gap between detections |
| `CLIP_THRESHOLD` | 0.94 | ADC clipping detection threshold |
| `BP_LOW / BP_HIGH` | 1000 / 2000 | Bandpass filter range (Hz) |

Environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `MQTT_BROKER` | localhost | MQTT broker address |
| `MQTT_PORT` | 1883 | MQTT broker port |
| `MQTT_TOPIC` | burst_detector/events | MQTT publish topic |
| `ARECORD_DEVICE` | plughw:1,0 | ALSA capture device |

## Edge Deployment

The system is designed for unattended operation on an edge PC with OverlayFS protection against sudden power loss. See [`edge/DEPLOYMENT.md`](edge/DEPLOYMENT.md) for the full deployment procedure.

**Key features:**
- OverlayFS protects on-disk files — runtime writes go to RAM
- Survives hard power cuts without filesystem corruption
- systemd service starts OverlayFS at boot
- Detector runs manually (not auto-started), controlled by operator

## Training

To retrain the classifier on new data:

```bash
pip install -r requirements-train.txt

# Prepare labeled dataset
python3 scripts/prepare_training_data.py

# Train model
python3 scripts/train_v2_model.py
```

## Requirements

- Python 3.8+
- ALSA audio subsystem (Linux)
- USB microphone
- Mosquitto MQTT broker (optional, for publishing)

## License

Proprietary. Internal use only.
