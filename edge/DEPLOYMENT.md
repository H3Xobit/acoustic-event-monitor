# Edge PC Deployment Guide

Deployment procedure for the acoustic event monitor on the factory edge PC.

## Prerequisites

| Item | Value |
|------|-------|
| OS | Ubuntu 20.04 LTS |
| Audio | USB Microphone (ALSA `plughw:1,0`) |
| Network | Static IP on local subnet |
| MQTT | Mosquitto broker on localhost:1883 |

## 1. Install Dependencies

```bash
sudo apt update
sudo apt install -y python3 python3-pip mosquitto alsa-utils
pip3 install -r requirements.txt
```

## 2. Deploy Detector Files

```bash
mkdir -p ~/docker-app/sound_recognition/{logs,audio_clips}
cp detector/burst_detector_v2.py ~/docker-app/sound_recognition/
cp -r models/ ~/docker-app/sound_recognition/
```

## 3. Set Up OverlayFS Protection

Copy the scripts and enable the service:

```bash
sudo cp edge/protect-detector.sh /usr/local/bin/
sudo chmod 755 /usr/local/bin/protect-detector.sh

sudo cp edge/protect-detector.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable protect-detector.service
sudo systemctl start protect-detector.service
```

Verify:

```bash
mount | grep overlay
# Should show: overlay on /home/.../sound_recognition type overlay (...)
```

## 4. Updating Files Under OverlayFS

To modify files on the real disk:

```bash
# Stop overlay (exposes real disk)
sudo systemctl stop protect-detector.service

# Make changes
cp new_burst_detector_v2.py ~/docker-app/sound_recognition/

# Restart overlay
sudo systemctl restart protect-detector.service
```

## 5. Running the Detector

```bash
cd ~/docker-app/sound_recognition
python3 burst_detector_v2.py --mic --viz
```

## 6. Verification Checklist

```bash
# OverlayFS active
mount | grep overlay

# MQTT broker running
systemctl is-active mosquitto

# Audio device available
arecord -l | grep USB

# Detector starts clean
timeout 5 python3 burst_detector_v2.py --mic 2>&1 | head -3
```
