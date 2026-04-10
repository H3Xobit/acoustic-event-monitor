#!/bin/bash
# OverlayFS protection for the detector directory.
# Mounts a tmpfs-backed overlay so runtime writes (logs, clips, __pycache__)
# go to RAM and the real files on disk are never modified.
# Survives sudden power loss — on reboot, the original disk state is intact.

DIR="/home/kawashima/docker-app/sound_recognition"
OVERLAY="/var/overlay/detector"

case "$1" in
  start)
    mkdir -p "$OVERLAY/upper" "$OVERLAY/work"
    mount -t tmpfs tmpfs "$OVERLAY" -o size=512m,mode=0755
    mkdir -p "$OVERLAY/upper" "$OVERLAY/work"
    mount -t overlay overlay \
      -o lowerdir="$DIR",upperdir="$OVERLAY/upper",workdir="$OVERLAY/work" \
      "$DIR"
    chown -R kawashima:kawashima "$DIR"
    echo "OverlayFS active on $DIR"
    ;;
  stop)
    umount "$DIR" 2>/dev/null
    umount "$OVERLAY" 2>/dev/null
    echo "OverlayFS removed from $DIR"
    ;;
esac
