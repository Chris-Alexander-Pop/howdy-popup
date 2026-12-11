#!/usr/bin/env bash
# Install + persist the v4l2loopback device Howdy reads (/dev/video8 = howdy-ir).
set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
	exec sudo "$0" "$@"
fi

pacman -S --needed --noconfirm v4l2loopback-dkms v4l2loopback-utils

cat >/etc/modules-load.d/howdy-ir.conf <<'EOF'
v4l2loopback
EOF

cat >/etc/modprobe.d/howdy-ir.conf <<'EOF'
# Real IR stays owned by howdy-popup; Howdy reads this loopback instead.
options v4l2loopback devices=1 video_nr=8 card_label=howdy-ir exclusive_caps=1
EOF

modprobe -r v4l2loopback 2>/dev/null || true
modprobe v4l2loopback devices=1 video_nr=8 card_label=howdy-ir exclusive_caps=1

# Point Howdy at the loopback (falls back to password if face auth times out).
if command -v howdy >/dev/null 2>&1; then
	howdy set device_path /dev/video8 || true
fi

echo "Loopback ready: $(v4l2-ctl --list-devices 2>/dev/null | rg -A1 'howdy-ir' || ls -l /dev/video8)"
echo "Verify: grep ^device_path /etc/howdy/config.ini"
