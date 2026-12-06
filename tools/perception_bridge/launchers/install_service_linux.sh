#!/usr/bin/env bash
set -euo pipefail
SERVICE_NAME="raytrophi-perception"
UNIT_PATH="/etc/systemd/system/${SERVICE_NAME}.service"
PREFIX="/opt/raytrophi-camera"
STATE_DIR="/var/lib/raytrophi-perception"
WEB_PORT="9710"
SERVICE_USER="raytrophi"
UNINSTALL=0
ORIGINAL_ARGS=("$@")
usage() {
    cat <<'EOF'
Usage: install_service_linux.sh [--port <9710>] [--user <user>]
       install_service_linux.sh [--uninstall] [-h|--help]
Installs the RayTrophi Linux camera-node manager as a LAN-only systemd service.
The native venv is kept under the install prefix; calibration/profile state is
kept under /var/lib/raytrophi-perception and survives --uninstall.
EOF
}
while [[ $# -gt 0 ]]; do
    case "$1" in
        --uninstall) UNINSTALL=1; shift ;;
        --port) [[ $# -ge 2 ]] || { echo "ERROR: --port requires a value." >&2; exit 2; }; WEB_PORT="$2"; shift 2 ;;
        --user) [[ $# -ge 2 ]] || { echo "ERROR: --user requires a value." >&2; exit 2; }; SERVICE_USER="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done
if [[ $EUID -ne 0 ]]; then
    command -v sudo >/dev/null 2>&1 || { echo "ERROR: root privileges or sudo are required." >&2; exit 1; }
    exec sudo --preserve-env=SUDO_USER bash "$0" "${ORIGINAL_ARGS[@]}"
fi
if ! [[ "$WEB_PORT" =~ ^[1-9][0-9]{0,4}$ ]] || (( WEB_PORT > 65535 )); then
    echo "ERROR: Invalid port '$WEB_PORT'. Expected 1..65535." >&2; exit 2
fi
if ! command -v systemctl >/dev/null || [[ ! -d /run/systemd/system ]]; then
    echo "ERROR: This camera-node installer requires a running systemd host." >&2
    exit 1
fi
if [[ "$UNINSTALL" -eq 1 ]]; then
    systemctl disable --now "${SERVICE_NAME}.service" >/dev/null 2>&1 || true
    rm -f "$UNIT_PATH"
    systemctl daemon-reload
    echo "Removed ${SERVICE_NAME}.service; runtime at $PREFIX was preserved."
    echo "Calibration/profile state was preserved at $STATE_DIR."
    exit 0
fi
case "$(uname -m)" in
    x86_64|aarch64) ;;
    *) echo "ERROR: Use a 64-bit x86_64 or ARM64 Linux installation." >&2; exit 1 ;;
esac
if ! id "$SERVICE_USER" >/dev/null 2>&1; then
    if [[ "$SERVICE_USER" == "raytrophi" ]]; then
        useradd --system --home-dir "$STATE_DIR" --shell /usr/sbin/nologin "$SERVICE_USER"
    else
        echo "ERROR: System user '$SERVICE_USER' does not exist." >&2
        exit 1
    fi
fi
if [[ "$(id -u "$SERVICE_USER")" == "0" ]]; then
    echo "ERROR: The camera service needs a non-root account." >&2
    exit 2
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BRIDGE_DIR="$PREFIX/bridge"
MODEL_PATH="$PREFIX/models/pose_landmarker.task"
VENV_DIR="$PREFIX/venv"
RIG_PATH="$STATE_DIR/room_rig.v1.json"
CAMERA_PROFILE="$STATE_DIR/camera_profile.v1.json"
[[ -f "$PACKAGE_ROOT/bridge/multisensor/cli.py" ]] || { echo "ERROR: package bridge not found under $PACKAGE_ROOT." >&2; exit 1; }
[[ -f "$PACKAGE_ROOT/models/pose_landmarker.task" ]] || { echo "ERROR: pose model not found under $PACKAGE_ROOT/models." >&2; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo "ERROR: python3 not found. Install Python 3.10+ and python3-venv." >&2; exit 1; }
python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' || {
    echo "ERROR: Python 3.10 or newer is required." >&2; exit 1;
}
if [[ -L "$PREFIX" || -L "$STATE_DIR" || -L "$VENV_DIR" ]]; then
    echo "ERROR: Camera install, state, and virtual environment directories must be local directories." >&2
    exit 1
fi
install -d -o root -g root -m 0755 "$PREFIX"
install -d -o "$SERVICE_USER" -g "$(id -gn "$SERVICE_USER")" -m 0750 "$STATE_DIR"
STAGE="$(mktemp -d "$PREFIX/.install.XXXXXXXX")"
trap 'rm -rf -- "$STAGE"' EXIT
for name in bridge launchers models docs; do
    cp -R -- "$PACKAGE_ROOT/$name" "$STAGE/"
done
if [[ ! -x "$VENV_DIR/bin/python" ]] && ! python3 -m venv "$VENV_DIR"; then
    echo "ERROR: Install python3-venv, then run this installer again." >&2
    exit 1
fi
"$VENV_DIR/bin/python" -m pip install --only-binary=:all: \
    -r "$STAGE/launchers/requirements_linux_node.txt"
if ! PYTHONPATH="$STAGE/bridge" "$VENV_DIR/bin/python" - "$STAGE/models/pose_landmarker.task" <<'PY'
import sys

import cv2
import mediapipe as mp
import numpy as np

from multisensor.backends import MediaPipePoseEstimator

estimator = MediaPipePoseEstimator(sys.argv[1], output_masks=True)
estimator._ensure_landmarker()
with estimator._landmarker as landmarker:
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((256, 256, 3), dtype=np.uint8))
    landmarker.detect(image)
print("camera dependencies and model preflight PASS")
PY
then
    echo "ERROR: Camera model preflight failed. Check the libraries listed in the field guide." >&2
    exit 1
fi
for name in bridge launchers models docs; do
    rm -rf -- "$PREFIX/$name"
    mv -- "$STAGE/$name" "$PREFIX/$name"
done
VIDEO_GROUP=""
if getent group video >/dev/null 2>&1; then VIDEO_GROUP="video"; fi
TMP_UNIT="$STAGE/$SERVICE_NAME.service"
cat > "$TMP_UNIT" <<EOF
[Unit]
Description=RayTrophi Linux Camera Node (LAN-only, no recording)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=${SERVICE_USER}
WorkingDirectory=${PREFIX}
Environment=PYTHONPATH=${BRIDGE_DIR}
Environment=RAYTROPHI_LOCAL_LAN_ONLY=1
Environment=RAYTROPHI_NO_RECORDING=1
ExecStart=${VENV_DIR}/bin/python -m multisensor.cli manager --host 0.0.0.0 --web-port ${WEB_PORT} --model ${MODEL_PATH} --rig ${RIG_PATH} --camera-profile ${CAMERA_PROFILE}
Restart=on-failure
RestartSec=3
NoNewPrivileges=true
PrivateTmp=true
IPAddressDeny=any
IPAddressAllow=localhost
IPAddressAllow=10.0.0.0/8
IPAddressAllow=172.16.0.0/12
IPAddressAllow=192.168.0.0/16
StateDirectory=raytrophi-perception
StateDirectoryMode=0750
UMask=0077
EOF
if [[ -n "$VIDEO_GROUP" ]]; then echo "SupplementaryGroups=$VIDEO_GROUP" >> "$TMP_UNIT"; fi
cat >> "$TMP_UNIT" <<'EOF'

[Install]
WantedBy=multi-user.target
EOF
install -m 0644 "$TMP_UNIT" "$UNIT_PATH"
systemctl daemon-reload
systemctl enable "${SERVICE_NAME}.service"
systemctl restart "${SERVICE_NAME}.service"
LAN_IP="$(hostname -I 2>/dev/null | awk '{print $1}' || true)"
[[ -n "$LAN_IP" ]] || LAN_IP="<LAN_IP>"
echo "RayTrophi Linux Camera Node installed"
echo "  prefix: $PREFIX"
echo "  service: ${SERVICE_NAME}.service"
echo "  user: $SERVICE_USER${VIDEO_GROUP:+ (video access)}"
echo "  web UI: http://${LAN_IP}:${WEB_PORT}"
echo "  profile: $CAMERA_PROFILE (capture waits until a valid saved profile exists)"
echo "  status: systemctl status ${SERVICE_NAME}.service"

