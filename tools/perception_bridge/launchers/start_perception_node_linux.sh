#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PARENT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

if [[ -d "$PARENT_DIR/bridge/multisensor" ]]; then
    BRIDGE_DIR="$PARENT_DIR/bridge"
elif [[ -d "$PARENT_DIR/multisensor" ]]; then
    BRIDGE_DIR="$PARENT_DIR"
else
    echo "ERROR: Could not locate multisensor package under $PARENT_DIR" >&2
    exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
    echo "ERROR: python3 not found in PATH. Install Python 3.10+ and requirements_linux_node.txt." >&2
    exit 1
fi

export PYTHONPATH="$BRIDGE_DIR${PYTHONPATH:+:$PYTHONPATH}"

LAN_IP="$(hostname -I 2>/dev/null | awk '{print $1}' || true)"
if [[ -z "$LAN_IP" ]]; then
    LAN_IP="<LAN_IP>"
fi

echo "RayTrophi Linux Perception Node"
echo "Web UI: http://${LAN_IP}:9710"
echo "Privacy: Local LAN only - no recording (memory-only frames)"

exec python3 -m multisensor.cli server --host 0.0.0.0 --control-port 9700 --card-port 9701 --web-port 9710 "$@"
