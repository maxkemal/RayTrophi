"""Live IPC acceptance for automatic render settings on Player Fast Raster.

Run with Player open on a scene:
    python scripts/test/rt_player_smart_render_ipc.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_ipc import PLAYER_PIPE_NAME, RtIpc  # noqa: E402

KEYS = ("upscale", "upscale_quality", "denoiser")


def operator(ipc: RtIpc, operation: str, config: dict | None = None) -> dict:
    return ipc.call("player.operator", operation=operation, config=config or {})


def main() -> int:
    ipc = RtIpc(PLAYER_PIPE_NAME)
    saved = operator(ipc, "render.status").get("saved", {})
    try:
        operator(ipc, "render.configure", {key: "auto" for key in KEYS})
        render = operator(ipc, "render.status")
        presentation = ipc.call("viewport.get_presentation_status")
        assert presentation["requested_tier"] == presentation["active_tier"] == "fast_raster"
        assert not presentation["direct_rt_presenting"] and not presentation["rayfusion_scene_as"]
        smart = render["smart"]
        assert smart["active_tier"] == "fast_raster", smart
        assert smart["upscale"] == smart["denoiser"] == "off", smart
        assert not render["fsr_active"], render
        print("[PASS] Player Fast Raster automatic policy keeps FSR and SVGF off")
        return 0
    finally:
        try:
            operator(ipc, "render.configure", {key: saved.get(key, "auto") for key in KEYS})
        finally:
            ipc.close()


if __name__ == "__main__":
    raise SystemExit(main())
