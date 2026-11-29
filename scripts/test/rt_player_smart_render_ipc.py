"""Live IPC acceptance for the Player's device-aware FSR/SVGF choice.

Run externally with RayTrophi Player open on any scene (hardware RT needed for
the full-RT half; otherwise that half prints SKIP)::

    python scripts/test/rt_player_smart_render_ipc.py

The probe drives the operator settings (player.operator render.configure), so
it touches player_operator.json; it restores the saved upscale / quality /
denoiser / presentation_tier values before returning.  It asserts the RESOLVED
choice and the ENGINE state separately: a resolved "fsr" with fsr_active false
is reported, never counted as success.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_ipc import PLAYER_PIPE_NAME, RtIpc  # noqa: E402

KEYS = ("upscale", "upscale_quality", "denoiser", "presentation_tier")


def operator(ipc: RtIpc, operation: str, config: dict | None = None) -> dict:
    return ipc.call("player.operator", operation=operation, config=config or {})


def settle(ipc: RtIpc, predicate, timeout: float = 6.0) -> tuple[dict, dict]:
    """Poll render.status + presentation status until predicate holds."""
    deadline = time.monotonic() + timeout
    while True:
        render = operator(ipc, "render.status")
        presentation = ipc.call("viewport.get_presentation_status")
        if predicate(render, presentation) or time.monotonic() > deadline:
            return render, presentation
        ipc.call("camera.orbit", yaw=0.5, pitch=0.0)
        ipc.call("camera.orbit", yaw=-0.5, pitch=0.0)
        time.sleep(0.2)


def main() -> int:
    ipc = RtIpc(PLAYER_PIPE_NAME)
    saved = operator(ipc, "render.status").get("saved", {})
    original = {key: saved[key] for key in KEYS if key in saved}
    try:
        operator(ipc, "render.configure",
                 {"upscale": "auto", "upscale_quality": "auto", "denoiser": "auto"})

        # Hybrid raster: SVGF never applies; FSR only at >=1400 px or desktop_high.
        operator(ipc, "render.configure", {"presentation_tier": "hybrid_rayfusion_rt"})
        render, presentation = settle(
            ipc, lambda r, p: r.get("smart", {}).get("active_tier") == p.get("active_tier"))
        smart = render["smart"]
        assert smart["denoiser"] == "off", smart
        high = smart["display_h"] >= 1400 or smart["device_tier"] == "desktop_high"
        assert smart["upscale"] == ("fsr" if high else "off"), smart
        print(f"[PASS] hybrid auto: upscale={smart['upscale']} denoiser=off "
              f"({smart['display_h']} px, {smart['device_tier']}) - {smart['reason']}")

        # Native AA is an explicit FSR mode at full resolution, not FSR off.
        operator(ipc, "render.configure", {"upscale": "fsr", "upscale_quality": "native_aa"})
        render, _ = settle(
            ipc,
            lambda r, p: r.get("fsr_active") and
            abs(float(ipc.call("render.upscale_stats", synchronize=False)
                   .get("effective_scale", 0.0)) - 1.0) <= 0.01,
        )
        native_stats = ipc.call("render.upscale_stats", synchronize=False)
        assert render["smart"]["upscale"] == "fsr" and not render["smart"]["upscale_auto"], render
        assert render["fsr_active"], ("explicit fsr resolved but engine inactive", render)
        assert render["smart"]["upscale_quality"] == "native_aa", render
        assert abs(float(native_stats["effective_scale"]) - 1.0) <= 0.01, native_stats
        print("[PASS] explicit native AA: FSR is active at full resolution (scale=1.000)")

        # Switch back to a reduced render extent so the same session proves the
        # native path did not strand FSR at scale 1.0.
        operator(ipc, "render.configure", {"upscale": "fsr", "upscale_quality": "balanced"})
        render, _ = settle(
            ipc,
            lambda r, p: r.get("fsr_active") and
            float(ipc.call("render.upscale_stats", synchronize=False)
                  .get("effective_scale", 1.0)) < 0.99,
        )
        reduced_stats = ipc.call("render.upscale_stats", synchronize=False)
        assert render["fsr_active"], ("reduced fsr became inactive", render)
        assert float(reduced_stats["effective_scale"]) < 0.99, reduced_stats
        print(f"[PASS] reduced FSR restored: scale={reduced_stats['effective_scale']:.3f}")
        operator(ipc, "render.configure", {"upscale": "auto", "upscale_quality": "auto"})

        # Full RT: auto turns SVGF and FSR on (desktop).
        operator(ipc, "render.configure", {"presentation_tier": "full_vulkan_rt"})
        render, presentation = settle(
            ipc, lambda r, p: p.get("direct_rt_svgf") and p.get("direct_rt_fsr"), timeout=10.0)
        if presentation.get("active_tier") != "full_vulkan_rt":
            print(f"SKIP full RT: fell back ({presentation.get('fallback_reason')})")
        elif render["smart"]["device_tier"] == "mobile_low_power":
            assert render["smart"]["upscale"] == "off" and render["smart"]["denoiser"] == "off"
            print("[PASS] low-power device keeps FSR/SVGF off under full RT")
        else:
            smart = render["smart"]
            assert smart["upscale"] == "fsr" and smart["denoiser"] == "svgf", smart
            assert presentation.get("direct_rt_svgf"), ("SVGF resolved but not running", presentation)
            assert presentation.get("direct_rt_fsr"), ("FSR resolved but not running", presentation)
            print(f"[PASS] full RT auto: FSR {smart['upscale_quality']} + SVGF running")

            # Direct RT has no raster extent field; use the shared FSR stats to
            # prove native AA is active at 1.0 while direct_rt_fsr is publishing.
            operator(ipc, "render.configure",
                     {"upscale": "fsr", "upscale_quality": "native_aa"})
            render, presentation = settle(
                ipc,
                lambda r, p: p.get("direct_rt_fsr") and r.get("fsr_active") and
                abs(float(ipc.call("render.upscale_stats", synchronize=False)
                       .get("effective_scale", 0.0)) - 1.0) <= 0.01,
                timeout=10.0,
            )
            direct_native_stats = ipc.call("render.upscale_stats", synchronize=False)
            assert presentation.get("direct_rt_fsr"), presentation
            assert render.get("fsr_active"), render
            assert (abs(float(direct_native_stats.get("effective_scale", 0.0)) - 1.0) <=
                    0.01), direct_native_stats
            print("[PASS] direct RT native AA: FSR is active at full resolution (scale=1.000)")
        print("PASS: Player smart render acceptance")
        return 0
    finally:
        restore = {key: original.get(key, "auto") for key in KEYS if key != "presentation_tier"}
        restore["presentation_tier"] = original.get("presentation_tier", "automatic")
        try:
            operator(ipc, "render.configure", restore)
        except Exception as exc:  # noqa: BLE001 - restoration must not mask the result
            print(f"[WARN] could not restore operator render settings: {exc}")
        ipc.close()


if __name__ == "__main__":
    raise SystemExit(main())
