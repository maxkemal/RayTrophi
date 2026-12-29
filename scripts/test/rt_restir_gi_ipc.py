"""IPC contract test for ReSTIR GI (R2).

Run from an external terminal while RayTrophi Studio or Player is open:
    python scripts/test/rt_restir_gi_ipc.py
"""
import sys

from rt_ipc import RtIpc, RtIpcError


def expect_error(ipc, method, **params):
    try:
        ipc.call(method, **params)
    except RtIpcError:
        return
    raise AssertionError(f"Expected {method}({params}) to fail")


def main():
    ipc = RtIpc()
    try:
        initial = ipc.call("render.restir_gi_stats", synchronize=False)
        print("initial:", initial)
        assert isinstance(initial, dict)
        for key in (
            "enabled",
            "temporal_m_max",
            "spatial_samples",
            "visibility_ray",
            "available",
            "active",
            "gpu_timing_available",
            "dispatches",
            "resets",
            "temporal_ms",
            "spatial_ms",
            "total_ms",
            "accept_rate",
            "rejected_samples",
            "vram_bytes",
            "reason",
        ):
            assert key in initial, f"missing key: {key}"
        assert initial["enabled"] is False, "ReSTIR GI must default to disabled"

        # Validation checks
        expect_error(ipc, "render.set_restir_gi", unknown_field=1)
        expect_error(ipc, "render.set_restir_gi", temporal_m_max=0)
        expect_error(ipc, "render.set_restir_gi", temporal_m_max=21)
        expect_error(ipc, "render.set_restir_gi", spatial_samples=-1)
        expect_error(ipc, "render.set_restir_gi", spatial_samples=4)
        expect_error(ipc, "render.set_restir_gi", enabled="yes")
        expect_error(ipc, "render.restir_gi_stats", bad=True)

        # Round-trip parameters without forcing enabled when SVGF might be off
        updated = ipc.call(
            "render.set_restir_gi",
            temporal_m_max=16,
            spatial_samples=2,
            visibility_ray=False,
        )
        assert updated["temporal_m_max"] == 16
        assert updated["spatial_samples"] == 2
        assert updated["visibility_ray"] is False

        # Restore defaults
        restored = ipc.call(
            "render.set_restir_gi",
            enabled=False,
            temporal_m_max=initial["temporal_m_max"],
            spatial_samples=initial["spatial_samples"],
            visibility_ray=initial["visibility_ray"],
        )
        assert restored["enabled"] is False
        print("OK: rt_restir_gi_ipc passed")
        return 0
    finally:
        ipc.close()


if __name__ == "__main__":
    sys.exit(main())
