"""Live IPC acceptance for Phase 3A presentation tiers.

Run this script from a separate terminal while the target application is open:

    python scripts/test/rt_render_presentation_tiers_ipc.py
    python scripts/test/rt_render_presentation_tiers_ipc.py --player

The test does not launch either application, build anything, or save a scene.
It exercises the shared viewport service and restores the legacy automatic tier
before returning.  Hardware support is intentionally treated as a capability,
not as proof that a requested tier can become the active presentation path:
``hybrid_rayfusion_rt`` and ``full_vulkan_rt`` may fall back to a lower tier.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rt_ipc


TIERS = ("fast_raster", "hybrid_rayfusion_rt", "full_vulkan_rt")
STATUS_FIELDS = (
    "requested_tier",
    "active_tier",
    "hardware_rt",
    "ray_query",
    "fallback_reason",
    "rayfusion_scene_as",
)


def _status(client: rt_ipc.RtIpc, label: str) -> dict:
    value = client.call("viewport.get_presentation_status")
    assert isinstance(value, dict), f"{label}: expected status object, got {value!r}"
    missing = [field for field in STATUS_FIELDS if field not in value]
    assert not missing, f"{label}: missing status fields: {missing}; got {value!r}"
    assert isinstance(value["requested_tier"], str), value
    assert isinstance(value["active_tier"], str), value
    assert isinstance(value["hardware_rt"], bool), value
    assert isinstance(value["ray_query"], bool), value
    assert isinstance(value["fallback_reason"], str), value
    assert isinstance(value["rayfusion_scene_as"], bool), value
    return value


def _set_and_read(client: rt_ipc.RtIpc, tier: str) -> dict:
    result = client.call("viewport.set_presentation_tier", tier=tier)
    assert isinstance(result, dict), f"set {tier}: expected result object, got {result!r}"
    current = _status(client, f"set {tier}")
    assert current["requested_tier"] == tier, (tier, result, current)
    return current


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", action="store_true", help="Target RayTrophiPlayer pipe")
    args = parser.parse_args()

    pipe = rt_ipc.PLAYER_PIPE_NAME if args.player else rt_ipc.PIPE_NAME
    client = rt_ipc.RtIpc(pipe_name=pipe)
    try:
        initial = _status(client, "initial")
        print(
            "[PASS] presentation status fields: "
            f"requested={initial['requested_tier']} active={initial['active_tier']}"
        )

        fast = _set_and_read(client, "fast_raster")
        assert fast["active_tier"] == "fast_raster", fast
        assert fast["rayfusion_scene_as"] is False, fast
        print("[PASS] fast_raster disables RayFusion scene AS")

        hybrid = _set_and_read(client, "hybrid_rayfusion_rt")
        assert hybrid["active_tier"] in TIERS, hybrid
        if hybrid["active_tier"] != "hybrid_rayfusion_rt":
            assert hybrid["fallback_reason"], hybrid
            print(
                "[PASS] hybrid_rayfusion_rt fallback recorded: "
                f"active={hybrid['active_tier']} reason={hybrid['fallback_reason']}"
            )
        else:
            assert hybrid["hardware_rt"] and hybrid["ray_query"], hybrid
            print("[PASS] hybrid_rayfusion_rt active")

        full = _set_and_read(client, "full_vulkan_rt")
        assert full["active_tier"] in TIERS, full
        if full["active_tier"] != "full_vulkan_rt":
            assert full["fallback_reason"], full
            print(
                "[PASS] full_vulkan_rt fallback recorded: "
                f"active={full['active_tier']} reason={full['fallback_reason']}"
            )
        else:
            assert full["hardware_rt"] and full["ray_query"], full
            print("[PASS] full_vulkan_rt active")
        return 0
    finally:
        # Automatic is the documented legacy/restore selection.  Keep this
        # best-effort so the original assertion failure is not masked.
        ok, restored = client.try_call("viewport.set_presentation_tier", tier="automatic")
        if ok:
            final = _status(client, "restore automatic")
            assert final["requested_tier"] == "automatic", final
            print(f"[PASS] restored automatic tier (active={final['active_tier']})")
        else:
            print(f"[WARN] could not restore automatic tier: {restored}", file=sys.stderr)
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
