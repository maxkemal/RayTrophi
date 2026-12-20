"""Live IPC acceptance for Phase 3A presentation tiers.

Run this script from a separate terminal while the target application is open:

    python scripts/test/rt_render_presentation_tiers_ipc.py
    python scripts/test/rt_render_presentation_tiers_ipc.py --player
    python scripts/test/rt_render_presentation_tiers_ipc.py --player --handoff

Studio exercises tier selection and reports hardware fallbacks.
Player verifies Fast Raster at entry, permits transient advanced RT requests through
both presentation setters (with hardware fallback), and restores Fast Raster before
returning. Neither setter's RT selection is a persisted startup preference.
"""

from __future__ import annotations

import argparse
import sys
import time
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


def _verify_player(client: rt_ipc.RtIpc) -> None:
    def check_raster(label: str) -> None:
        status = _status(client, label)
        assert status["requested_tier"] == status["active_tier"] == "fast_raster", status
        assert not status["direct_rt_presenting"] and not status["rayfusion_scene_as"], status

    check_raster("startup")
    _set_and_read(client, "fast_raster")

    # These are explicit, transient testing paths. A device without the required
    # Vulkan capabilities may report a fallback tier, but each request must be
    # accepted and the fallback must explain why it was needed.
    for tier in ("hybrid_rayfusion_rt", "full_vulkan_rt"):
        status = _set_and_read(client, tier)
        assert status["active_tier"] in TIERS, (tier, status)
        if status["active_tier"] != tier:
            assert status["fallback_reason"], (tier, status)
            print(
                f"[PASS] Player {tier} transient fallback recorded: "
                f"active={status['active_tier']} reason={status['fallback_reason']}"
            )
        else:
            print(f"[PASS] Player {tier} transient request active")

        configured = client.call(
            "player.operator", operation="render.configure",
            config={"presentation_tier": tier},
        )
        assert isinstance(configured, dict), (tier, configured)
        assert "presentation_tier" not in configured["saved"], configured["saved"]
        configured_status = _status(client, f"operator configure {tier}")
        assert configured_status["requested_tier"] == tier, (tier, configured_status)
        if configured_status["active_tier"] != tier:
            assert configured_status["fallback_reason"], (tier, configured_status)

    restored = _set_and_read(client, "fast_raster")
    assert restored["active_tier"] == "fast_raster", restored
    assert not restored["direct_rt_presenting"] and not restored["rayfusion_scene_as"], restored
    print("[PASS] Player restored to Fast Raster after transient RT testing")


def verify_player_handoff(client, timeout=90):
    """RoadValley on Windows. Require real frames before and after each transition."""
    def wait_for(tier):
        deadline = time.monotonic() + timeout
        while True:
            status = _status(client, tier)
            if tier == "full_vulkan_rt":
                if status["direct_rt_presenting"] and status["direct_rt_frames"] > start:
                    return
            else:
                shadow = client.call("viewport.rt_shadow")
                scene = client.call("rayfusion.scene_as")
                if (status["active_tier"] == tier and not status["direct_rt_presenting"]
                        and status["rayfusion_scene_as"] and scene["ready"]
                        and not scene["yielded"] and shadow["ready"] and shadow["rays"] > 0):
                    return
                status.update(reason=scene["inactive_reason"], shadow=shadow)
            if time.monotonic() >= deadline:
                raise AssertionError(status)
            time.sleep(.2)

    initial = _status(client, "initial")
    assert initial["hardware_rt"] and initial["ray_query"], initial
    assert Path(client.call("project.path")).name.lower() == "roadvalley.rtp"
    hybrid = "hybrid_rayfusion_rt"
    full = "full_vulkan_rt"
    original = None
    try:
        _set_and_read(client, hybrid)
        original = client.call("viewport.rt_shadow")["enabled"]
        client.call("viewport.set_rt_shadow", enabled=True)
        wait_for(hybrid)
        for via_fast in (False, True):
            start = _status(client, "before full")["direct_rt_frames"]
            _set_and_read(client, full)
            wait_for(full)
            if via_fast:
                _set_and_read(client, "fast_raster")
                time.sleep(.5)
            _set_and_read(client, hybrid)
            wait_for(hybrid)
            print("PASS Full RT to Hybrid, via Fast Raster =", via_fast)
    finally:
        try:
            if original is not None:
                _set_and_read(client, hybrid)
                client.call("viewport.set_rt_shadow", enabled=original)
        finally:
            _set_and_read(client, initial["requested_tier"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", action="store_true", help="Target RayTrophiPlayer pipe")
    parser.add_argument("--handoff", action="store_true",
                        help="Exercise live RoadValley Full RT to Hybrid on Windows Player")
    args = parser.parse_args()
    if args.handoff and not args.player:
        parser.error("--handoff requires --player")

    pipe = rt_ipc.PLAYER_PIPE_NAME if args.player else rt_ipc.PIPE_NAME
    client = rt_ipc.RtIpc(pipe_name=pipe)
    if args.handoff:
        try:
            verify_player_handoff(client)
            return 0
        finally:
            client.close()
    if args.player:
        try:
            _verify_player(client)
            return 0
        finally:
            client.try_call("viewport.set_presentation_tier", tier="fast_raster")
            client.close()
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
