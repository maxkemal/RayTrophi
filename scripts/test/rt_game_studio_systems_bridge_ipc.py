"""Live IPC acceptance test for Game Engine v2 Phase 2.3 + 2.4:
Studio system bridges (SurfaceQuery, GameSimBridge, physics.impulse, light.set,
hazard events), RuntimeQualityTier (game.runtime_tier), and stylize_post.spv.

Usage:
  python scripts/test/rt_game_studio_systems_bridge_ipc.py
  python scripts/test/rt_game_studio_systems_bridge_ipc.py --player
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rt_ipc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", action="store_true", help="Target RayTrophiPlayer pipe")
    args = parser.parse_args()

    pipe = rt_ipc.PLAYER_PIPE_NAME if args.player else rt_ipc.PIPE_NAME
    client = rt_ipc.RtIpc(pipe_name=pipe)

    try:
        # 1. Verify Phase 2.3 actions & hazard events registered in game.core.
        modules = client.call("game.modules")
        action_types = {a["type"] for a in modules.get("actions", [])}
        event_types = {e["type"] for e in modules.get("events", [])}
        assert "physics.impulse" in action_types, "missing physics.impulse action"
        assert "light.set" in action_types, "missing light.set action"
        for ev in ("hazard.fire", "fluid.submerged", "structure.melted", "anim.footstep"):
            assert ev in event_types, f"missing event type: {ev}"
        print("[PASS] game.modules Phase 2.3 actions & events registered")

        # 2. SurfaceQuery (terrain/fluid surface sampling).
        surf = client.call("game.surface_query", x=0.0, z=0.0)
        for key in ("valid", "height", "material_tag", "friction_multiplier",
                    "wetness", "ice", "snow_depth", "flow"):
            assert key in surf, f"missing key in surface_query response: {key}"
        print(f"[PASS] game.surface_query: material={surf['material_tag']}, friction={surf['friction_multiplier']}, valid={surf['valid']}")

        # 3. RuntimeQualityTier read + round-trip override + restore.
        tier0 = client.call("game.runtime_tier")
        orig_tier = tier0["tier"]
        assert orig_tier in ("mobile_low_power", "desktop_balanced", "desktop_high")

        tier_hi = client.call("game.runtime_tier", tier="desktop_high")
        assert tier_hi["tier"] == "desktop_high" and tier_hi["rt_shadow_default"] is True

        tier_lo = client.call("game.runtime_tier", tier="mobile_low_power")
        assert tier_lo["tier"] == "mobile_low_power" and tier_lo["shadow_atlas_size"] == 2048

        client.call("game.runtime_tier", tier=orig_tier)
        print(f"[PASS] game.runtime_tier round-trip (restored '{orig_tier}')")

        # 4. Verify stylize_post.spv artifact exists in repo shader directory.
        repo_root = Path(__file__).resolve().parents[2]
        spv = repo_root / "RayTrophiStudio" / "source" / "shaders" / "stylize_post.spv"
        assert spv.is_file() and spv.stat().st_size > 128, f"missing or invalid {spv}"
        print(f"[PASS] stylize_post.spv present ({spv.stat().st_size} bytes)")

        print("ALL PHASE 2.3 + 2.4 CHECKS PASSED")
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
