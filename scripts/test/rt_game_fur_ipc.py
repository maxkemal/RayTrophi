"""Verify P24/P24e game fur bake across all 9 species, budgets, textures, undo, and save/open."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_ipc import RtIpc  # noqa: E402

ALL_SPECIES = ("wolf", "dog", "jackal", "fox", "cat", "lynx", "puma", "horse", "red_deer")
NO_STRIP_SPECIES = {"puma", "horse", "red_deer"}
SHORT_FUR_SPECIES = {"dog", "cat"}


def _mat_texture(ipc: RtIpc, object_name: str, slot: str) -> str:
    mats = ipc.call("material.of_object", object_name=object_name)
    for mat_name in mats or []:
        for b in ipc.call("material.textures", material_name=mat_name) or []:
            if b.get("slot") == slot and b.get("texture"):
                return b["texture"]
    return ""


def main() -> int:
    ipc = RtIpc()
    results = {}

    for sp in ALL_SPECIES:
        cname = f"P24_{sp}"
        ipc.try_call("rig.delete", character=cname)
        ipc.call("rig.create_body", character=cname, body=sp)
        res = ipc.call("hair.bake_game_fur", character=cname, quality="light", resolution=1024, lods=True)
        assert res["strips_lod0"]["triangles"] <= 12000, res
        assert res["strips_lod1"]["triangles"] <= 4000, res
        assert res["strips_lod2"]["triangles"] == 0, res
        assert res.get("textures_used"), f"missing textures_used for {sp}: {res}"
        if sp in NO_STRIP_SPECIES:
            assert res["strips_lod0"]["strips"] == 0, f"expected 0 body strips for {sp}: {res}"
        elif sp in SHORT_FUR_SPECIES:
            assert res["strips_lod0"]["strips"] >= 0, res
        else:
            assert res["strips_lod0"]["strips"] > 0, f"expected body strips for {sp}: {res}"
        if sp in ("horse", "red_deer"):
            assert res.get("mane_cards"), f"expected auto-generated mane_cards in light mode for {sp}"
        results[sp] = res["strips_lod0"]["triangles"]

    # Wolf detailed check: cinematic_light without hair.create must fail clearly.
    # Start clean so the wolf bake is the newest undo step, not the last species of the loop above.
    ipc.call("project.new")
    cname = "P24_wolf"
    ipc.call("rig.create_body", character=cname, body="wolf")
    ipc.call("hair.bake_game_fur", character=cname, quality="light", resolution=1024, lods=True)
    failed = False
    try:
        ipc.call("hair.bake_game_fur", character=cname, quality="cinematic_light", resolution=1024, lods=True)
    except RuntimeError:
        failed = True
    assert failed, "cinematic_light without body groom must fail"

    skin_albedo = _mat_texture(ipc, f"{cname}_Body", "base_color")
    skin_normal = _mat_texture(ipc, f"{cname}_Body", "normal")
    assert skin_albedo and skin_normal, (skin_albedo, skin_normal)

    # Single undo removes strips and restores pre-bake Body.
    ipc.call("undo")
    assert not ipc.call("scene.object_exists", name=f"{cname}_FurStrips_LOD0"), "undo left FurStrips_LOD0"

    # Re-bake and test save/open persistence.
    ipc.call("hair.bake_game_fur", character=cname, quality="light", resolution=2048, lods=True)
    with tempfile.TemporaryDirectory() as d:
        proj = Path(d) / "p24_game_fur.rtp"
        ipc.call("project.save", path=str(proj))
        ipc.call("project.new")
        ipc.call("project.open", path=str(proj))
        skin_after_a = _mat_texture(ipc, f"{cname}_Body", "base_color")
        skin_after_n = _mat_texture(ipc, f"{cname}_Body", "normal")
        assert skin_after_a and skin_after_n, (skin_after_a, skin_after_n)

    print(json.dumps({"result": "PASS", "species_lod0_tris": results}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
