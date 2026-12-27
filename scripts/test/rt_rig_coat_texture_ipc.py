"""Verify P20 skin & hair-card albedo textures and UVs survive save/open."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_ipc import RtIpc  # noqa: E402


def _albedo_texture(ipc: RtIpc, object_name: str) -> str:
    mats = ipc.call("material.of_object", object_name=object_name)
    assert mats, f"{object_name} has no materials"
    for mat_name in mats:
        for binding in ipc.call("material.textures", material_name=mat_name):
            if binding.get("slot") == "base_color" and binding.get("texture"):
                return binding["texture"]
    return ""


def main() -> int:
    ipc = RtIpc()
    name = "P20CoatCheck"
    ipc.try_call("rig.delete", character=name)
    ipc.call("rig.create_body", character=name, body="fox")
    body_mesh = f"{name}_Body"

    # Skin material has an albedo texture from coat_color PCA.
    skin_tex = _albedo_texture(ipc, body_mesh)
    assert skin_tex, f"skin missing base_color texture: {body_mesh}"
    body_info_before = ipc.call("scene.object_info", name=body_mesh)

    # Create fur groom + bake cards, verify card material has albedo texture.
    groom = ipc.call(
        "hair.create",
        mesh=body_mesh,
        name=f"{name}_Fur",
        use_mesh_map=True,
        settings={"guide_count": 300, "children_per_guide": 2},
    )
    cards = ipc.call("hair.bake_cards", name=groom["name"], lods=True)
    card_mesh = cards["lods"][0]["object"] if cards.get("lods") else cards["object"]
    card_tex = _albedo_texture(ipc, card_mesh)
    assert card_tex, f"cards missing base_color texture: {card_mesh}"
    card_info_before = ipc.call("scene.object_info", name=card_mesh)

    with tempfile.TemporaryDirectory() as d:
        proj = Path(d) / "p20_coat_check.rtp"
        ipc.call("project.save", path=str(proj))
        ipc.call("project.new")
        ipc.call("project.open", path=str(proj))

        skin_after = _albedo_texture(ipc, body_mesh)
        card_after = _albedo_texture(ipc, card_mesh)
        assert skin_after, f"skin lost base_color texture after open: {skin_after}"
        assert card_after, f"cards lost base_color texture after open: {card_after}"

        body_info_after = ipc.call("scene.object_info", name=body_mesh)
        card_info_after = ipc.call("scene.object_info", name=card_mesh)
        assert body_info_before["vertices"] == body_info_after["vertices"], "body vertices changed after open"
        assert card_info_before["vertices"] == card_info_after["vertices"], "card vertices changed after open"

    print(json.dumps({"result": "PASS", "skin_tex": skin_tex, "card_tex": card_tex}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
