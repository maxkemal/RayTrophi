"""Update only RoadValley FX and guard paint records. Dry run by default."""
import argparse
import json
import tempfile
from pathlib import Path


SCENE = (Path(__file__).resolve().parents[2] / "RayTrophiStudio/assets/scenes/son_sinyal"
         / "Son_Sinyal_Highlands_RoadValley.rtp")
GUARDS = {"swat_guard_outdoor": 10, "swat_guard_indoor": 12}


def patch(raw):
    scene = json.loads(raw)
    game = scene["game_design"]
    edits = []

    def encode(value):
        return json.dumps(value, indent=2).replace("\n", "\r\n      ").encode()

    def change(block):
        edits.append((encode(block), block))
        return block

    for key in ("muzzle_visuals", "sentry_muzzle", "sentry_east_muzzle"):
        preset = change(game["effects"]["son_sinyal." + key])
        player = key == "muzzle_visuals"
        flash, = [a for a in preset["actions"] if a.get("kind") in ("explosion", "flash")]
        flash.update(kind="flash", radius=.22 if player else .31, quality="auto",
                     duration_s=.074 if player else .085, particles=0, light_gain=0)
        burst, = [a for a in preset["actions"] if a["type"] == "sim.emit_burst"]
        burst.update(count=3, size=.009, lifetime_s=.064)

    extra = change(game["impact_paint"]["additional_surfaces"])
    for guard, model in GUARDS.items():
        spec, = [m for m in scene["model_instances"] if m["model_id"] == model]
        slots = sorted({obj["material_id"] for obj in spec["objects"]})
        if slots != ([255, 256] if model == 10 else [259]):
            raise ValueError(f"Review changed model {model} slots {slots}")
        extra[:] = [row for row in extra if row["object"] != guard]
        # Outdoor head is a separate mesh, not another slot on the body.
        # The indoor flat group also includes a skinned clothing mesh (260).
        for slot in ([255] if model == 10 else [259, 260]):
            extra.append(dict(object=guard, material_id=slot, resolution=512, profile="wet"))
        fire, = [r for r in game["rules_v2"] if r["id"] == guard + "-fire-vfx"]
        actions = change(fire)["actions"]
        burst, = [a for a in actions if a["type"] == "sim.emit_burst"]
        burst.update(count=3, size=.012, lifetime_s=.07)
        if not any(a.get("kind") == "flash" for a in actions):
            actions.append(dict(type="vfx.spawn", kind="flash", position="$position",
                                radius=.29, duration_s=.08, seed=920 + model))
            actions.append(dict(type="vfx.spawn", kind="smoke", position="$position",
                                radius=.16, duration_s=.31, delay_s=.04, quality="low",
                                wind=[.04, .31, .02], seed=930 + model))
        hit, = [r for r in game["rules_v2"] if r["id"] == guard + "-hit"]
        stamp, = [a for a in change(hit)["actions"] if a["type"] == "paint.impact"]
        stamp.pop("material_id", None)
        stamp.update(color=[.72, .018, .024], radius=.135, amount=1.0)

    if len(extra) + len(game["impact_paint"]["surfaces"]) > 40:
        raise ValueError("Impact page limit exceeded")
    for before, block in edits:
        if raw.count(before) != 1:
            raise ValueError("Unexpected or ambiguous scene formatting")
        raw = raw.replace(before, encode(block), 1)
    if json.loads(raw) != scene:
        raise ValueError("Unexpected scene changes")
    return raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    original = SCENE.read_bytes()
    updated = patch(original)
    if updated == original:
        print("RoadValley already current")
    elif args.write:
        with tempfile.NamedTemporaryFile(dir=SCENE.parent, delete=False) as tmp:
            tmp.write(updated)
        staged = Path(tmp.name)
        try:
            if staged.read_bytes() != updated or SCENE.read_bytes() != original:
                raise RuntimeError("Staging mismatch or concurrent scene edit")
            staged.replace(SCENE)
        finally:
            staged.unlink(missing_ok=True)
        print("Updated RoadValley guard FX")
    else:
        print("RoadValley guard FX changes ready")
