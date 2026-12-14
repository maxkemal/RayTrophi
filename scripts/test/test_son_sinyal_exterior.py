"""Offline acceptance checks for the generated Son Sinyal exterior scene.

The exterior is an additive scene export.  This test deliberately compares the
RTP8 flat sidecar and texture payload with the local interior scene, then
validates the terrain files in ``exterior/``.  It never launches Studio.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCENE_DIR = ROOT / "RayTrophiStudio" / "assets" / "scenes" / "son_sinyal"
SOURCE = SCENE_DIR / "Son_Sinyal.rtp"
DEFAULT_SCENE = SCENE_DIR / "Son_Sinyal_Exterior.rtp"
sys.path.insert(0, str(SCENE_DIR))
from assemble_east_wing import read_groups  # noqa: E402


def fail(message: str) -> None:
    raise AssertionError(message)


def load_scene(path: Path):
    root = json.loads(path.read_text(encoding="utf-8"))
    blob = Path(str(path) + ".bin").read_bytes()
    shared = json.loads(Path(str(path) + ".shared").read_text(encoding="utf-8"))
    transforms, _, groups, end = read_groups(blob)
    if len(blob) <= end:
        fail(f"{path.name}: RTP8 sidecar has no texture payload")
    matrices = np.frombuffer(blob, dtype="<f4", count=25 * transforms, offset=12)
    matrices = matrices.reshape(transforms, 25)[:, :16].reshape(transforms, 4, 4)
    return root, shared, blob, matrices, groups


def check_interior_unchanged(source, exterior) -> None:
    _, source_shared, source_blob, source_matrices, source_groups = source
    _, ext_shared, ext_blob, ext_matrices, ext_groups = exterior
    # A robot has several groups with the same name. Check every record, in order.
    if len(ext_groups) <= len(source_groups):
        fail("exterior has no new geometry")
    for (name, src), (label, dst) in zip(source_groups, ext_groups):
        if name != label or source_blob[src[0]:src[1]] != ext_blob[dst[0]:dst[1]]:
            fail(f"changed interior flat group {name}")
    if not np.array_equal(source_matrices, ext_matrices[:len(source_matrices)]):
        fail("interior transforms changed")
    for name, (_, _, _, vertices, indices, a, j) in ext_groups[len(source_groups):]:
        p = np.frombuffer(ext_blob, "<f4", vertices*3, a)
        ix = np.frombuffer(ext_blob, "<u4", indices, j)
        if not name.startswith("ss_ext_") or not np.isfinite(p).all() or ix.max() >= vertices:
            fail(f"invalid exterior geometry {name}")
    # Appending meshes moves the start of the texture payload. Compare by ID.
    lookup = {tex["id"]: tex for tex in ext_shared["textures"]}
    for tex in source_shared["textures"]:
        other = lookup[tex["id"]]
        if {k:v for k,v in tex.items() if k!="offset"} != {k:v for k,v in other.items() if k!="offset"}:
            fail(f"changed texture metadata {tex['id']}")
        if "offset" in tex:
            i, j, n = tex["offset"], other["offset"], tex["size"]
            if source_blob[i:i+n] != ext_blob[j:j+n]:
                fail(f"changed texture payload {tex['id']}")


def check_game_rules(source_root, exterior_root) -> None:
    source_rules = source_root.get("game_design", {}).get("rules_v2", [])
    exterior_rules = exterior_root.get("game_design", {}).get("rules_v2", [])
    if len(source_rules) != 239:
        fail(f"expected 239 source rules, got {len(source_rules)}")
    if len(exterior_rules) != 244:
        fail(f"expected 239 main rules plus 5 verge rules, got {len(exterior_rules)}")
    source_ids = [rule.get("id") for rule in source_rules]
    exterior_ids = [rule.get("id") for rule in exterior_rules]
    if exterior_rules[:239] != source_rules or exterior_ids[:239] != source_ids:
        fail("exterior changed the interior game rule sequence")
    if len(exterior_ids) != len(set(exterior_ids)) or not all(exterior_ids):
        fail("game rule ids must be unique and non-empty")
    verge = exterior_rules[239:]
    if len(verge) != 5 or not all(r.get("id", "").startswith("ss-verge-") for r in verge):
        fail("the five verge rules must use the ss-verge- id prefix")
    zone = "ss_verge_outside"
    zones = exterior_root["game_design"]["game_session"]["zones"]
    assert any(z["name"] == zone and z["source"] == "player" for z in zones)
    assert verge[0]["when"] == dict(type="event", event="zone.enter", target=zone)
    hidden = {a["light"] for a in verge[0]["actions"]
              if a["type"] == "light.set" and a["visible"] is False}
    assert hidden == {l["name"] for l in exterior_root["lights"]
                      if l["type"] == 0 and l.get("cast_shadows")}
    assert len(hidden) == 4
    for rule in verge[1:]:
        action, = rule["actions"]
        assert action["type"] == "light.set" and action["visible"] is True
        hidden.remove(action["light"])
        lens = action["light"].split("_")[-2]
        assert rule["when"] == dict(type="all", conditions=[
            dict(type="event", event="zone.exit", target=zone),
            dict(type="var", scope="scene", name=f"ss_lens_{lens}.broken", op="==", value=False)])
    assert not hidden


def check_terrain(root: dict, scene: Path) -> None:
    terrains = root["terrain_system"]["terrains"]
    if isinstance(terrains, dict):
        terrains = terrains.get("terrains", [])
    if not terrains:
        fail("exterior scene has no native terrain record")
    terrain_dir = scene.parent / "exterior"
    if not terrain_dir.is_dir():
        fail("missing exterior/ terrain directory")
    found_height = False
    found_splat = False
    for terrain in terrains:
        hm = terrain.get("heightmap", {})
        if hm.get("scale_xz") != 512.0:
            continue
        found_height = True
        binary = scene.parent / hm.get("binary_file", "")
        if not binary.is_file():
            fail(f"missing terrain .rthm: {binary}")
        data = binary.read_bytes()
        if len(data) < 16 or data[:4] != b"RTHM":
            fail(f"invalid terrain binary header: {binary}")
        version, width, height = struct.unpack_from("<III", data, 4)
        if version != 1 or width == 0 or height == 0 or len(data) != 16 + 4 * width * height:
            fail(f"invalid .rthm dimensions/payload: {binary}")
        values = np.frombuffer(data, dtype="<f4", offset=16)
        if not np.isfinite(values).all() or values.min() < 0.0 or values.max() > 1.0:
            fail(f"terrain heights are not normalized finite floats: {binary}")
        splat_name = terrain.get("splatmap_file")
        if not splat_name:
            fail("512m terrain has no splatmap_file")
        splat = scene.parent / splat_name
        if not splat.is_file():
            fail(f"missing terrain splat map: {splat}")
        try:
            from PIL import Image
            pixels = np.asarray(Image.open(splat).convert("RGBA"), dtype=np.uint16)
        except ImportError as exc:
            fail(f"Pillow is required for splat validation: {exc}")
        if pixels.ndim != 3 or pixels.shape[2] != 4 or not np.all(pixels.sum(axis=2) == 255):
            fail(f"terrain splat RGBA weights do not sum to 255: {splat}")
        if terrain.get("splatmap_width") != pixels.shape[1] or terrain.get("splatmap_height") != pixels.shape[0]:
            fail(f"splat metadata does not match image dimensions: {splat}")
        if data != (scene.parent/hm["source_binary_file"]).read_bytes():
            fail("authored source differs from the unmodified terrain")
        assert width == height == 512
        x0, y0, z0 = terrain["transform"]["position"]
        grid = values.reshape(height, width)*hm["scale_y"]+y0
        step = 512/(width-1)
        x, z = np.meshgrid(x0+np.arange(width)*step, z0+np.arange(height)*step)
        base = (x >= -3) & (x <= 40) & (z >= -23) & (z <= 8)
        assert grid[base].max() < -.1
        road_z = z[:,0]
        t = np.maximum(road_z-44, 0)
        f = np.clip(t/60, 0, 1)
        road_x = 32-16*(1-np.cos(t/32))+4*np.sin(t/13)*f*f*(3-2*f)
        col = np.rint((road_x-x0)/step).astype(int)
        rows = np.flatnonzero(road_z > 14)
        profile = grid[rows, col[rows]]
        grade = np.abs(np.diff(profile)/step).max()
        assert grade < .08 and pixels[::-1][rows, col[rows], 3].min() > 225
        mask = np.asarray(Image.open(terrain_dir/"relay_grass.png"))[::-1]
        plants = root["instances"][0]
        for px, py, pz, *rest in plants["instances"]:
            i, j = round((px-x0)/step), round((pz-z0)/step)
            assert mask[j,i] and abs(py-grid[j,i]) < .025
            assert 0 <= rest[-1] < len(plants["sources"])
        wild, = [g for g in root["instances"] if g["name"] == "ss_ext_wild_grass"]
        for px, py, pz, *_ in wild["instances"]:
            u, v = (px-x0)/step, (pz-z0)/step
            i, j = int(u), int(v)
            assert 0 <= i < width-1 and 0 <= j < height-1
            ground = np.array([1-v+j, v-j]) @ grid[j:j+2, i:i+2] @ [1-u+i, u-i]
            assert abs(py-ground+.015) < .001
            assert np.hypot(max(abs(px-26)-17, 0), max(abs(pz-14)-8, 0)) >= 1.849
        print(f"Road grade {grade:.2%}, {len(plants['instances'])} plants, "
              f"{len(wild['instances'])} supported grass patches")
        found_splat = True
    if not found_height:
        fail("no terrain heightmap with scale_xz=512.0")
    if not found_splat:
        fail("no terrain splatmap paired with the 512m heightmap")


def check_sun(light, sky):
    e, a = np.radians([sky["sun_elevation"], sky["sun_azimuth"]])
    expected = [-np.cos(e)*np.sin(a), -np.sin(e), -np.cos(e)*np.cos(a)]
    assert light["name"] == "Sun" and light["cast_shadows"]
    assert np.allclose(light["direction"], expected, atol=1e-5)
    assert np.isclose(light["intensity"], sky.get("direct_intensity", sky["sun_intensity"]))
    if "sun_size" in sky:
        assert np.isclose(light["radius"], np.tan(np.radians(sky["sun_size"])/2))
        assert np.isclose(np.linalg.norm(light["color"]), 1.)


def check_player(path: Path):
    """Read-only probe of an already running Player with the exterior loaded."""
    import time
    from rt_ipc import PLAYER_PIPE_NAME, RtIpc
    ipc = RtIpc(pipe_name=PLAYER_PIPE_NAME)
    try:
        assert Path(ipc.call("project.path")).resolve() == path
        root = json.loads(path.read_bytes())
        sun, = [l for l in ipc.call("lights.list") if l["type"] == "directional"]
        light = ipc.call("lights.get", index=sun["index"])
        assert light["visible"] and sun["index"] < 32
        sky = ipc.call("player.operator", operation="atmosphere.status", config={})
        if not sky["cycle"]:
            check_sun(light, sky)
        settings = root["world"]["atmosphere"]["clouds"]
        clouds = ipc.call("world.get_clouds")
        assert clouds.get("shelter_material_id") == settings["shelter_material_id"], (
            "Player does not have the baked shelter binding. Check the build and scene revision."
        )
        deadline = time.monotonic() + 18
        while True:
            wind = ipc.call("audio.source_runtime", id="audio_source_26")
            rain = ipc.call("audio.source_runtime", id="audio_source_27")
            assert wind["driver"] == "wind" and rain["driver"] == "rain"
            if (.053 < wind["effective_gain"] < .068 and .095 < rain["effective_gain"] < .115):
                break
            assert time.monotonic() < deadline, (wind, rain)
            time.sleep(.5)
        print("Player weather gains", wind["effective_gain"], rain["effective_gain"])
    finally:
        ipc.close()


def main(path: Path) -> None:
    source = load_scene(SOURCE)
    exterior = load_scene(path)
    check_interior_unchanged(source, exterior)
    check_game_rules(source[0], exterior[0])
    check_terrain(exterior[0], path)
    root, shared = exterior[:2]
    sun, = [l for l in root["lights"] if l["type"] == 1]
    assert root["lights"].index(sun) < 32
    check_sun(sun, root["world"]["nishita"])
    for group in root["instances"]:
        assert group["wind"]["enabled"] and group["wind"]["inherit_atmosphere"]
    wild = next((g for g in root["instances"] if g["name"] == "ss_ext_wild_grass"), None)
    if wild is None or len(wild["instances"]) <= 800:
        fail("ss_ext_wild_grass must contain more than 800 instances")
    if not wild["wind"].get("use_source_profiles"):
        fail("wild grass must use native source wind profiles")
    if any(not 0 <= p[-1] < len(wild["sources"]) for p in wild["instances"]):
        fail("wild grass contains an invalid source index")
    for x, _y, z, *_ in wild["instances"]:
        if z > 12:
            t = max(z - 44, 0.0)
            f = np.clip(t / 60.0, 0.0, 1.0)
            road_x = (32 - 16 * (1 - np.cos(t / 32.0))
                      + 4 * np.sin(t / 13.0) * f * f * (3 - 2 * f))
            if abs(x - road_x) < 4.1:
                fail("wild grass violates the road gap")
    names = {name for name, _ in exterior[4]}
    assert "ss_ext_plant_3" not in names
    assert all(g["name"] != "ss_ext_firs" for g in root["instances"])
    assert all(src["name"] in names for g in root["instances"] for src in g["sources"])
    textures = {t["original_name"]: t for t in shared["textures"] if "original_name" in t}
    mats = shared["materials"]["materials"]
    grass = next((m for m in mats if m.get("name") == "R07 / Wild Grass"), None)
    if grass is None or not grass.get("alpha_cutout"):
        fail("missing alpha-cutout R07 / Wild Grass material")
    if grass["albedoProperty"]["texture"] != grass["opacityProperty"]["texture"]:
        fail("wild grass albedo and opacity textures must match")
    grass_tex = textures[grass["albedoProperty"]["texture"]]
    assert grass_tex["mode"] == "embed"
    if grass_tex["width"] != 2048 or grass_tex["height"] != 2048:
        fail("wild grass albedo must be an embedded 2048 texture")
    audio = root["audio"]
    assets = {a["id"]: a for a in audio["assets"]}
    weather = [e["asset_id"] for e in audio["emitters"] if e["loop"] and e["gain"] > 0]
    assert len(weather) == 2
    loops = {e["reaction"]["driver"]: e for e in audio["emitters"] if e["asset_id"] in weather}
    assert set(loops) == {"wind", "rain"}
    for driver, e in loops.items():
        reaction = e["reaction"]
        assert reaction["gain_min"] == 0 and reaction["response_seconds"] > 0
        assert not reaction["automatic"] and 0 <= reaction["input_min"] < reaction["input_max"]
        if driver == "wind":
            v = root["world"]["atmosphere"]["climate"]["wind_speed_mps"]
            amount = (v-reaction["input_min"])/(reaction["input_max"]-reaction["input_min"])
            assert 0 < e["gain"] * np.sqrt(amount) < .075
    thunder = audio["thunder"]
    assert thunder["enabled"]
    for key in weather + thunder["near_assets"] + thunder["far_assets"]:
        assert assets[key]["license"] == "CC0-1.0"
        assert (path.parent / assets[key]["path"]).is_file()
    clouds = root["world"]["atmosphere"]["clouds"]
    assert clouds["storms"]["cells"] and clouds["lightning"]["enabled"]
    from PIL import Image
    from io import BytesIO
    carrier = mats[clouds["shelter_material_id"]]
    assert carrier["id"] == clouds["shelter_material_id"]
    tex = textures[carrier["roughnessProperty"]["texture"]]
    start = tex["offset"]
    pixels = np.asarray(Image.open(BytesIO(exterior[2][start:start+tex["size"]])).convert("RGB"))
    assert pixels.shape == (512, 512, 3) and np.all(pixels[:,:,2] == 73)
    def roof(x, z):
        transform = carrier["uvTransform"]
        uv = np.array([x, z])*transform["scale"] + transform["offset"]
        i, j = np.floor(uv*512).astype(int)
        red, green, _ = pixels[j, i]
        code = int(red) + 256*int(green)
        return code/128.-128. if code else None
    assert abs(roof(0, 0) - 3.595) < .01
    assert abs(roof(32, 9) - 4.21) < .01
    assert roof(32, 13) is None and roof(22, -4) is None
    assert roof(32, 2) > 5
    assert root["world"]["weather"]["surface_wetness_output"] > 0
    print(f"PASS Son Sinyal exterior: {len(exterior[4])} groups, "
          f"{len(exterior[1].get('textures', []))} embedded textures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scene", nargs="?", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--live", action="store_true", help="Also check the open exterior in Player")
    args = parser.parse_args()
    main(args.scene.resolve())
    if args.live:
        check_player(args.scene.resolve())
