"""Create a separate local Son Sinyal exterior study from the current interior."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "RayTrophiStudio/assets/scenes/son_sinyal"
sys.path.insert(0, str(SCENE))
from author_ops_finish import embed
from author_recovery_frames import append_geometry
from build_scene import Mesh, AMBER, EDGE, RUBBER, ORANGE
from exterior_land import N, X, Z, ORIGIN, fields, road, save_fields, scatter
from exterior_station import station
from exterior_foliage import vegetation
from station_grass import check_assets, landscape
from exterior_weather import atmosphere
from exterior_shelter import bake_roofs

ASSETS = ROOT / "x64/Release/assets"
SOURCE = SCENE / "Son_Sinyal.rtp"
OUTPUT = SCENE / "Son_Sinyal_Exterior.rtp"


def sync_sun(root):
    sky = root["world"]["nishita"]
    elevation = math.radians(sky["sun_elevation"])
    azimuth = math.radians(sky["sun_azimuth"])
    horizontal = math.cos(elevation)
    # DirectionalLight splits RGB into a unit colour and its vector length.
    # Match PlayerAtmosphere::solar even before the first clock update.
    sun = dict(name="Sun", type=1, position=[0., 0., 0.],
               direction=[-horizontal*math.sin(azimuth), -math.sin(elevation),
                          -horizontal*math.cos(azimuth)],
               color=[1/math.sqrt(3)]*3, intensity=sky["sun_intensity"],
               radius=math.tan(math.radians(sky["sun_size"])*.5), cast_shadows=True)
    lights = root["lights"]
    previous = [l for l in lights if l["type"] == 1]
    if previous:
        if len(previous) != 1 or previous[0]["name"] != "Sun":
            raise ValueError("Unexpected directional light in exterior source")
        lights.remove(previous[0])
    # The raster preview binds only the first 32 visible scene lights.
    lights.insert(31, sun)


def materials(root, shared, blob, folder):
    library = shared["materials"]
    mats = library["materials"]
    palette = json.loads((ASSETS/"terrain/satmap_presets/boreal_moss_channels.json").read_bytes())
    ramps = {layer["id"]: layer["stops"] for layer in palette["layers"]}
    colors = [ramps["forest_moss"][2][1:], ramps["cold_rock"][1][1:],
              ramps["peat_mud"][2][1:], [.22,.203,.174]]
    def new(name, color):
        mat = deepcopy(mats[6])
        mat.update(id=len(mats), name=name, albedo=color)
        mat["albedoProperty"]["color"] = color
        mat["roughnessProperty"]["intensity"] = .89
        mat["metallicProperty"]["intensity"] = 0.
        mats.append(mat)
        return mat
    base = new("TerrainMat_1", [1.,1.,1.])
    layers = []
    rng = np.random.default_rng(704)
    path = folder/"aerial_rocks_02_4k/aerial_rocks_02_diff_4k.jpg"
    rock = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_4) if path.exists() else None
    for i, (label, color, repeat) in enumerate(zip(
            ["Moss", "Basalt", "Peat", "Gravel"], colors, [96., 49., 112., 135.])):
        mat = new("R07 Ground / "+label, [1.,1.,1.])
        mat["normalStrength"] = [1.45, 1.55, 1.5, 1.85][i]
        # Periodic fine grain plus mineral relief. Embed everything in the sidecar.
        field = np.zeros((1024,1024), 'f')
        for size, strength in [(8,.085), (32,.11), (128,.085), (512,.12), (1024,.095)]:
            raw = rng.standard_normal((size,size)).astype('f')
            step = 1024//size
            field += strength*cv2.resize(np.pad(raw, 2, mode="wrap"),
                (1024+4*step,)*2, interpolation=cv2.INTER_CUBIC)[2*step:2*step+1024,2*step:2*step+1024]
        if rock is not None and i in (1, 3):
            field = .54*field + (.85 if i == 1 else .47)*(rock/rock.mean()-1)
        tint = np.asarray(color[::-1])**(1/2.2)
        pixels = np.clip(255*(1+field[...,None])*tint, 0, 255).astype('uint8')
        dy, dx = np.gradient(field)
        normal = np.stack([-dx, -dy, np.ones_like(dx)], axis=2)
        normal /= np.linalg.norm(normal, axis=2)[...,None]
        normals = (127.5+127.5*normal[...,::-1]).astype('uint8')
        mat["albedoProperty"] = embed(shared, blob, "ext_"+label, "albedo", pixels)
        mat["normalProperty"] = embed(shared, blob, "ext_"+label, "normal", normals)
        layers.append(dict(material_id=mat["id"], material_name=mat["name"], uv_scale=repeat))
    horizon = new("R07 / Distant slate", [.115,.16,.196])
    library["material_count"] = len(mats)
    root["next_texture_id"] = max(root["next_texture_id"], max(t["id"] for t in shared["textures"])+1)
    return base, layers, colors, horizon["id"]


def outskirts(height, slate):
    marker = Mesh("ss_ext_road_posts")
    for z in range(26, 232, 16):
        for sign in (-1, 1):
            x = road(z)+sign*3.74
            i, j = np.argmin(abs(X[0]-x)), np.argmin(abs(Z[:,0]-z))
            y = height[j,i]+ORIGIN[1]
            marker.box((x, y+.39, z), (.13, 1.18, .13), EDGE)
            marker.box((x, y+.83, z), (.146, .25, .146), RUBBER)
            marker.box((x, y+.82, z), (.15, .085, .15), AMBER)
    for x in (19.4, 44.1):
        marker.box((x, 2.37, 19.8), (.19, 5.48, .19), EDGE)
        marker.box((x, .39, 19.8), (.43, 1.25, .43), ORANGE)
        marker.box((x, 5.1, 19.8), (1.85, .14, .44), RUBBER)
        marker.box((x, 5.015, 19.8), (1.66, .04, .37), AMBER)
    # A continuous low-poly apron outside the square. First ring reuses the exact
    # terrain border so there is no daylight gap at the edge of the playable field.
    horizon = Mesh("ss_ext_skyline")
    edge = np.concatenate([np.arange(N-1), np.full(N-1,N-1), np.arange(N-1,0,-1), np.zeros(N-1,int)])
    j = np.roll(edge, N-1)
    x, z = X[j,edge]-16, Z[j,edge]+8
    theta = np.arctan2(z,x)
    previous = np.stack([x+16, height[j,edge]+ORIGIN[1], z-8], axis=1)
    for k, (scale, high) in enumerate([(1.11,32), (1.38,83), (1.72,51), (2.28,158)]):
        ridge = high*(1+.27*np.sin(7*theta+k)+.15*np.cos(17*theta)+.08*np.sin(47*theta+k)
                      +.047*np.cos(112*theta)+.025*np.cos(241*theta))
        current = np.stack([16+x*scale, ridge, -8+z*scale], axis=1)
        for i in range(len(x)):
            a, b, c, d = previous[i-1], previous[i], current[i], current[i-1]
            horizon.face([a,b,c], slate)
            horizon.face([a,c,d], slate)
        previous = current
    return [marker, horizon]


def generate(folder, procedural, replace):
    outputs = [Path(str(OUTPUT)+suffix) for suffix in ("", ".bin", ".shared")]
    if not replace and (any(p.exists() for p in outputs) or (SCENE/"exterior").exists()):
        raise FileExistsError("Use --replace-study only for a previously generated exterior")
    check_assets()
    root = json.loads(SOURCE.read_bytes())
    shared = json.loads(Path(str(SOURCE)+".shared").read_bytes())
    blob = bytearray(Path(str(SOURCE)+".bin").read_bytes())
    assert not root["terrain_system"]["terrains"] and not root["instances"]
    height, splat, grass = fields(None if procedural else folder/"gaea/Height_map_2k.png")
    base, layers, colors, slate = materials(root, shared, blob, folder)
    group = scatter(height, grass)
    prototypes, groups = vegetation(ASSETS, shared, blob, group)
    meshes = station()+outskirts(height, slate)
    # Keep the indoor materials unchanged. Add stamped panel relief on the outer cladding.
    mats = shared["materials"]["materials"]
    row, col = np.indices((512,512))
    for slot in (120,153,154,155):
        clad = deepcopy(mats[slot])
        clad.update(id=len(mats), name="R07 / Cladding "+str(slot), normalStrength=1.42)
        raised = np.exp(-((col%64-32)/4.)**2) * .35
        raised -= .52*np.exp(-((row%256-128)/2.4)**2)
        dy, dx = np.gradient(raised)
        normal = np.stack([-dx*2.4, -dy*2.4, np.ones_like(dx)], axis=2)
        normal /= np.linalg.norm(normal, axis=2, keepdims=True)
        encoded = (127.5+127.5*normal[...,::-1]).astype('uint8')
        clad["normalProperty"] = embed(shared, blob, "clad_"+str(slot), "normal", encoded)
        for m in meshes[:5]:
            m.material_ids = [len(mats) if v==slot else v for v in m.material_ids]
        mats.append(clad)
    shared["materials"]["material_count"] = len(mats)
    meshes.extend(prototypes)
    append_geometry(shared, blob, meshes)
    directory = SCENE/"exterior"
    hm = save_fields(directory, height, splat, grass, colors)
    base["albedoProperty"] = embed(shared, blob, "ext_sat", "albedo",
                                   cv2.imread(str(directory/"relay_sat.png")))
    root["next_texture_id"] = max(root["next_texture_id"], max(t["id"] for t in shared["textures"])+1)
    land = dict(id=1, name="ss_ext_highlands", material_id=base["id"], heightmap=hm,
                transform=dict(position=ORIGIN, rotation=[0,0,0], scale=[1,1,1]),
                layers=layers, mesh_resolution=0, paint_resolution=N, normal_strength=1.,
                normal_quality=1, splatmap_file="exterior/relay_splat.png",
                splatmap_width=N, splatmap_height=N)
    root["terrain_system"] = dict(terrain_count=1, version=3, terrains=[land])
    root["instances"] = groups
    for layer in groups:
        layer["wind"] = dict(enabled=True, inherit_atmosphere=True, use_source_profiles=True,
                             strength=3.2, speed=2.1,
                             turbulence=.48, wave_size=24.)
        for src in layer["sources"]:
            src["settings"]["wind_bend_limit_scale"] = .4
    root["render_settings"]["raster_viewport_quality_preset"] = 4
    root["project_name"] = "Son Sinyal / Röle 07 - Dış Dünya"
    cam = next(c for c in root["cameras"] if c["is_active"])
    cam.update(name="Yük yolu", position=[32, 1.46, 43], target=[23, 5.3, 1], fov=69.)
    controller = root["game_design"]["character_controller"]
    controller.update(spawn=[32, -.18, 43], spawn_yaw=0)
    controller["colliders"]["exclude"].extend(["ss_ext_skyline", "ss_ext_highlands_Chunk"])
    controller["colliders"]["exclude"].extend(m.name for m in prototypes)
    root["world"].update(mode=2, sky_tint=[1.,.93,.88])
    root["postfx"].update(exposure=1.65, gamma=1.25, saturation=1.04)
    root["world"]["nishita"].update(sun_azimuth=26., sun_elevation=13.5, sun_intensity=17.,
                                   atmosphere_intensity=3.6, fog_enabled=1, fog_density=.0016,
                                   fog_albedo=[.54,.67,.75], fog_distance=650., fog_height=94.)
    # Bake only static weather blockers. Vegetation and animated props never cast a roof.
    blockers = [m for m in meshes if m.name in ("ss_ext_roofs", "ss_ext_bay07")]
    assert len(blockers) == 2
    origin, extent = (-12., -32.), (64., 64.)
    mask = bake_roofs(blockers, origin, extent)
    shelter = deepcopy(mats[6])
    shelter.update(id=len(mats), name="Weather / Overhead heights")
    shelter["uvTransform"].update(scale=[1./v for v in extent],
                                  offset=[-a/b for a,b in zip(origin, extent)])
    shelter["roughnessProperty"] = embed(shared, blob, "shelter", "roughness", mask)
    mats.append(shelter)
    shared["materials"]["material_count"] = len(mats)
    root["next_texture_id"] = max(t["id"] for t in shared["textures"])+1
    root["world"]["atmosphere"]["clouds"]["shelter_material_id"] = shelter["id"]
    root["world"]["weather"].update(enabled=1, type=1, surface_response_enabled=1,
                                      surface_wetness_output=.38)
    atmosphere(root, ASSETS, directory)
    sync_sun(root)
    meshes.extend(landscape(root, shared, blob, height))
    outputs[1].write_bytes(blob)
    for path, obj in ((outputs[2], shared), (outputs[0], root)):
        path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False,
                                   separators=(",",":"))+"\n", encoding="utf8")
    print(OUTPUT, "relief", round(float(height.max()), 2), "instances", sum(len(g["instances"]) for g in groups),
          "added triangles", sum(len(m.indices)//3 for m in meshes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", type=Path, default=Path("E:/height_maps"))
    parser.add_argument("--procedural", action="store_true")
    parser.add_argument("--replace-study", action="store_true")
    args = parser.parse_args()
    generate(args.maps, args.procedural, args.replace_study)
