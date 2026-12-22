"""Material, world, terrain and water keys must play with every bottom editor closed.

Keys all four kinds at two frames with anim.insert_property_key, plays between
them and reads the live values back. A read counts only between the two keyed
values, so a scene that merely holds one key's value fails. Run from an external
terminal with an EMPTY scene (about 20 s):

    python scripts/test/rt_property_keys_playback_ipc.py

Water keys drive V3 surfaces. There is no direct IPC call that makes one, so the
test lets a small terrain graph make a river; --water-surface NAME uses yours.
Everything it creates is removed; range, playhead, editor and world are restored.
"""
import argparse
import math
import os
import struct
import sys
import tempfile
import time
import zlib

from rt_ipc import RtIpc

LAST = 48
CUBE, GROUND, BOWL = "PK_Cube", "PK_Ground", "PK_Bowl"
FFT_WIND = (4.0, 20.0)
ROUGHNESS = (0.1, 0.9)
BACKGROUND = (0.1, 0.9)
SUN = (10.0, 60.0)

results = []


def check(name, passed, detail):
    results.append(bool(passed))
    print("PASS" if passed else "FAIL", name, "-", detail, flush=True)


def write_bowl(path, width=128):
    """16-bit PNG: a basin inside a rim, so the river graph finds channels."""
    rows = b""
    for y in range(width):
        rows += b"\0"
        for x in range(width):
            d = math.hypot(x - 63.5, y - 63.5) / 63.5
            h = 0.2 + 0.6 * (d / 0.6) ** 2 if d < 0.6 else max(0.0, 1.4 - d)
            rows += struct.pack(">H", int(h * 65535))

    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, width, 16, 0, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def evaluate(call, terrain):
    state = call("terrain.evaluate", name=terrain)
    deadline = time.monotonic() + 60
    while state["state"] == "running" and time.monotonic() < deadline:
        time.sleep(0.2)
        state = call("terrain.evaluation_status", name=terrain)
    if state["state"] != "completed":
        raise RuntimeError("terrain evaluation: %s" % state)


def make_river(client):
    call = client.call
    others = {body["name"] for body in call("water.list")["bodies"]}
    path = os.path.join(tempfile.gettempdir(), "rt_pk_bowl.png")
    write_bowl(path)
    try:
        call("terrain.import_heightmap", filepath=path, name=BOWL, size=400.0,
             height_scale=200.0, max_resolution=128)
    finally:
        os.remove(path)
    call("terrain.apply_preset", name=BOWL, preset="river_network")
    evaluate(call, BOWL)
    for body in call("water.list")["bodies"]:
        if body["name"] not in others and client.try_call("water.get_wind", surface=body["name"])[0]:
            return body["name"]
    return None


def remove_river(client):
    """terrain.remove leaves the generated surfaces behind; the graph removes its
    own, but not the Water V4 bodies mirrored from them."""
    call = client.call
    for node in call("nodes.list", graph_type="terrain", graph_name=BOWL):
        if node["type_id"] in ("TerrainV2.RiverSplineOutput", "TerrainV2.LakeSurfaceOutput"):
            call("nodes.set_property", graph_type="terrain", graph_name=BOWL, node_id=node["id"],
                 property="publicationEnabled", value=False)
    owned = "AutoRiver_T%d_" % call("terrain.get", name=BOWL)["id"]
    evaluate(call, BOWL)
    call("terrain.remove", name=BOWL)
    for body in call("water.list")["bodies"]:
        if body["name"].startswith(owned):
            call("water.remove", id=body["id"])


def play(call, readers):
    """Play frame 0..LAST once. Returns {name: [(frame before, value, frame after)]}."""
    samples = {name: [] for name in readers}
    call("timeline.play")
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        state = call("timeline.transport")
        if not state["playing"]:
            break
        frame = state["frame"]
        for name, read in readers.items():
            value = read()
            after = call("timeline.transport")["frame"]
            if after < frame:       # Loop is on and the playhead wrapped
                call("timeline.pause")
                return samples
            samples[name].append((frame, value, after))
            frame = after
    call("timeline.pause")
    return samples


def check_played(name, samples, first, last, linear):
    span = last - first
    inside = [s for s in samples if min(first, last) + 0.02 * abs(span) < s[1] < max(first, last) - 0.02 * abs(span)]
    distinct = len({round(s[1], 5) for s in inside})
    ok = distinct >= 3
    worst = 0.0
    if linear:
        # The value was read between two playhead reads and may lag by one frame.
        for before, value, after in samples:
            t = (value - first) / span * LAST
            worst = max(worst, before - 2.0 - t, t - after - 1.0)
        ok = ok and worst <= 0.0
    check(name, ok, "%d reads, %d different values between %g and %g%s" % (
        len(samples), distinct, first, last,
        ", off the playhead by %.1f frames" % worst if worst > 0.0 else ""))


def refused(client, name, method, **params):
    ok, reply = client.try_call(method, **params)
    check(name, not ok, reply if not ok else "accepted: %s" % (reply,))


def check_authoring(client, water):
    call = client.call
    kinds = call("anim.list_keyable")
    check("PK1 every kind lists its target",
          CUBE in kinds["material"]["targets"] and GROUND in kinds["terrain"]["targets"]
          and (not water or water in kinds["water"]["targets"]) and kinds["world"]["properties"],
          {k: len(v["targets"]) for k, v in kinds.items()})

    base = dict(kind="material", target=CUBE, frame=5)
    refused(client, "PK2a unknown kind", "anim.insert_property_key", kind="smoke", target=CUBE, frame=5)
    refused(client, "PK2b frame is text", "anim.insert_property_key", kind="material", target=CUBE, frame="5")
    refused(client, "PK2c value is text", "anim.insert_property_key", values={"roughness": "x"}, **base)
    refused(client, "PK2d value out of range", "anim.insert_property_key", values={"roughness": 3}, **base)
    refused(client, "PK2e unknown property", "anim.insert_property_key", properties=["shine"], **base)
    refused(client, "PK2f value playback ignores", "anim.insert_property_key", values={"clearcoat": 1}, **base)
    refused(client, "PK2g world names nothing", "anim.insert_property_key", kind="world", frame=5)
    refused(client, "PK2h terrain takes no values", "anim.insert_property_key", kind="terrain",
            target=GROUND, frame=5, values={"height": 1})
    refused(client, "PK2i missing water surface", "anim.insert_property_key", kind="water",
            target="PK_no_such_surface", frame=5)
    refused(client, "PK2j nothing to remove", "anim.remove_property_key", **base)
    check("PK2k refusals leave no key", not call("anim.list_property_keys", kind="material", target=CUBE)["keys"],
          "material keys listed after them")

    # A transform key and a material key share a frame and must not erase each other.
    call("anim.insert_key", object_name=CUBE, channel="location", frame=5, value=[0, 0, 0])
    call("anim.insert_property_key", values={"roughness": 0.25}, **base)
    keys = call("anim.list_property_keys", kind="material", target=CUBE)["keys"]
    check("PK3a list returns the stored value",
          len(keys) == 1 and abs(keys[0]["values"]["roughness"] - 0.25) < 1e-5, keys and keys[0]["values"])
    call("anim.remove_property_key", **base)
    left = call("anim.list_keys", object_name=CUBE)
    check("PK3b removing the material keeps the transform key",
          5 in left and not call("anim.list_property_keys", kind="material", target=CUBE)["keys"], left)
    call("anim.remove_key", object_name=CUBE, frame=5)

    call("anim.insert_property_key", kind="world", frame=5, properties=["sun_elevation", "fog_params"])
    reply = call("anim.remove_property_key", kind="world", frame=5, properties=["fog_density"])
    keys = call("anim.list_property_keys", kind="world")["keys"]
    check("PK3c one world group can be removed",
          reply["remaining"] and len(keys) == 1 and list(keys[0]["values"]) == ["sun_elevation"],
          keys and keys[0]["values"])
    call("anim.remove_property_key", kind="world", frame=5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--water-surface", help="existing V3 water surface to key")
    given_water = parser.parse_args().water_surface

    client = RtIpc()
    call = client.call
    if not client.try_call("anim.list_keyable")[0]:
        sys.exit("old binary: no anim.list_keyable; rebuild Studio first")
    before = call("timeline.transport")
    if before["playing"]:
        sys.exit("pause the timeline first")
    if call("fluid.list_domains")["domains"]:
        sys.exit("use an empty scene: playback would step the domains in this one")
    names = set(call("scene.list_objects"))
    if names & {CUBE, GROUND, BOWL} or any(
            call("anim.list_property_keys", kind=k)["keys"] for k in ("material", "world", "terrain", "water")):
        sys.exit("use an empty scene: this one already has keys or this test's objects")
    editor = call("editor.get_state")["bottom_editor"]
    world = call("world.get")
    water, own_river, water_before = given_water, False, None
    keyed = []

    def key(kind, target, frame, **extra):
        call("anim.insert_property_key", kind=kind, target=target, frame=frame, **extra)
        keyed.append((kind, target, frame))

    try:
        call("editor.set_bottom_editor", name="none")
        call("timeline.set_range", start_frame=0, end_frame=LAST)
        call("timeline.set_frame", frame=1)
        call("scene.add_primitive", type="cube", name=CUBE)
        call("terrain.create", name=GROUND, resolution=64, size=50.0, height_scale=20.0)
        if not water:
            own_river = True
            water = make_river(client)
        if water:
            water_before = call("water.get_wind", surface=water)["speed_mps"]

        check_authoring(client, water)

        middle = dict(name=GROUND, world_x=25.0, world_z=25.0)
        low = call("terrain.sample_height", **middle)
        key("terrain", GROUND, 0)
        call("terrain.sculpt", name=GROUND, dabs=[[25, 25]], mode="raise", radius=20, strength=6.0, dt=1.0)
        high = call("terrain.sample_height", **middle)
        key("terrain", GROUND, LAST)
        for frame, i in ((0, 0), (LAST, 1)):
            key("material", CUBE, frame, values={"roughness": ROUGHNESS[i]})
            key("world", "", frame, values={"background_color": [BACKGROUND[i]] * 3, "sun_elevation": SUN[i]})
            if water:
                key("water", water, frame, values={"fft_wind_speed": FFT_WIND[i]})

        readers = {
            "material": lambda: call("material.get", object_name=CUBE, param="roughness"),
            "background": lambda: call("world.get")["background_color"][0],
            "sun": lambda: call("world.get")["sun_elevation"],
            "terrain": lambda: call("terrain.sample_height", **middle),
        }
        if water:
            readers["water"] = lambda: call("water.get_wind", surface=water)["speed_mps"]
        call("timeline.set_frame", frame=0)
        time.sleep(0.5)
        start = {name: read() for name, read in readers.items()}
        expected = {"material": ROUGHNESS, "background": BACKGROUND, "sun": SUN,
                    "terrain": (low, high), "water": FFT_WIND}
        check("PK4 closed panels: moving to frame 0 applies the first keys",
              all(abs(v - expected[n][0]) < 1e-3 * max(1.0, abs(expected[n][0])) for n, v in start.items()), start)
        closed = call("editor.get_state")["bottom_editor"]
        check("PK5 every bottom editor closed during playback", closed == "none", closed)
        samples = play(call, readers)
        # Material keys ease in and out; the others are linear.
        check_played("PK6 material roughness plays", samples["material"], *ROUGHNESS, linear=False)
        check_played("PK7a world background plays", samples["background"], *BACKGROUND, linear=True)
        check_played("PK7b world sun elevation plays", samples["sun"], *SUN, linear=True)
        check_played("PK8 terrain height plays", samples["terrain"], low, high, linear=True)
        if water:
            check_played("PK9 water wind speed plays", samples["water"], *FFT_WIND, linear=True)
        else:
            check("PK9 water wind speed plays", False,
                  "NOT TESTED: the river graph made no V3 surface; pass --water-surface NAME")
    finally:
        call("timeline.pause")
        for kind, target, frame in keyed:
            client.try_call("anim.remove_property_key", kind=kind, target=target, frame=frame)
        client.try_call("world.set_background_color", background_color=world["background_color"])
        client.try_call("world.set_sun_elevation", sun_elevation=world["sun_elevation"])
        if given_water and water_before is not None:
            client.try_call("water.set_wind", surface=water, speed_mps=water_before)
        if own_river:
            try:
                remove_river(client)
            except Exception as error:  # keep restoring; say what is left behind
                print("  NOTE river cleanup failed:", error)
        client.try_call("terrain.remove", name=GROUND)
        client.try_call("scene.delete", name=CUBE)
        client.try_call("timeline.set_range", start_frame=before["start_frame"], end_frame=before["end_frame"])
        client.try_call("timeline.set_frame", frame=before["frame"])
        client.try_call("editor.set_bottom_editor", name=editor)
        client.close()
    if not all(results):
        sys.exit(1)
    print("PASS all %d checks" % len(results))


if __name__ == "__main__":
    main()
