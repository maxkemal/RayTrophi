"""Run offline, or use --scene with a fresh disposable Studio to test real imports."""

import argparse
from collections import Counter
import json
from pathlib import Path
import struct
import time
from tempfile import TemporaryDirectory


COUNT = 256
MATERIALS = ("MergeCopper", "MergeSteel")
NODES = ("MergeLeft", "MergeRight")


def fixture():
    binary = bytearray()
    views = []
    accessors = []
    meshes = []

    def channel(values, **bounds):
        packed = struct.pack("<9f", *values)
        views.append(dict(buffer=0, byteOffset=len(binary), byteLength=len(packed)))
        binary.extend(packed)
        accessors.append(dict(bufferView=len(views) - 1, count=3, type="VEC3",
                              componentType=5126, **bounds))
        return len(accessors) - 1

    normal = channel([0, 0, 1] * 3)
    for node_index, name in enumerate(NODES):
        primitives = []
        for index in range(COUNT):
            left = index % 16
            bottom = index // 16
            position = channel([left, bottom, 0, left + 1, bottom, 0, left, bottom + 1, 0],
                               min=[left, bottom, 0], max=[left + 1, bottom + 1, 0])
            primitives.append(dict(attributes=dict(POSITION=position, NORMAL=normal),
                                   material=int(index % 4 == 0) ^ node_index))
        meshes.append(dict(name=name, primitives=primitives))
    document = dict(
        asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=[0, 1])],
        nodes=[dict(name=name, mesh=index, translation=[20 * index, 0, 0])
               for index, name in enumerate(NODES)],
        materials=[dict(name=name, pbrMetallicRoughness=dict(baseColorFactor=colour))
                   for name, colour in zip(MATERIALS, ([1, 0, 0, 1], [0, 0, 1, 1]))],
        meshes=meshes, buffers=[dict(byteLength=len(binary))],
        bufferViews=views, accessors=accessors,
    )
    encoded = json.dumps(document, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 4)
    return (struct.pack("<4sII", b"glTF", 2, 28 + len(encoded) + len(binary))
            + struct.pack("<I4s", len(encoded), b"JSON") + encoded
            + struct.pack("<I4s", len(binary), b"BIN\0") + binary)


def material_counts(payload):
    magic, version, total, size, kind = struct.unpack_from("<4sIII4s", payload)
    assert (magic, version, total, kind) == (b"glTF", 2, len(payload), b"JSON")
    data = json.loads(payload[20:20 + size])
    result = Counter()
    for mesh in data["meshes"]:
        for primitive in mesh["primitives"]:
            name = data["materials"][primitive["material"]]["name"]
            slot = next(key for key in MATERIALS if key in name)
            accessor = primitive.get("indices", primitive["attributes"]["POSITION"])
            count = data["accessors"][accessor]["count"]
            assert count % 3 == 0
            result[slot] += count // 3
    return result


def check_transitions(call):
    original = call("viewport.shading")
    interrupted = False

    def vulkan_status():
        nonlocal interrupted
        status = call("viewport.status")
        if status["backend"] != "vulkan":
            interrupted = True
            raise RuntimeError("Vulkan RT is required throughout the test. Discard this run.")
        return status

    def switch(mode):
        vulkan_status()
        started = time.monotonic()
        call("viewport.set_shading", mode=mode)
        while time.monotonic() - started < 120:
            status = vulkan_status()
            state = call("rayfusion.scene_as")
            if status["shading"] == mode:
                if mode == "rendered" and state["yielded"] and status["samples"] >= 1:
                    break
                if mode == "material" and state["ready"] and not state["yielded"]:
                    break
            time.sleep(0.1)
        else:
            raise RuntimeError((mode, status, state))
        print(mode, round(time.monotonic() - started, 3), "s", state["builds"], "builds")
        return state

    def updates():
        counts = {item["name"]: item["count"] for item in call("perf.list")
                  if item["name"] == "accel.vulkan_rt.update_geometry"}
        mesh = call("viewport.status")["mesh_updates"]
        if mesh["available"]:
            counts["raster_rebuilds"] = mesh["raster_rebuilds"]
        return counts

    try:
        switch("material")
        switch("rendered")
        before = switch("material")
        counts = updates()
        assert "accel.vulkan_rt.update_geometry" in counts, counts
        suspended = switch("rendered")
        after = switch("material")
        assert after["geometry_signature"] == before["geometry_signature"]
        assert after["instance_count"] == before["instance_count"]
        assert updates() == counts, (counts, updates())
        if suspended["yields"] == before["yields"] and suspended["as_bytes"]:
            assert after["builds"] == before["builds"], (before, after)
            print("RayFusion reuse passed")
        else:
            print("RayFusion released under memory policy, reuse unverified")
    finally:
        if not interrupted and call("viewport.status")["backend"] == "vulkan":
            call("viewport.set_shading", mode=original["mode"],
                 matcap_preset=original["matcap_preset"])


def check_scene(call, source):
    before = call("scene.list_objects")
    if call("project.path") or before not in ([], ["Default_Cube"]):
        raise RuntimeError("Use a disposable, unsaved startup scene")
    call("scene.import_model", path=str(source))
    names = set(call("scene.list_objects")) - set(before)
    assert len(names) == 2, names
    left, right = [next(name for name in names if key in name) for key in NODES]
    for index, name in enumerate((left, right)):
        info = call("scene.object_info", name=name)
        assert info["triangles"] == COUNT and info["meshes"] == 2, info
        assert info["local_min"] == [0, 0, 0] and info["local_max"] == [16, 16, 0], info
        materials = call("material.of_object", object_name=name)
        assert all(any(key in label for label in materials) for key in MATERIALS), materials
        call("select.object", name=name)
        assert [row["name"] for row in call("select.list") if row["primary"]] == [name]
        exported = source.with_name(f"selection{index}.glb")
        call("scene.export_gltf", path=str(exported), selected_only=True)
        counts = material_counts(exported.read_bytes())
        assert counts == {MATERIALS[index]: 192, MATERIALS[1 - index]: 64}, counts
    original = call("scene.get_transform", name=right)
    assert original["translation"] == [20, 0, 0], original
    call("scene.set_transform", name=left, translation=[0, 5, 0])
    assert call("scene.object_info", name=left)["world_min"] == [0, 5, 0]
    assert call("scene.get_transform", name=right) == original


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", action="store_true")
    parser.add_argument("--transitions", action="store_true", help="Vulkan RT Studio only")
    args = parser.parse_args()
    if args.transitions and not args.scene:
        parser.error("--transitions requires --scene and an empty disposable Studio session")
    if not __debug__:
        raise RuntimeError("Run without -O")
    payload = fixture()
    assert material_counts(payload) == dict.fromkeys(MATERIALS, COUNT)
    print("GLB fixture passed")
    if args.scene:
        from rt_ipc import RtIpc

        with TemporaryDirectory() as directory:
            source = Path(directory) / "primitive_merge.glb"
            source.write_bytes(payload)
            client = RtIpc()
            try:
                check_scene(client.call, source)
                if args.transitions:
                    check_transitions(client.call)
            finally:
                client.close()
        print("GLB merge IPC passed")
