"""Run the production culler on four instances, including one hidden plant."""
import struct
from pathlib import Path

from check_scatter_draw import fixture, run, SHADER


def prepare(stride, mode):
    data = fixture(stride, "resident")
    mesh = memoryview(data[2]).cast("I")
    # Reserve disjoint ranges for full, proxy, LOD1 and LOD2, four slots each.
    data[3] = bytearray(16 * 64)
    data[9] = bytearray(16 * 64)
    mesh[2], mesh[5], mesh[6] = 0, 1, 4 | 8
    mesh[9], mesh[11] = (288 if mode == "profile" else 6), 4
    mesh[14], mesh[16] = 36, 8
    mesh[18], mesh[20] = 18, 12
    if mode != "full":
        mesh[13] = 2
    if mode not in ("full", "lod1"):
        mesh[17] = 3
    if mode.startswith("budget"):
        mesh[6] = 4 | 1
    else:
        struct.pack_into("f", data[2], 23 * 4, 4096.)
    solid = mode not in ("material", "budget_material")
    struct.pack_into("f", data[6], 108, float(solid))
    return data


def inspect(data, stride, mode):
    commands = [struct.unpack_from("5I", data[5], i * 20) for i in range(4)]
    slots = {"material": 1, "profile": 1, "budget_material": 1, "lod1": 2, "full": 0}
    target = slots.get(mode, 3)
    assert [cmd[1] for cmd in commands] == [3 * (i == target) for i in range(4)], (mode, commands)
    if target == 1:
        assert commands[1][0] == (288 if mode == "profile" else 6)
    print("PASS", mode, "slot", target)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    for folder in (SHADER.parent, root / "x64/Release/shaders_vk11"):
        for name in ("raster_cull.spv", "raster_cull_regions.spv"):
            print(folder / name)
            for case in ("material", "solid", "lod1", "full", "profile",
                         "budget_material", "budget_solid"):
                run(3, case, prepare=prepare, inspect=inspect, shader_path=folder / name,
                    passes=((0, 0), (1, 0)))
