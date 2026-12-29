"""Check VOL-1 inputs without a GPU. This is not an image-equivalence test."""
import argparse
import collections
import pathlib
import struct
import subprocess


def inspect(path, stage):
    subprocess.run(["spirv-val", "--target-env", "vulkan1.3", "--scalar-block-layout",
                    str(path)], check=True)
    data = path.read_bytes()
    words = struct.unpack(f"<{len(data) // 4}I", data)
    ops = collections.Counter()
    decorations = collections.defaultdict(dict)
    entries = []
    capabilities = set()
    pos = 5
    while pos < len(words):
        size, op = divmod(words[pos], 65536)
        if not size or pos + size > len(words):
            raise ValueError(f"{path}: invalid instruction at {pos}")
        ops[op] += 1
        if op == 15:  # OpEntryPoint
            entries.append(words[pos + 1])
        if op == 17:
            capabilities.add(words[pos + 1])
        if op == 71 and words[pos + 2] in (33, 34):  # Binding, DescriptorSet
            decorations[words[pos + 1]][words[pos + 2]] = words[pos + 3]
        pos += size
    bindings = sorted((d[34], d[33]) for d in decorations.values())
    if entries != [stage]:
        raise ValueError(f"{path}: unexpected stage {entries}")
    print(f"{path.name}: {len(data)} bytes, {len(bindings)} descriptors, "
          f"{ops[54]} functions, {ops[57]} calls, {ops[246]} loops, {ops[4445]} traces")
    return data, bindings, capabilities, ops[4445]


def main():
    root = pathlib.Path(__file__).resolve().parents[2] / "RayTrophiStudio/source/shaders"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=pathlib.Path, default=root / "volume_closesthit.spv")
    parser.add_argument("--candidate", type=pathlib.Path, default=root / "volume_closesthit_vol1.spv")
    parser.add_argument("--intersection", type=pathlib.Path, default=root / "volume_intersection.spv")
    args = parser.parse_args()
    reference = inspect(args.reference, 5316)
    candidate = inspect(args.candidate, 5316)
    intersection = inspect(args.intersection, 5314)
    if reference[0] == candidate[0]:
        raise ValueError("Identical reference and candidate")
    if reference[1:] != candidate[1:]:
        raise ValueError("Descriptor slots, capabilities or trace count changed")
    slots = [1, 2, 3, 6, 7, 8, 9, 23, 24, 29, 30, 31, 32, 33, 34, 35, 36, 37]
    if reference[1] != [(0, i) for i in slots] or intersection[1] != [(0, 9)]:
        raise ValueError("Update the standalone benchmark descriptor layout")
    print("PASS: distinct binaries, matching VOL-1 structural checks")


if __name__ == "__main__":
    main()
