"""Offline ABI and deployment checks for the transient VFX shader family.

This deliberately uses a tiny SPIR-V binary reader instead of spirv-dis or a
Vulkan runtime, so it can run in CI and on machines without a graphics device.
Run from the repository root, or pass ``--root`` explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path


MAGIC = 0x07230203
OP_ENTRY_POINT = 15
OP_EXECUTION_MODE = 16
OP_TYPE_POINTER = 32
OP_VARIABLE = 59
OP_DECORATE = 71
OP_MEMBER_DECORATE = 72

EXECUTION_MODEL = {0: "vertex", 4: "fragment", 5: "compute"}
STORAGE_CLASS_PUSH_CONSTANT = 9
DECORATION_BINDING = 33
DECORATION_DESCRIPTOR_SET = 34
DECORATION_OFFSET = 35
EXECUTION_MODE_LOCAL_SIZE = 17


SPECS = {
    "vfx_bloom.spv": {
        "source": "vfx_bloom.comp",
        "stage": "compute",
        "bindings": (0, 1),
        "push_offsets": (0, 8, 16, 20, 24),
        "local_size": (8, 8, 1),
    },
    "transient_vfx_points.spv": {
        "source": "transient_vfx_points.vert",
        "stage": "vertex",
        "bindings": (4,),
        "push_offsets": (0, 64, 80, 96, 112),
        "local_size": None,
    },
    "transient_vfx_detail.spv": {
        "source": "transient_vfx_detail.vert",
        "stage": "vertex",
        "bindings": (),
        "push_offsets": (0, 64, 80, 96, 112),
        "local_size": None,
    },
    "transient_vfx_detail_frag.spv": {
        "source": "transient_vfx_detail_frag.frag",
        "stage": "fragment",
        "bindings": (2,),
        "push_offsets": (0, 64, 80, 96, 112),
        "local_size": None,
    },
    "transient_vfx.spv": {
        "source": "transient_vfx.vert",
        "stage": "vertex",
        "bindings": (),
        "push_offsets": (),
        "local_size": None,
    },
    "transient_vfx_field.spv": {
        "source": "transient_vfx_field.comp",
        "stage": "compute",
        "bindings": (0,),
        "push_offsets": (0, 64, 80, 96, 112),
        "local_size": (4, 4, 4),
    },
    "transient_vfx_bake.spv": {
        "source": "transient_vfx_field.comp",
        "stage": "compute",
        "bindings": (0,),
        "push_offsets": (0, 64, 80, 96, 112),
        "local_size": (4, 4, 4),
    },
    "transient_vfx_frag.spv": {
        "source": "transient_vfx_frag.frag",
        "stage": "fragment",
        "bindings": (1, 2),
        "push_offsets": (0, 64, 80, 96, 112),
        "local_size": None,
    },
    "transient_vfx_nodepth.spv": {
        "source": "transient_vfx_frag.frag",
        "stage": "fragment",
        "bindings": (1,),
        "push_offsets": (0, 64, 80, 96, 112),
        "local_size": None,
    },
    "transient_vfx_atlas.spv": {
        "source": "transient_vfx_frag.frag",
        "stage": "fragment",
        "bindings": (2, 3),
        "push_offsets": (0, 64, 80, 96, 112),
        "local_size": None,
    },
    "transient_vfx_atlas_nodepth.spv": {
        "source": "transient_vfx_frag.frag",
        "stage": "fragment",
        "bindings": (3,),
        "push_offsets": (0, 64, 80, 96, 112),
        "local_size": None,
    },
    "transient_vfx_cache.spv": {
        "source": "transient_vfx_frag.frag",
        "stage": "fragment",
        "bindings": (1, 2, 4, 5),
        "push_offsets": (0, 64, 80, 96, 112),
        "local_size": None,
    },
}


def instructions(data: bytes):
    if len(data) % 4 or len(data) < 20:
        raise AssertionError("SPIR-V is truncated or not word aligned")
    words = struct.unpack("<{}I".format(len(data) // 4), data)
    if words[0] != MAGIC:
        raise AssertionError("bad SPIR-V magic")
    at = 5
    while at < len(words):
        word = words[at]
        count = word >> 16
        opcode = word & 0xFFFF
        if count < 1 or at + count > len(words):
            raise AssertionError("invalid SPIR-V instruction length")
        yield opcode, words[at + 1:at + count]
        at += count


def inspect(data: bytes):
    entry_stages = []
    decorations = {}
    member_offsets = {}
    variables = {}
    pointers = {}
    local_sizes = []

    for opcode, args in instructions(data):
        if opcode == OP_ENTRY_POINT and len(args) >= 3:
            entry_stages.append(EXECUTION_MODEL.get(args[0], str(args[0])))
        elif opcode == OP_EXECUTION_MODE and len(args) >= 5 and args[1] == EXECUTION_MODE_LOCAL_SIZE:
            local_sizes.append(tuple(args[2:5]))
        elif opcode == OP_DECORATE and len(args) >= 3:
            decorations.setdefault(args[0], []).append((args[1], args[2]))
        elif opcode == OP_MEMBER_DECORATE and len(args) >= 4:
            if args[2] == DECORATION_OFFSET:
                member_offsets.setdefault(args[0], {})[args[1]] = args[3]
        elif opcode == OP_TYPE_POINTER and len(args) >= 3:
            pointers[args[0]] = (args[1], args[2])
        elif opcode == OP_VARIABLE and len(args) >= 3:
            variables[args[1]] = (args[0], args[2])

    bindings = []
    push_structs = []
    for variable_id, (type_id, storage) in variables.items():
        decs = decorations.get(variable_id, ())
        binding = next((v for d, v in decs if d == DECORATION_BINDING), None)
        descriptor_set = next((v for d, v in decs if d == DECORATION_DESCRIPTOR_SET), None)
        if binding is not None:
            bindings.append((descriptor_set, binding))
        if storage == STORAGE_CLASS_PUSH_CONSTANT:
            push_structs.append(pointers.get(type_id, (None, None))[1])

    offsets = []
    for struct_id in push_structs:
        offsets.extend(member_offsets.get(struct_id, {}).values())
    return {
        "stages": tuple(entry_stages),
        "bindings": tuple(sorted(bindings)),
        "push_offsets": tuple(sorted(offsets)),
        "local_sizes": tuple(local_sizes),
    }


def check(root: Path) -> list[str]:
    source_dir = root / "RayTrophiStudio" / "source" / "shaders"
    runtime_dir = root / "x64" / "Release" / "shaders"
    mobile_dir = runtime_dir.parent / "shaders_vk11"
    manifest = json.loads((root / "scripts/player_shader_manifest.json").read_bytes())
    errors = []
    if set(manifest["required"]["TransientVfx"]) != set(SPECS):
        errors.append("Player shader manifest does not match the VFX variants")
    for binary_name, spec in SPECS.items():
        source_glsl = source_dir / spec["source"]
        if not source_glsl.is_file():
            errors.append(f"{source_glsl}: source shader is missing")
        source_spv = source_dir / binary_name
        runtime_spv = runtime_dir / binary_name
        if not source_spv.is_file() or not runtime_spv.is_file():
            missing = [str(p) for p in (source_spv, runtime_spv) if not p.is_file()]
            errors.append(f"{binary_name}: missing deployed SPIR-V: {', '.join(missing)}")
            continue
        source_hash = hashlib.sha256(source_spv.read_bytes()).digest()
        runtime_hash = hashlib.sha256(runtime_spv.read_bytes()).digest()
        if source_hash != runtime_hash:
            errors.append(f"{binary_name}: source/runtime SPIR-V hashes differ")
            continue
        try:
            actual = inspect(source_spv.read_bytes())
            mobile = mobile_dir / binary_name
            if not mobile.is_file() or inspect(mobile.read_bytes()) != actual:
                errors.append(f"{binary_name}: Android variant missing or ABI mismatch")
        except AssertionError as exc:
            errors.append(f"{binary_name}: {exc}")
            continue
        expected_bindings = tuple((0, binding) for binding in spec["bindings"])
        if actual["stages"] != (spec["stage"],):
            errors.append(
                f"{binary_name}: entry stages {actual['stages']!r}, "
                f"expected {(spec['stage'],)!r}"
            )
        if actual["bindings"] != expected_bindings:
            errors.append(
                f"{binary_name}: descriptors {actual['bindings']!r}, "
                f"expected {expected_bindings!r}"
            )
        if actual["push_offsets"] != spec["push_offsets"]:
            errors.append(f"{binary_name}: push offsets {actual['push_offsets']!r}, expected {spec['push_offsets']!r}")
        expected_local_size = spec["local_size"]
        if expected_local_size is not None and actual["local_sizes"] != (expected_local_size,):
            errors.append(
                f"{binary_name}: LocalSize {actual['local_sizes']!r}, "
                f"expected {(expected_local_size,)!r}"
            )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    errors = check(args.root.resolve())
    if errors:
        for error in errors:
            print(f"FAIL: {error}")
        return 1
    print(f"PASS: {len(SPECS)} transient VFX SPIR-V variants, ABI, and deployment hashes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
