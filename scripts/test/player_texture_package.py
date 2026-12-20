"""Validate embedded DDS variants in a Player RTP package."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
from typing import Any

from texture_cache_audit import inspect_dds

MAGIC = b"RTDDS001"
HEADER = struct.Struct("<8sIIII")
VARIANT = struct.Struct("<IIII")
TRAILER_BYTES = 32
TYPE_NAMES = {1: "albedo", 2: "normal", 3: "roughness", 4: "metallic",
              5: "emission", 6: "ao", 7: "transmission", 8: "opacity", 9: "specular"}
SCALAR_TYPES = {3, 4, 6, 7, 8, 9}
COLOR_TYPES = {1, 5}


def _expected_formats(texture_type: int) -> set[int]:
    if texture_type == 2:
        return {83}
    if texture_type in SCALAR_TYPES:
        return {80}
    if texture_type in COLOR_TYPES:
        return {99 if texture_type == 1 else 98}
    return set()


def parse_rtdds(data: bytes) -> dict[str, Any]:
    """Parse one RTDDS value and validate every embedded DDS chain."""
    if len(data) < HEADER.size + TRAILER_BYTES:
        raise ValueError("rtdds record is too short")
    magic, width, height, flags, count = HEADER.unpack_from(data)
    if magic != MAGIC:
        raise ValueError("invalid RTDDS magic")
    if not width or not height or flags & ~3:
        raise ValueError("invalid RTDDS dimensions or flags")
    if not 1 <= count <= 9:
        raise ValueError("invalid RTDDS variant count")
    if data[-TRAILER_BYTES:] != hashlib.sha256(data[:-TRAILER_BYTES]).digest():
        raise ValueError("RTDDS SHA-256 trailer mismatch")

    cursor = HEADER.size
    variants = []
    seen = set()
    for _ in range(count):
        if cursor + VARIANT.size + 128 > len(data) - TRAILER_BYTES:
            raise ValueError("truncated RTDDS variant header")
        texture_type, dxgi, channel, dds_size = VARIANT.unpack_from(data, cursor)
        cursor += VARIANT.size
        if texture_type not in TYPE_NAMES:
            raise ValueError(f"unsupported texture role {texture_type}")
        if dxgi not in {80, 83, 98, 99}:
            raise ValueError(f"unsupported BC format {dxgi}")
        expected = 3 if texture_type == 8 and flags & 1 else 0
        if not flags & 2 and texture_type in {3, 4}:
            expected = 1 if texture_type == 3 else 2
        if channel != expected:
            raise ValueError("invalid source channel")
        if dxgi not in _expected_formats(texture_type):
            raise ValueError(f"{TYPE_NAMES[texture_type]} cannot use DXGI {dxgi}")
        identity = texture_type
        if identity in seen:
            raise ValueError("duplicate RTDDS variant")
        seen.add(identity)
        end = cursor + dds_size
        if end > len(data) - TRAILER_BYTES:
            raise ValueError("RTDDS variant exceeds record")
        info = inspect_dds(data[cursor:end], dxgi)
        if (info["width"], info["height"]) != (width, height):
            raise ValueError("DDS dimensions differ from RTDDS header")
        variants.append({"type": texture_type, "role": TYPE_NAMES[texture_type],
                         "dxgi": dxgi, "channel": channel, "dds_bytes": dds_size,
                         "mips": info["mips"]})
        cursor = end
    if cursor != len(data) - TRAILER_BYTES:
        raise ValueError("RTDDS has trailing bytes before SHA-256")
    return {"width": width, "height": height, "flags": flags,
            "has_alpha": bool(flags & 1), "grayscale": bool(flags & 2),
            "variants": variants, "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


def validate_player_package(project: Path) -> dict[str, Any]:
    """Validate project.rtp, project.rtp.shared and project.rtp.bin."""
    project = Path(project)
    root = json.loads(project.read_bytes())
    if root.get("player_texture_package") != 1:
        raise ValueError("not a version 1 Windows Player project")
    manifest = json.loads(Path(str(project) + ".shared").read_text(encoding="utf-8"))
    data = Path(str(project) + ".bin").read_bytes()
    entries = manifest.get("textures")
    if not isinstance(entries, list):
        raise ValueError("shared manifest has no textures array")
    valid, errors = [], []
    clouds = root.get("world", {}).get("atmosphere", {}).get("clouds", {})
    shelter = clouds.get("shelter_material_id", -1)
    shelter_name = None
    if shelter >= 0:
        materials = manifest.get("materials", {}).get("materials", [])
        field = next((m for m in materials if isinstance(m, dict) and m.get("id") == shelter), {})
        shelter_name = field.get("roughnessProperty", {}).get("texture")
        if not shelter_name or not field.get("roughnessTexChannel"):
            errors.append({"error": "shelter height map lacks a full-channel binding"})
    by_name: dict[str, tuple[int, int]] = {}
    intervals: dict[tuple[int, int], list[str]] = {}
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append({"index": index, "error": "texture entry is not an object"})
            continue
        name = str(entry.get("original_name", ""))
        fmt = str(entry.get("format", "")).lower()
        if not name:
            errors.append({"index": index, "error": "missing original_name"})
            continue
        if entry.get("mode", "path") != "embed":
            errors.append({"index": index, "error": "entry must be embedded"})
            continue
        try:
            offset, size = int(entry["offset"]), int(entry["size"])
            if offset < 0 or size <= 0 or offset + size > len(data):
                raise ValueError("RTDDS range is outside .bin")
            interval = (offset, size)
            previous = by_name.get(name)
            if previous is not None:
                raise ValueError("duplicate original_name")
            by_name[name] = interval
            intervals.setdefault(interval, []).append(name)
            if name == shelter_name and fmt == ".rtdds":
                raise ValueError("shelter height map requires lossless RGB bytes")
            if fmt != ".rtdds":
                if data[offset:offset + 8] == MAGIC:
                    raise ValueError("RTDDS payload marked as source")
                continue
            record = parse_rtdds(data[offset:offset + size])
            if (entry.get("width"), entry.get("height")) != (record["width"], record["height"]):
                raise ValueError("manifest dimensions differ from record")
            valid.append({"index": index, "name": name, "offset": offset,
                          "size": size, **record})
        except (KeyError, TypeError, ValueError, struct.error) as error:
            errors.append({"index": index, "name": name, "error": str(error)})
    if shelter_name and shelter_name not in by_name:
        errors.append({"error": "missing shelter height map"})
    cursor = min((off for off, size in intervals), default=len(data))
    for off, size in sorted(intervals):
        if off != cursor:
            errors.append({"offset": off, "error": "gap or overlap in texture tail"})
        cursor = off + size
    if cursor != len(data) or not valid:
        errors.append({"error": "incomplete BIN tail or no RTDDS records"})
    return {"project": str(project), "bin_bytes": len(data),
            "texture_entries": len(entries), "rtdds_entries": len(valid),
            "valid": not errors, "errors": errors, "entries": valid,
            "deduplicated_intervals": sum(1 for names in intervals.values() if len(names) > 1)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="Player .rtp file")
    args = parser.parse_args()
    try:
        report = validate_player_package(args.project)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(json.dumps({"valid": False, "errors": [{"error": str(error)}]},
                         ensure_ascii=False, indent=2))
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
