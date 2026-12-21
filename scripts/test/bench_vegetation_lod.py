"""Read-only IPC benchmark for vegetation geometry and impostor silhouettes.

The same seed is built with every quality exposed by vegetation.parameters.
No asset, scene, or project file is written. Pillow is used only to decode the
returned impostor PNG in memory.
"""

from __future__ import annotations

import io
import json
import math
import sys
from typing import Any

from PIL import Image

from rt_ipc import RtIpc


SPECIES = ("English Oak", "Scots Pine", "Weeping Willow",
           "Daisy", "Compact Boxwood", "Flat Lawn", "Sword Fern")
SEED = 42
MASK_SIZE = 128


def _mask(alpha: Image.Image, relative_span: float, dx: float, dy: float) -> Image.Image:
    if relative_span <= 0:
        raise AssertionError("impostor span ratio must be positive")
    side = max(1, round(MASK_SIZE * relative_span))
    resized = alpha.resize((side, side), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (MASK_SIZE, MASK_SIZE), 0)
    canvas.paste(resized, (round((MASK_SIZE - side) / 2 + MASK_SIZE * dx),
                           round((MASK_SIZE - side) / 2 - MASK_SIZE * dy)))
    return canvas.point(lambda value: 255 if value >= 16 else 0)


def _iou(left: Image.Image, right: Image.Image) -> float:
    a = list(left.getdata())
    b = list(right.getdata())
    intersection = sum(x and y for x, y in zip(a, b))
    union = sum(x or y for x, y in zip(a, b))
    return intersection / union if union else 1.0


def _synthetic_checks() -> None:
    left = Image.new("L", (MASK_SIZE, MASK_SIZE), 0)
    right = Image.new("L", (MASK_SIZE, MASK_SIZE), 0)
    for image, box in ((left, (32, 32, 96, 96)), (right, (32, 32, 96, 96))):
        image.paste(255, box)
    assert _iou(left, right) == 1.0
    right.paste(0, (64, 32, 96, 96))
    assert 0.0 < _iou(left, right) < 1.0
    tile = Image.new("L", (160, 160), 255)
    assert _iou(_mask(tile, 1, 0, 0), _mask(tile, 0.5, 0, 0)) == 0.25
    assert _iou(_mask(tile, 0.5, -0.25, 0), _mask(tile, 0.5, 0.25, 0)) == 0


def _quality_fields(client: RtIpc, species: str) -> list[str]:
    schema = client.call("vegetation.parameters", species=species)
    for field in schema["parameters"]:
        if field["name"] == "meshQuality":
            return list(field.get("available", field.get("choices", [])))
    return []


def _record(client: RtIpc, species: str, quality: str) -> dict[str, Any]:
    result = client.call(
        "vegetation.build",
        species=species,
        parameters={"seed": SEED, "meshQuality": quality},
        save=False,
        preview={"impostor": True, "atlas": True, "yaw": 0},
    )
    stats = result["stats"]
    impostor = result["impostor"]
    atlas = impostor["atlas"]
    physical_span = float(impostor["span_m"])
    alpha = Image.open(io.BytesIO(bytes.fromhex(atlas["png_hex"]))).getchannel("A")
    size = atlas["tile_px"]
    assert atlas["yaw_step"] == 45 and alpha.size == (4 * size, 2 * size)
    tiles = [alpha.crop((x, y, x + size, y + size))
             for y in (0, size) for x in range(0, 4 * size, size)]
    assert all(tile.getbbox() for tile in tiles), (species, quality, "empty direction")
    return {
        "species": species,
        "seed": SEED,
        "quality": quality,
        "triangles": int(stats["triangles"]),
        "mesh_bytes": int(stats["mesh_bytes"]),
        "build_ms": float(stats["build_ms"]),
        "physical_span_m": physical_span,
        "impostor_index": int(impostor["index"]),
        "impostor_views": int(impostor["views"]),
        "center_m": atlas["center_m"],
        "_tiles": tiles,
        "_span": physical_span,
    }


def main() -> None:
    _synthetic_checks()
    client = RtIpc()
    records: list[dict[str, Any]] = []
    skipped: dict[str, str] = {}
    for species in SPECIES:
        try:
            qualities = _quality_fields(client, species)
            if not qualities:
                skipped[species] = "meshQuality unavailable"
                continue
            for quality in qualities:
                records.append(_record(client, species, quality))
        except Exception as error:
            skipped[species] = str(error)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(record["species"], []).append(record)
    output: dict[str, Any] = {"seed": SEED, "mask_size": MASK_SIZE, "records": [], "skipped": skipped}
    for species, entries in grouped.items():
        reference = next((entry for entry in entries if entry["quality"] == "reference"), None)
        if reference is None:
            skipped[species] = "Missing reference mesh"
            continue
        # Preserve the root's location even when simplification shifts the bounds centre.
        offsets = [tuple(a - b for a, b in zip(e["center_m"], reference["center_m"]))
                   for e in entries]
        span = max(e["_span"] + 2 * max(math.hypot(x, z), abs(y))
                   for e, (x, y, z) in zip(entries, offsets))
        masks = [_mask(tile, reference["_span"] / span, 0, 0) for tile in reference["_tiles"]]
        for entry, (dx, dy, dz) in zip(entries, offsets):
            entry["triangle_ratio_vs_reference"] = entry["triangles"] / reference["triangles"]
            entry["mesh_bytes_ratio_vs_reference"] = (
                entry["mesh_bytes"] / reference["mesh_bytes"]
                if reference["mesh_bytes"] else None
            )
            scores = []
            for i, tile in enumerate(entry.pop("_tiles")):
                angle = math.radians(i * 45)
                x = dx * math.cos(angle) - dz * math.sin(angle)
                mask = _mask(tile, entry["_span"] / span, x / span, dy / span)
                scores.append(_iou(mask, masks[i]))
            entry["silhouette_iou_vs_reference"] = scores[0]
            entry["iou_by_yaw"] = scores
            entry["mean_iou"] = sum(scores) / len(scores)
            entry["worst_yaw_deg"] = 45 * scores.index(min(scores))
            entry["min_iou"] = min(scores)
            entry.pop("_span", None)
            output["records"].append(entry)
    print(json.dumps(output, sort_keys=True))
    if skipped or not records:
        sys.exit(1)


if __name__ == "__main__":
    main()
