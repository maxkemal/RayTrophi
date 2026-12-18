"""Pack lossless RGBA flipbook frames into a tiled PNG atlas.

This module deliberately has no engine dependencies.  A manifest sits next to
the atlas and describes the tile grid, frame order, and optional six-direction
lighting set so offline tools and runtime importers can share one contract.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from PIL import Image


LIGHT_DIRECTIONS = ("north", "east", "south", "west", "up", "down")
MANIFEST_VERSION = 1


def _frames(value: Iterable[str | Path]) -> list[Path]:
    paths = [Path(item) for item in value]
    if not paths:
        raise ValueError("a flipbook needs at least one frame")
    return paths


def _read_rgba(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGBA")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _grid(count: int, columns: int | None) -> tuple[int, int]:
    cols = count if columns is None else columns
    if cols < 1:
        raise ValueError("columns must be positive")
    return cols, (count + cols - 1) // cols


def pack_flipbook(
    frames: Iterable[str | Path],
    output_png: str | Path,
    *,
    columns: int | None = None,
    padding: int = 0,
    directions: Mapping[str, Iterable[str | Path]] | None = None,
    manifest_path: str | Path | None = None,
) -> dict:
    """Pack frames and return the manifest dictionary.

    ``directions`` is optional; when supplied it must contain exactly the six
    names in :data:`LIGHT_DIRECTIONS`, with equal frame counts and dimensions.
    The frame index is aligned across directions in the manifest.  Direction
    blocks are laid out consecutively in the atlas, each with the same grid.
    """
    if padding < 0:
        raise ValueError("padding cannot be negative")
    output = Path(output_png)
    manifest_file = Path(manifest_path) if manifest_path else output.with_suffix(".json")
    if output.resolve() == manifest_file.resolve():
        raise ValueError("atlas and manifest must have distinct paths")
    if directions is None:
        sequences = {"default": _frames(frames)}
        direction_names = ["default"]
    else:
        supplied = set(directions)
        expected = set(LIGHT_DIRECTIONS)
        if supplied != expected:
            raise ValueError("directions must contain north, east, south, west, up, down")
        sequences = {name: _frames(directions[name]) for name in LIGHT_DIRECTIONS}
        direction_names = list(LIGHT_DIRECTIONS)

    frame_count = len(next(iter(sequences.values())))
    if any(len(sequence) != frame_count for sequence in sequences.values()):
        raise ValueError("all lighting directions must have the same frame count")

    first = _read_rgba(next(iter(sequences.values()))[0])
    width, height = first.size
    for sequence in sequences.values():
        for path in sequence:
            if path.resolve() in (output.resolve(), manifest_file.resolve()):
                raise ValueError("cannot overwrite an input frame")
            with _read_rgba(path) as image:
                if image.size != (width, height):
                    raise ValueError(f"frame dimensions differ: {path}")

    tile_columns, rows_per_direction = _grid(frame_count, columns)
    stride_x, stride_y = width + padding, height + padding
    atlas_width = tile_columns * stride_x - padding
    atlas_height = len(direction_names) * rows_per_direction * stride_y - padding
    atlas = Image.new("RGBA", (atlas_width, atlas_height), (0, 0, 0, 0))
    tiles: dict[str, list[dict[str, int]]] = {}
    for direction_index, name in enumerate(direction_names):
        tiles[name] = []
        base_row = direction_index * rows_per_direction
        for frame_index, path in enumerate(sequences[name]):
            col, row = frame_index % tile_columns, frame_index // tile_columns
            x, y = col * stride_x, (base_row + row) * stride_y
            with _read_rgba(path) as image:
                atlas.paste(image, (x, y))
            tiles[name].append({"frame": frame_index, "x": x, "y": y, "width": width, "height": height})

    output.parent.mkdir(parents=True, exist_ok=True)
    atlas.save(output, format="PNG", compress_level=9)
    manifest = {
        "schema": "raytrophi.flipbook_atlas",
        "version": MANIFEST_VERSION,
        "atlas": output.name,
        "atlas_sha256": _sha256(output),
        "pixel_format": "RGBA8",
        "lossless": True,
        "tile": {"width": width, "height": height, "padding": padding},
        "grid": {"columns": tile_columns, "rows_per_direction": rows_per_direction},
        "frame_count": frame_count,
        "directions": direction_names,
        "tiles": tiles,
    }
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _parse_direction(value: str) -> tuple[str, list[Path]]:
    name, separator, raw = value.partition("=")
    if not separator or name not in LIGHT_DIRECTIONS:
        raise argparse.ArgumentTypeError("direction must be NAME=DIR (six canonical names)")
    directory = Path(raw)
    paths = sorted(path for path in directory.iterdir() if path.suffix.lower() == ".png")
    return name, paths


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", nargs="*", type=Path)
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--columns", type=int)
    parser.add_argument("--padding", type=int, default=0)
    parser.add_argument("--direction", action="append", type=_parse_direction, metavar="NAME=DIR")
    args = parser.parse_args()
    if args.direction:
        if args.frames:
            parser.error("frames cannot be combined with --direction")
        directions = dict(args.direction)
        if len(args.direction) != 6 or set(directions) != set(LIGHT_DIRECTIONS):
            parser.error("provide --direction once for each of the six lighting directions")
        pack_flipbook([], args.output, columns=args.columns, padding=args.padding, directions=directions)
    else:
        pack_flipbook(args.frames, args.output, columns=args.columns, padding=args.padding)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
