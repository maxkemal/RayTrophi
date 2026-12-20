"""Offline checks for the built-in VFX card atlas.

The atlas is deliberately checked without Studio or a C++ build.  Its JSON
must remain a lossless, small view of all library cards: card actions
are compared as JSON objects, rather than being reconstructed by the test.
"""
from __future__ import annotations

import hashlib
import json
import re
import statistics
import struct
import zlib
from pathlib import Path

from test_vfx_library import source_json


ROOT = Path(__file__).resolve().parents[2]
ATLAS_DIR = ROOT / "RayTrophiStudio" / "assets" / "ui" / "vfx"
CARDS_JSON = ATLAS_DIR / "cards.json"
CARDS_PNG = ATLAS_DIR / "cards.png"
TILE_WIDTH = 192
TILE_HEIGHT = 108
COLUMNS = 3
ROWS = 66
TILE_COUNT = COLUMNS * ROWS
LIBRARY_CARDS = 60


def fail(message: str) -> None:
    raise AssertionError(message)


def png_rgb(path: Path) -> tuple[int, int, bytes]:
    """Read an 8-bit RGB/RGBA PNG using only the Python standard library."""
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        fail(f"not a PNG: {path}")
    offset = 8
    width = height = bit_depth = color_type = None
    compressed = bytearray()
    while offset < len(data):
        length = struct.unpack(">I", data[offset:offset + 4])[0]
        kind = data[offset + 4:offset + 8]
        payload = data[offset + 8:offset + 8 + length]
        offset += length + 12
        if kind == b"IHDR":
            width, height, bit_depth, color_type, compression, filtering, interlace = struct.unpack(
                ">IIBBBBB", payload
            )
            if bit_depth != 8 or color_type not in (2, 6) or compression or filtering or interlace:
                fail("cards.png must be a non-interlaced 8-bit RGB/RGBA PNG")
        elif kind == b"IDAT":
            compressed.extend(payload)
        elif kind == b"IEND":
            break
    if width is None or height is None:
        fail("cards.png has no IHDR")
    channels = 3 if color_type == 2 else 4
    stride = width * channels
    raw = zlib.decompress(bytes(compressed))
    if len(raw) != (stride + 1) * height:
        fail("cards.png has an unexpected scanline size")
    rows: list[bytearray] = []
    cursor = 0
    for _ in range(height):
        filter_type = raw[cursor]
        cursor += 1
        current = bytearray(raw[cursor:cursor + stride])
        cursor += stride
        previous = rows[-1] if rows else bytearray(stride)
        for index in range(stride):
            left = current[index - channels] if index >= channels else 0
            up = previous[index]
            up_left = previous[index - channels] if index >= channels else 0
            if filter_type == 1:
                current[index] = (current[index] + left) & 255
            elif filter_type == 2:
                current[index] = (current[index] + up) & 255
            elif filter_type == 3:
                current[index] = (current[index] + ((left + up) // 2)) & 255
            elif filter_type == 4:
                estimate = left + up - up_left
                pa, pb, pc = abs(estimate - left), abs(estimate - up), abs(estimate - up_left)
                predictor = left if pa <= pb and pa <= pc else up if pb <= pc else up_left
                current[index] = (current[index] + predictor) & 255
            elif filter_type != 0:
                fail(f"unsupported PNG filter {filter_type}")
        rows.append(current)
    return width, height, b"".join(rows)


def tile_pixels(width: int, pixels: bytes, index: int, channels: int) -> bytes:
    x = (index % COLUMNS) * TILE_WIDTH
    y = (index // COLUMNS) * TILE_HEIGHT
    stride = width * channels
    return b"".join(
        pixels[(y + row) * stride + x * channels:(y + row) * stride + (x + TILE_WIDTH) * channels]
        for row in range(TILE_HEIGHT)
    )


def silhouette(tile: bytes, channels: int) -> set[int]:
    # Estimate the neutral background separately per scanline to discount the floor.
    mask = set()
    for y in range(TILE_HEIGHT):
        start = y * TILE_WIDTH * channels
        row = [max(tile[i:i + 3]) for i in range(start, start + TILE_WIDTH * channels, channels)]
        cutoff = statistics.median(row) + 24
        mask.update(y * TILE_WIDTH + x for x, value in enumerate(row) if value > cutoff)
    return mask


def main() -> None:
    if not CARDS_JSON.is_file() or not CARDS_PNG.is_file():
        fail(f"missing VFX atlas assets under {ATLAS_DIR}")
    document = json.loads(CARDS_JSON.read_text(encoding="utf-8"))
    cards = document.get("cards") if isinstance(document, dict) else None
    if not isinstance(cards, list) or len(cards) != ROWS:
        fail(f"cards.json must contain exactly {ROWS} cards")

    library = source_json()
    by_id = {item["id"]: item for item in library}
    if len(library) != ROWS or len(by_id) != ROWS:
        fail(f"VFX library must contain exactly {ROWS} unique entries")
    ui_source = (ROOT / "RayTrophiStudio" / "source" / "src" / "UI" /
                 "VfxLibraryCards.inl").read_text(encoding="utf-8")
    hidden_match = re.search(r"hidden\s*=\s*\{(.*?)\};", ui_source, flags=re.DOTALL)
    if not hidden_match:
        fail("VfxLibraryCards.inl must declare the six legacy hidden IDs")
    hidden = set(re.findall(r'"([a-z0-9_.-]+)"', hidden_match.group(1)))
    if len(hidden) != 6 or not hidden.issubset(by_id):
        fail("hidden legacy IDs must contain exactly six library IDs")
    expected_set = set(by_id) - hidden
    if len(expected_set) != LIBRARY_CARDS:
        fail("visible VFX catalog must contain exactly 60 IDs")
    if any(identifier + "_v2" not in by_id for identifier in hidden):
        fail("each hidden legacy ID must retain a visible _v2 replacement")
    if any(token in ui_source for token in ('"ICON"', "artwork(", "scaleKeys", "card.palette")):
        fail("legacy ICON fallback label must be removed from the card UI")
    clip_source = (ROOT / "RayTrophiStudio" / "source" / "src" / "UI" /
                   "VfxClipPreview.inl").read_text(encoding="utf-8")
    if ("projectClipFrame" not in clip_source or
            "std::array<CardAtlas::PreviewFrame, 3>" not in clip_source or
            "for (size_t i = 0; i < frames.size(); ++i)" not in clip_source):
        fail("project clip previews must retain their dynamic three-frame sampling")
    if not all(token in ui_source for token in ("std::array<CardAtlas::PreviewFrame, 3>",
                                                "refreshClipPreview(card)", "cardAtlas.drawFrames(")):
        fail("cards must retain storage for three project clip preview frames")
    if document.get("version") != 1 or len(document.get("renderer", "")) != 64:
        fail("invalid card renderer version")
    png = CARDS_PNG.read_bytes()
    if len(png) != document.get("png_bytes") or hashlib.sha256(png).hexdigest() != document.get("sha256"):
        fail("PNG does not match manifest")
    seen: set[str] = set()
    for card in cards:
        if not isinstance(card, dict) or set(card) != {"id", "times", "poster", "action"}:
            fail("each card must contain only id, times, poster and action")
        identifier = card["id"]
        if not isinstance(identifier, str) or identifier in seen:
            fail(f"duplicate or invalid card id: {identifier!r}")
        seen.add(identifier)
        if identifier not in by_id:
            fail(f"unexpected card id: {identifier}")
        if card["action"] != by_id[identifier]["preset"]["actions"][0]:
            fail(f"card action differs from source action: {identifier}")
        times = card["times"]
        if (not isinstance(times, list) or len(times) != 3 or
                any(not isinstance(value, (int, float)) for value in times) or
                not 0 <= times[0] < times[1] < times[2]):
            fail(f"{identifier}: expected three increasing times in seconds")
        if not isinstance(card["poster"], int) or not 0 <= card["poster"] <= 2:
            fail(f"{identifier}: poster must be 0, 1 or 2")

    if seen != set(by_id):
        fail("atlas must contain every library ID exactly once")
    for card in cards:
        layers = [layer["action"] for layer in card["action"]["layers"]]
        for time in card["times"]:
            if not any(0 <= time - a.get("delay_s", 0) < a["duration_s"] for a in layers):
                fail(f"{card['id']}: no active layers at {time}s")

    width, height, pixels = png_rgb(CARDS_PNG)
    if (width, height) != (COLUMNS * TILE_WIDTH, ROWS * TILE_HEIGHT):
        fail(f"cards.png must be {COLUMNS * TILE_WIDTH}x{ROWS * TILE_HEIGHT}, got {width}x{height}")
    channels = 4 if len(pixels) == width * height * 4 else 3
    if len(pixels) not in (width * height * 3, width * height * 4):
        fail("cards.png pixel payload is malformed")
    tiles = [tile_pixels(width, pixels, index, channels) for index in range(TILE_COUNT)]
    if len(set(tiles)) != TILE_COUNT:
        fail("duplicate tiles across library cards")
    masks = [silhouette(tile, channels) for tile in tiles]
    if not all(masks):
        fail("frame with no visible foreground")
    positions = {card["id"]: i * COLUMNS for i, card in enumerate(cards)}
    for base in sorted(hidden):
        before = positions[base]
        after = positions[base + "_v2"]
        overlap = area = 0
        for frame in range(COLUMNS):
            a, b = masks[before + frame], masks[after + frame]
            overlap += len(a & b)
            area += len(a | b)
        difference = 1 - overlap / area
        print(f"{base}: silhouette difference {difference:.1%}")
        if difference < .2:
            fail(f"{base}: review near-identical variant frames")
    print("PASS VFX card atlas (66 cards, 60 visible, 198 distinct tiles, six legacy replacements)")


if __name__ == "__main__":
    main()
