"""Audit and validate the content-addressed shared DDS cache.

The tool is intentionally independent of the Windows runtime.  It never
modifies cache files and can therefore be used in CI or before packaging.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
from typing import Iterable


DEFAULT_ROOT = (
    Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
    / "RayTrophi/TextureCache/v3"
)
KEY_RE = re.compile(r"^[0-9a-f]{64}$")
SUPPORTED = {80: "BC4", 83: "BC5", 98: "BC7", 99: "BC7"}


def cache_root(root: Path | None = None) -> Path:
    """Return the configured cache root without creating it."""
    if root is not None:
        return Path(root)
    configured = os.environ.get("RAYTROPHI_TEXTURE_CACHE")
    return Path(configured) if configured and Path(configured).is_absolute() else DEFAULT_ROOT


def mip_bytes(width: int, height: int, dxgi: int) -> int:
    if not (1 <= width <= 16384 and 1 <= height <= 16384):
        raise ValueError("dimensions")
    block = 8 if dxgi == 80 else 16
    total = 0
    while True:
        total += block * ((width + 3) // 4) * ((height + 3) // 4)
        if width == height == 1:
            return total
        width, height = max(1, width // 2), max(1, height // 2)


def inspect_dds(data: bytes, expected: int | None = None) -> dict:
    """Validate a complete, single-image DDS mip chain and return metadata."""
    if len(data) < 128:
        raise ValueError("short header")
    header = struct.unpack_from("<32I", data)
    if (data[:4], header[1], header[19], header[28]) != (
            b"DDS ", 124, 32, 0) or header[6] > 1 or not header[20] & 4:
        raise ValueError("header")
    code = data[84:88]
    start = 128
    if code == b"DX10":
        if len(data) < 148:
            raise ValueError("short DX10 header")
        fmt, dimension, flags, array_size, _ = struct.unpack_from("<5I", data, start)
        if dimension != 3 or flags & 4 or array_size != 1:
            raise ValueError("array or cube")
        start += 20
    else:
        fmt = {b"ATI1": 80, b"ATI2": 83, b"BC4U": 80, b"BC5U": 83}.get(code)
    if fmt not in SUPPORTED or (expected is not None and fmt != expected):
        raise ValueError("format")
    width, height = header[4], header[3]
    levels = []
    x, y = width, height
    while True:
        levels.append((x, y))
        if x == y == 1:
            break
        x, y = max(1, x // 2), max(1, y // 2)
    if len(levels) != (header[7] or 1):
        raise ValueError("mip count")
    payload = mip_bytes(width, height, fmt)
    if len(data) != start + payload:
        raise ValueError("mip payload")
    return {"format": SUPPORTED[fmt], "dxgi": fmt, "width": width,
            "height": height, "mips": len(levels), "bytes": len(data)}


def entry_paths(key: str, root: Path | None = None) -> tuple[Path, Path]:
    if not KEY_RE.fullmatch(key):
        raise ValueError("key must be 64 lowercase hexadecimal characters")
    folder = cache_root(root) / key[:2]
    return folder / f"{key}.dds", folder / f"{key}.dds.sha256"


def verify_entry(key: str, root: Path | None = None) -> dict:
    dds, sidecar = entry_paths(key, root)
    data = dds.read_bytes()
    info = inspect_dds(data)
    expected = hashlib.sha256(key.encode("ascii") + data).hexdigest()
    actual = sidecar.read_text(encoding="ascii")
    if actual != expected:
        raise ValueError("sidecar digest")
    return {"key": key, "dds_sha256": hashlib.sha256(data).hexdigest(), **info}


def iter_keys(root: Path | None = None) -> Iterable[str]:
    base = cache_root(root)
    if not base.is_dir():
        return ()
    return (p.stem for p in base.glob("[0-9a-f][0-9a-f]/*.dds")
            if KEY_RE.fullmatch(p.stem))


def audit(root: Path | None = None) -> dict:
    base = cache_root(root)
    valid, invalid = [], []
    for key in sorted(set(iter_keys(base))):
        try:
            valid.append(verify_entry(key, base))
        except (OSError, ValueError) as error:
            invalid.append({"key": key, "error": str(error)})
    by_digest = {}
    for item in valid:
        by_digest.setdefault(item["dds_sha256"], []).append(item["key"])
    duplicates = [keys for keys in by_digest.values() if len(keys) > 1]
    return {"root": str(base), "valid": len(valid), "invalid": len(invalid),
            "duplicates": duplicates, "entries": valid, "errors": invalid}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="cache root, or use environment/default")
    args = parser.parse_args()
    report = audit(args.root)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(bool(report["invalid"]))


if __name__ == "__main__":
    raise SystemExit(main())
