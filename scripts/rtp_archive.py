"""Lossless, offline storage of an RTP file set. Restore before opening in the engine."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import tempfile
import time
import zlib


MAGIC = b"RTPACK01"
BLOCK = 1 << 20
HEADER = struct.Struct("<8sI32s")
CHUNK = struct.Struct("<III")  # stored bytes, stored CRC, decoded CRC
DLL = Path(__file__).resolve().parents[1] / "x64/Release/blosc.dll"
SIDECARS = ("", ".bin", ".shared", ".aux.json")


class Codec:
    def __init__(self, library):
        self.lib = ct.CDLL(str(library))
        i, p, n = ct.c_int, ct.c_void_p, ct.c_size_t
        self.lib.blosc_compress_ctx.argtypes = [i, i, n, n, p, p, n, ct.c_char_p, n, i]
        self.lib.blosc_cbuffer_validate.argtypes = [p, n, ct.POINTER(n)]
        self.lib.blosc_decompress_ctx.argtypes = [p, p, n, i]
        self.buffer = ct.create_string_buffer(BLOCK + 16)

    def encode(self, data, binary):
        size = self.lib.blosc_compress_ctx(1, int(binary), 4, len(data), data, self.buffer,
                                           len(self.buffer), b"lz4", 0, 1)
        if size <= 0:
            raise ValueError("Blosc compression failed")
        return self.buffer[:size] if size < len(data) else data

    def decode(self, data, expected):
        if len(data) == expected:
            return data
        size = ct.c_size_t()
        if (len(data) < 16 or self.lib.blosc_cbuffer_validate(data, len(data), ct.byref(size))
                or size.value != expected):
            raise ValueError("invalid Blosc block")
        if self.lib.blosc_decompress_ctx(data, self.buffer, expected, 1) != expected:
            raise ValueError("Blosc decompression failed")
        return self.buffer[:expected]


def references(value):
    if isinstance(value, list):
        for item in value:
            yield from references(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            if key == "cache_asset" and item:
                if not isinstance(item, str):
                    raise ValueError("invalid cache_asset")
                yield item
            else:
                yield from references(item)


def validate(entries):
    if not isinstance(entries, list) or not entries:
        raise ValueError("empty file table")
    seen = set()
    for entry in entries:
        if (not isinstance(entry, dict) or not isinstance(entry.get("name"), str)
                or type(entry.get("size")) is not int or entry["size"] < 0):
            raise ValueError("invalid file table")
        name = entry["name"]
        if not seen:
            if not name.lower().endswith(".rtp") or "/" in name:
                raise ValueError("expected RTP first")
            project = name
        audio = (name.startswith(project[:-4] + "_audio/") and
                 Path(name).suffix.lower() in {".wav", ".ogg", ".mp3", ".flac"})
        clip = (re.fullmatch(r"fx/[a-zA-Z0-9_./-]+\.rtvfx", name) and
                ".." not in name and len(name) <= 240)
        if not audio and not clip and name not in {project + ext for ext in SIDECARS}:
            raise ValueError("unexpected archive member")
        if name.casefold() in seen:
            raise ValueError("duplicate member")
        for part in name.split("/"):
            if (not part or part.endswith((" ", ".")) or re.search(r'[\\:*?"<>|\x00-\x1f]', part)
                    or re.fullmatch(r"(?i:con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])",
                                    part.split(".")[0].rstrip())):
                raise ValueError("unsafe path")
        seen.add(name.casefold())


def exact(f, count):
    data = f.read(count)
    if len(data) != count:
        raise ValueError("truncated archive or source")
    return data


def process(archive, codec, output=None):
    with archive.open("rb") as src:
        magic, length, digest = HEADER.unpack(exact(src, HEADER.size))
        if magic != MAGIC or not 0 < length <= BLOCK:
            raise ValueError("invalid archive header")
        table = exact(src, length)
        if hashlib.sha256(table).digest() != digest:
            raise ValueError("file table checksum")
        entries = json.loads(table)
        validate(entries)
        for entry in entries:
            dest = None
            if output is not None:
                path = output / entry["name"]
                path.parent.mkdir(parents=True, exist_ok=True)
                dest = path.open("xb")
            try:
                digest = hashlib.sha256()
                for pos in range(0, entry["size"], BLOCK):
                    raw = min(BLOCK, entry["size"] - pos)
                    length, stored_crc, raw_crc = CHUNK.unpack(exact(src, CHUNK.size))
                    if not 0 < length <= raw:
                        raise ValueError("bad block size")
                    data = exact(src, length)
                    if zlib.crc32(data) != stored_crc:
                        raise ValueError("stored block CRC")
                    decoded = codec.decode(data, raw)
                    if zlib.crc32(decoded) != raw_crc:
                        raise ValueError("decoded block CRC")
                    digest.update(decoded)
                    if dest:
                        dest.write(decoded)
                if exact(src, 32) != digest.digest():
                    raise ValueError("member SHA-256 mismatch")
            finally:
                if dest:
                    dest.close()
        if src.read(1):
            raise ValueError("unexpected trailing bytes")
        return entries


def pack(project, archive, codec, clips=()):
    project = project.resolve(strict=True)
    root = project.parent
    if archive.exists() or archive.suffix.lower() != ".rtpz":
        raise ValueError("choose a new .rtpz archive")
    metadata = project.read_bytes()
    doc = json.loads(metadata)
    names = [project.name + ext for ext in SIDECARS if (root / (project.name + ext)).is_file()]
    if doc.get("has_geometry") and project.name + ".bin" not in names:
        raise ValueError("missing project binary")
    names.extend(sorted(set(references(doc.get("game_design"))) | set(clips)))
    audio = {item["path"].replace("\\", "/") for item in doc.get("audio", {}).get("assets", [])
             if item.get("path")}
    names.extend(sorted(name for name in audio if name.startswith(project.stem + "_audio/")))
    entries = [dict(name=name, size=0) for name in names]
    validate(entries)
    stamps = {}
    for entry in entries:
        path = root / entry["name"]
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError("expected regular project file")
        stat = path.stat()
        stamps[path] = (stat.st_size, stat.st_mtime_ns)
        entry["size"] = stat.st_size
    table = json.dumps(entries, ensure_ascii=False).encode()
    if len(table) > BLOCK:
        raise ValueError("file table too large")
    with tempfile.TemporaryDirectory(dir=archive.parent) as tmp:
        partial = Path(tmp) / "archive.part"
        with partial.open("xb") as dest:
            dest.write(HEADER.pack(MAGIC, len(table), hashlib.sha256(table).digest()))
            dest.write(table)
            for entry in entries:
                path = root / entry["name"]
                start = dest.tell()
                digest = hashlib.sha256()
                with path.open("rb") as src:
                    compressed_clip = False
                    if entry["name"].startswith("fx/"):
                        magic = exact(src, 8)
                        if magic not in (b"RTVFX004", b"RTVFX005"):
                            raise ValueError(f"expected project clip: {path}")
                        compressed_clip = magic == b"RTVFX005"
                        src.seek(0)
                    for pos in range(0, entry["size"], BLOCK):
                        data = exact(src, min(BLOCK, entry["size"] - pos))
                        digest.update(data)
                        stored = data
                        if not compressed_clip:
                            stored = codec.encode(data, path.suffix.lower() in (".bin", ".rtvfx", ".wav"))
                        dest.write(CHUNK.pack(len(stored), zlib.crc32(stored), zlib.crc32(data)))
                        dest.write(stored)
                dest.write(digest.digest())
                print(entry["name"], entry["size"], dest.tell() - start, flush=True)
        process(partial, codec)
        if project.read_bytes() != metadata:
            raise ValueError("project changed during packing")
        for path, stamp in stamps.items():
            stat = path.stat()
            if (stat.st_size, stat.st_mtime_ns) != stamp:
                raise ValueError("source changed during packing")
        os.link(partial, archive)
    return entries


def unpack(archive, folder, codec):
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(folder)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        staging = Path(tmp) / "project"
        staging.mkdir()
        entries = process(archive, codec, staging)
        staging.rename(folder)
        return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blosc", type=Path, default=DLL)
    commands = parser.add_subparsers(dest="mode", required=True)
    create = commands.add_parser("pack")
    create.add_argument("project", type=Path)
    create.add_argument("archive", type=Path)
    create.add_argument("--clip", action="append", default=[], help="extra relative fx/...rtvfx")
    restore = commands.add_parser("unpack")
    restore.add_argument("archive", type=Path)
    restore.add_argument("folder", type=Path)
    commands.add_parser("verify").add_argument("archive", type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    codec = Codec(args.blosc)
    if args.mode == "pack":
        entries = pack(args.project, args.archive, codec, args.clip)
    elif args.mode == "unpack":
        entries = unpack(args.archive, args.folder, codec)
    else:
        entries = process(args.archive, codec)
    print(args.mode, sum(e["size"] for e in entries), args.archive.stat().st_size,
          round(time.perf_counter() - start, 3), "s")


if __name__ == "__main__":
    main()
