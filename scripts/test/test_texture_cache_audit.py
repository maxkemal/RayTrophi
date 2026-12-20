import hashlib
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from texture_cache_audit import audit, entry_paths, inspect_dds, mip_bytes


def make_dds(width=7, height=5, fmt=83):
    code = {80: b"ATI1", 83: b"BC5U"}[fmt]
    levels = 0
    x, y = width, height
    while True:
        levels += 1
        if x == y == 1:
            break
        x, y = max(1, x // 2), max(1, y // 2)
    header = bytearray(128)
    struct.pack_into("<4s6I", header, 0, b"DDS ", 124, 0xA1007,
                     height, width, 32, 0)
    struct.pack_into("<I", header, 28, levels)
    struct.pack_into("<II4s", header, 76, 32, 4, code)
    return bytes(header) + bytes(mip_bytes(width, height, fmt))


class TestTextureCacheAudit(unittest.TestCase):
    def test_validate_and_digest(self):
        key = hashlib.sha256(b"pixels|bc5|mip-v3").hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            dds, sidecar = entry_paths(key, Path(folder))
            dds.parent.mkdir(parents=True)
            data = make_dds()
            dds.write_bytes(data)
            sidecar.write_text(hashlib.sha256(key.encode() + data).hexdigest(),
                               encoding="ascii")
            report = audit(Path(folder))
            self.assertEqual(report["valid"], 1)
            self.assertEqual(report["invalid"], 0)
            self.assertEqual(report["entries"][0]["format"], "BC5")

    def test_invalid_sidecar_and_payload(self):
        key = "a" * 64
        with tempfile.TemporaryDirectory() as folder:
            dds, sidecar = entry_paths(key, Path(folder))
            dds.parent.mkdir(parents=True)
            data = make_dds()
            dds.write_bytes(data + b"x")
            sidecar.write_text("0" * 64, encoding="ascii")
            report = audit(Path(folder))
            self.assertEqual(report["valid"], 0)
            self.assertEqual(report["invalid"], 1)

    def test_only_identical_bytes_are_duplicates(self):
        with tempfile.TemporaryDirectory() as folder:
            for key in ("b" * 64, "c" * 64):
                dds, sidecar = entry_paths(key, Path(folder))
                dds.parent.mkdir(parents=True, exist_ok=True)
                data = make_dds(1, 1)
                dds.write_bytes(data)
                sidecar.write_text(hashlib.sha256(key.encode() + data).hexdigest(),
                                   encoding="ascii")
            report = audit(Path(folder))
            self.assertEqual(len(report["duplicates"]), 1)
            changed = data[:-1] + b"x"
            dds.write_bytes(changed)
            self.assertEqual(audit(Path(folder))["invalid"], 1)
            sidecar.write_text(hashlib.sha256(key.encode() + changed).hexdigest(),
                               encoding="ascii")
            self.assertEqual(audit(Path(folder))["duplicates"], [])

    def test_mip_layout(self):
        self.assertEqual(inspect_dds(make_dds(1, 1), 83)["mips"], 1)


if __name__ == "__main__":
    unittest.main()
