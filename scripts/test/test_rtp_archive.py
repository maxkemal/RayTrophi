"""Run directly with the same Blosc library as the PC Release."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rtp_archive as arc


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.project = self.root / "Dağ.rtp"
        self.archive = self.root / "test.rtpz"
        self.restored = self.root / "restored"
        self.codec = arc.Codec(arc.DLL)
        self.clip = "fx/dem/rubble.rtvfx"
        self.project.write_text(json.dumps(dict(has_geometry=True,
            audio={"assets": [{"path": "Dağ_audio/step.wav"}]}, game_design={
            "rules": [{"actions": [{"cache_asset": self.clip}]}]})), encoding="utf8")
        self.binary = self.root / "Dağ.rtp.bin"
        (self.root / "Dağ_audio").mkdir()
        (self.root / "Dağ_audio/step.wav").write_bytes(b"RIFF" + bytes(5000))
        self.binary.write_bytes(bytes(arc.BLOCK) + os.urandom(arc.BLOCK) + b"!")
        (self.root / self.clip).parent.mkdir(parents=True)
        (self.root / self.clip).write_bytes(b"RTVFX005" + bytes(8192))
        (self.root / "Dağ.rtp.shared").write_bytes(b"{}")
        (self.root / "Dağ.rtp.aux.json").write_bytes(b"{}")
        (self.root / "fx/dem/unused.rtvfx").write_bytes(b"unused")

    def test_exact_and_no_overwrite(self):
        entries = arc.pack(self.project, self.archive, self.codec)
        self.assertEqual(len(entries), 6)
        self.assertLess(self.archive.stat().st_size, self.binary.stat().st_size)
        self.assertEqual(entries, arc.unpack(self.archive, self.restored, self.codec))
        for row in entries:
            self.assertEqual((self.root / row["name"]).read_bytes(),
                             (self.restored / row["name"]).read_bytes())
        self.assertFalse((self.restored / "fx/dem/unused.rtvfx").exists())
        with self.assertRaises(FileExistsError):
            arc.unpack(self.archive, self.restored, self.codec)
        with self.assertRaises(ValueError):
            arc.pack(self.project, self.archive, self.codec)

    def test_damaged_archive_never_publishes(self):
        arc.pack(self.project, self.archive, self.codec)
        original = self.archive.read_bytes()
        for pos in (0, arc.HEADER.size, len(original)//2, -1):
            damaged = bytearray(original)
            damaged[pos] ^= 1
            self.archive.write_bytes(damaged)
            with self.assertRaises(ValueError):
                arc.unpack(self.archive, self.restored, self.codec)
            self.assertFalse(self.restored.exists())
        for damaged in (original[:-2], original + b"?"):
            self.archive.write_bytes(damaged)
            with self.assertRaises(ValueError):
                arc.process(self.archive, self.codec)

    def test_missing_and_invalid_names(self):
        for bad in ("Dağ_audio/../outside.wav", "fx/../out.rtvfx", "fx/aux.rtvfx", "fx/C:/evil.rtvfx",
                    "fx//bad.rtvfx", "fx/a\\b.rtvfx", "fx/./bad.rtvfx"):
            with self.assertRaises(ValueError):
                arc.pack(self.project, self.archive, self.codec, [bad])
        with self.assertRaises(FileNotFoundError):
            arc.pack(self.project, self.archive, self.codec, ["fx/missing.rtvfx"])
        self.assertFalse(self.archive.exists())


if __name__ == "__main__":
    unittest.main()
