"""Offline round-trip tests for the flipbook atlas packer."""

from pathlib import Path
import tempfile
import unittest
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from flipbook_atlas import LIGHT_DIRECTIONS, pack_flipbook


def _write_frames(root: Path, name: str, count: int, size=(5, 3)) -> list[Path]:
    paths = []
    for index in range(count):
        color = (index * 31 % 256, index * 47 % 256, index * 59 % 256, 255)
        path = root / f"{name}_{index:02d}.png"
        Image.new("RGBA", size, color).save(path)
        paths.append(path)
    return paths


class FlipbookAtlasTests(unittest.TestCase):
    def test_invalid_output_and_columns(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frames = _write_frames(root, "source", 2)
            with self.assertRaises(ValueError):
                pack_flipbook(frames, frames[0])
            with self.assertRaises(ValueError):
                pack_flipbook(frames, root / "out.png", columns=0)

    def test_roundtrip_default_sequence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            frames = _write_frames(tmp_path, "frame", 5)
            manifest = pack_flipbook(frames, tmp_path / "atlas.png", columns=2, padding=1)
            self.assertTrue(manifest["lossless"])
            with Image.open(tmp_path / "atlas.png") as atlas:
                for tile in manifest["tiles"]["default"]:
                    with Image.open(frames[tile["frame"]]) as source:
                        crop = atlas.crop((tile["x"], tile["y"], tile["x"] + 5, tile["y"] + 3))
                        self.assertEqual(crop.tobytes(), source.convert("RGBA").tobytes())

    def test_roundtrip_six_aligned_directions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            directions = {name: _write_frames(tmp_path, name, 3, (4, 4)) for name in LIGHT_DIRECTIONS}
            manifest = pack_flipbook([], tmp_path / "lights.png", columns=3, directions=directions)
            self.assertEqual(manifest["directions"], list(LIGHT_DIRECTIONS))
            self.assertEqual([tile["frame"] for tile in manifest["tiles"]["north"]], [0, 1, 2])
            self.assertEqual([tile["x"] for tile in manifest["tiles"]["north"]], [tile["x"] for tile in manifest["tiles"]["down"]])
            self.assertNotEqual([tile["y"] for tile in manifest["tiles"]["north"]], [tile["y"] for tile in manifest["tiles"]["down"]])

    def test_rejects_unaligned_direction_counts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            directions = {name: _write_frames(tmp_path, name, 2) for name in LIGHT_DIRECTIONS}
            directions["up"] = _write_frames(tmp_path, "up_short", 1)
            with self.assertRaisesRegex(ValueError, "same frame count"):
                pack_flipbook([], tmp_path / "bad.png", directions=directions)


if __name__ == "__main__":
    unittest.main()
