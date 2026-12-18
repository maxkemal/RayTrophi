"""Offline integration of the solver wire format, stepping, manifest and RTVFX003."""
import json
from pathlib import Path
import sys
import zlib

import numpy as np
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vfx"))
from solver_sequence import record
from bake_volume_library import HEADER


class Simulation:
    def __init__(self):
        self.version = 0
        self.live = False

    def step(self, dt):
        assert not self.live and dt == 1/60
        self.version += 1

    def effects(self, op, cfg):
        if op == "solver_capture":
            assert not self.live and cfg == {"domain": "Gas", "lane": "gas"}
            self.live = True
            return dict(**cfg, snapshot=self.version, version=self.version, count=512,
                        channels=["density", "temperature"], shape=[8, 8, 8],
                        voxel_m=.1, origin=[0, 0, 0], source="gpu_gas")
        assert self.live and cfg["snapshot"] == self.version
        if op == "solver_release":
            self.live = False
            return {"released": True}
        assert op == "solver_read" and cfg["offset"] == 0
        cells = np.full((512, 2), self.version * .25, dtype="<f4")
        return dict(**cfg, next=512, f32le_hex=cells.tobytes().hex())


def test_sequence(tmp_path):
    sim = Simulation()
    root = tmp_path / "job"
    summary = record(sim.step, sim.effects, "Gas", "gas", root, frames=2, dt=1/60,
                     bake_gas=True)
    assert not sim.live and sim.version == 2
    assert summary == json.loads((root / "manifest.json").read_text())
    data = (root / summary["package"]).read_bytes()
    magic, edge, frames, crc, columns, fmt, flags = HEADER.unpack_from(data)
    assert (magic, edge, frames, columns, fmt, flags) == (b"RTVFX003", 192, 80, 3, 0, 7)
    assert zlib.crc32(data[HEADER.size:]) == crc
    pixels = np.frombuffer(data, np.uint8, offset=HEADER.size).reshape(80, 2, 192, 576, 4)
    assert np.all(pixels[0, :, :, :192, 0] == 64)
    assert np.all(pixels[47, :, :, :192, 0] == 128)
    with unittest.TestCase().assertRaises(FileExistsError):
        record(sim.step, sim.effects, "Gas", "gas", root, frames=2, dt=1/60)
    assert sim.version == 2


def test_stalled_domain(tmp_path):
    sim = Simulation()
    sim.version = 1
    root = tmp_path / "job"
    with unittest.TestCase().assertRaisesRegex(ValueError, "did not advance"):
        record(lambda dt: None, sim.effects, "Gas", "gas", root, frames=2, dt=1/60)
    assert not sim.live and not (root / "manifest.json").exists()


if __name__ == "__main__":
    for test in (test_sequence, test_stalled_domain):
        with tempfile.TemporaryDirectory() as directory:
            test(Path(directory))
    print("solver sequence PASS")
