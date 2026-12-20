"""Offline contract tests for the GPU solver RTVFX003 recorder."""

import importlib.util
import sys
import tempfile
import unittest
import zlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
VFX = ROOT / "scripts" / "vfx"


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sys.path.insert(0, str(VFX))
LIBRARY = _load_module("bake_volume_library", VFX / "bake_volume_library.py")
BAKE = _load_module("gpu_solver_bake", VFX / "gpu_solver_bake.py")


class GpuSolverBakeTests(unittest.TestCase):
    tile = 64
    frames = 80
    columns = 3
    layers = 2
    column_bytes = 8 * tile ** 2
    domain = "gas"

    def _template(self):
        payload = bytearray()
        for frame in range(self.frames):
            for row in range(self.tile):
                for column in range(self.columns):
                    payload.extend(bytes([frame * 3 + column]) * (8 * self.tile))
        header = LIBRARY.header(self.tile, payload, compressed=True)
        return header + payload

    def _result(self, step, payload=None, **overrides):
        if payload is None:
            payload = bytes([0xA0 + step]) * self.column_bytes
        result = {
            "domain": self.domain,
            "tile": self.tile,
            "format": "bc7",
            "version": step,
            "shape": [8, 8, 8],
            "origin": [0.0, 1.0, 2.0],
            "voxel_m": 0.25,
            "source": "gpu_gas",
            "payload_hex": payload.hex(),
            "crc32": zlib.crc32(payload),
            "bytes": len(payload),
        }
        result.update(overrides)
        return result

    def _record(self, output, *, column=1, step_result=None, progress=None, cancelled=None):
        steps = []
        calls = []

        def step(dt):
            steps.append(dt)
            return len(steps)

        def effects(name, config):
            calls.append((name, config))
            index = len(calls) - 1
            return (step_result or self._result(index))

        BAKE.record(
            step,
            effects,
            self.domain,
            output,
            template=self._template_path,
            column=column,
            dt=1 / 60,
            density_scale=1.25,
            heat_scale=0.75,
            emission_scale=1.5,
            progress=progress,
            cancelled=cancelled,
        )
        return steps, calls

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self._template_path = root / "template.rtvfx"
        self._template_path.write_bytes(self._template())

    def tearDown(self):
        self.temp.cleanup()

    def test_replaces_nonzero_column_row_wise_and_preserves_loop_rows(self):
        output = Path(self.temp.name) / "baked.rtvfx"
        progress = []
        steps, calls = self._record(output, column=1, progress=lambda done, total: progress.append((done, total)))

        blob = output.read_bytes()
        header_size = LIBRARY.HEADER.size
        payload = blob[header_size:]
        stride = 8 * self.tile
        for frame in range(48):
            for row in range(self.tile):
                base = (frame * self.tile + row) * 3 * stride
                expected = (bytes([frame * 3]) * stride +
                            bytes([0xA0 + frame]) * stride +
                            bytes([frame * 3 + 2]) * stride)
                self.assertEqual(payload[base:base + 3 * stride], expected)
        self.assertEqual(payload[48 * self.columns * self.column_bytes:],
                         self._template()[header_size + 48 * self.columns * self.column_bytes:])
        self.assertEqual(len(steps), 48)
        self.assertTrue(all(value == 1 / 60 for value in steps))
        self.assertEqual(calls[0][0], "solver_bake")
        self.assertEqual(calls[0][1], {
            "domain": self.domain,
            "tile": self.tile,
            "format": "bc7",
            "density_scale": 1.25,
            "heat_scale": 0.75,
            "emission_scale": 1.5,
        })
        self.assertEqual(progress[-1], (48, 48))
        self.assertEqual(int.from_bytes(blob[16:20], "little"), zlib.crc32(payload))

    def test_malformed_result_is_rejected(self):
        output = Path(self.temp.name) / "bad.rtvfx"
        with self.assertRaises(ValueError):
            self._record(output, step_result=self._result(0, payload=b"bad"))
        self.assertFalse(output.exists())

    def test_crc_failure(self):
        output = Path(self.temp.name) / "corrupt.rtvfx"
        with self.assertRaisesRegex(ValueError, "CRC"):
            self._record(output, step_result=self._result(0, crc32=0))
        self.assertFalse(output.exists())

    def test_template_crc_is_checked_before_simulation(self):
        raw = bytearray(self._template_path.read_bytes())
        raw[-1] ^= 1
        self._template_path.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "CRC"):
            BAKE.record(self.fail, self.fail, self.domain, Path(self.temp.name) / "out.rtvfx",
                        template=self._template_path)

    def test_mid_job_cancel(self):
        done = []
        path = Path(self.temp.name) / "stopped.rtvfx"
        with self.assertRaises(InterruptedError):
            self._record(path, progress=lambda n, total: done.append(n),
                         cancelled=lambda: len(done) == 3)
        self.assertEqual(done, [1, 2, 3])
        self.assertFalse(path.exists())

    def test_rgba8_right_column_and_layer_order(self):
        path = Path(self.temp.name) / "rgba.rtvfx"
        width = 2 * self.tile
        size = 2 * width * width * 4
        data = bytes(80 * 3 * size)
        self._template_path.write_bytes(LIBRARY.header(self.tile, data, False) + data)
        values = bytes(range(2 * width))
        frame = b"".join(bytes([v]) * (4 * width) for v in values)
        versions = iter(range(48))

        def effects(op, cfg):
            self.assertEqual(cfg["format"], "rgba8")
            return self._result(next(versions), payload=frame, format="rgba8")

        BAKE.record(lambda dt: None, effects, self.domain, path,
                    template=self._template_path, column=2)
        payload = path.read_bytes()[LIBRARY.HEADER.size:]
        stride = 4 * width
        for row, value in enumerate(values):
            start = row * 3 * stride
            self.assertEqual(payload[start:start + 3 * stride],
                             bytes(2 * stride) + bytes([value]) * stride)
        self.assertEqual(payload[48 * 3 * size:], data[48 * 3 * size:])

    def test_stalled_domain_is_rejected(self):
        output = Path(self.temp.name) / "stalled.rtvfx"
        with self.assertRaises(ValueError):
            self._record(output, step_result=self._result(0))
        self.assertFalse(output.exists())

    def test_cancellation_raises_interrupted_error_without_output(self):
        output = Path(self.temp.name) / "cancelled.rtvfx"
        with self.assertRaises(InterruptedError):
            self._record(output, cancelled=lambda: True)
        self.assertFalse(output.exists())

    def test_existing_destination_is_not_overwritten(self):
        output = Path(self.temp.name) / "existing.rtvfx"
        original = b"keep me"
        output.write_bytes(original)
        with self.assertRaises(FileExistsError):
            self._record(output)
        self.assertEqual(output.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
