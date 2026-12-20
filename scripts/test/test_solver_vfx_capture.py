"""Offline tests for solver snapshot capture and lifecycle validation."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "capture_solver_frame", ROOT / "scripts" / "vfx" / "capture_solver_frame.py"
)
CAPTURE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CAPTURE)


class MockEffects:
    def __init__(self, lane, values, shape=None):
        self.lane, self.values, self.shape = lane, values, shape
        self.calls = []

    def __call__(self, operation, config):
        self.calls.append((operation, config))
        if operation == "solver_capture":
            result = {"snapshot": 7, "domain": config["domain"], "lane": self.lane,
                      "version": 3, "source": "mock", "count": len(self.values)}
            if self.lane == "gas":
                result.update(channels=["density", "temperature"], shape=list(self.shape),
                              origin=[1, 2, 3], voxel_m=0.5)
            else:
                result["channels"] = ["x", "y", "z", "vx", "vy", "vz"]
            return result
        if operation == "solver_read":
            offset = config["offset"]
            end = min(offset + 2, len(self.values))
            return {"snapshot": 7, "offset": offset, "next": end,
                    "f32le_hex": self.values[offset:end].astype("<f4").tobytes().hex()}
        if operation == "solver_release":
            return {"snapshot": config["snapshot"]}
        raise AssertionError(operation)


class SolverCaptureTests(unittest.TestCase):
    def test_bad_grid_metadata_releases_before_read(self):
        for invalid in ({"shape": [1, 1, 1.5]}, {"count": 2}, {"voxel_m": 0}):
            mock = MockEffects("gas", np.ones((1, 2)), (1, 1, 1))

            def bad(op, config):
                header = mock(op, config)
                if op == "solver_capture":
                    header.update(invalid)
                return header

            with self.assertRaises(ValueError):
                CAPTURE.capture(bad, "matter", "gas")
            self.assertEqual([op for op, _ in mock.calls], ["solver_capture", "solver_release"])

    def test_gas_capture_preserves_shape_and_releases(self):
        values = np.arange(12, dtype=np.float32).reshape(6, 2)
        effects = MockEffects("gas", values, (1, 2, 3))
        frame = CAPTURE.capture(effects, "smoke", "gas")
        self.assertEqual(frame["density"].shape, (1, 2, 3))
        self.assertEqual(frame["temperature"].shape, (1, 2, 3))
        self.assertEqual(effects.calls[-1], ("solver_release", {"snapshot": 7}))


    def test_particle_capture(self):
        for lane in ("liquid", "dem"):
            values = np.arange(24, dtype=np.float32).reshape(4, 6)
            effects = MockEffects(lane, values)
            frame = CAPTURE.capture(effects, "matter", lane)
            np.testing.assert_array_equal(frame["position"], values[:, :3])
            np.testing.assert_array_equal(frame["velocity"], values[:, 3:])


    def test_release_happens_on_invalid_payload(self):
        effects = MockEffects("dem", np.ones((2, 6), np.float32))
        original = effects

        def broken(operation, config):
            if operation == "solver_read":
                return {"snapshot": 7, "offset": 0, "next": 1, "f32le_hex": "00"}
            return original(operation, config)

        with self.assertRaises(ValueError):
            CAPTURE.capture(broken, "matter", "dem")
        self.assertEqual(original.calls[-1], ("solver_release", {"snapshot": 7}))


    def test_rejects_unbounded_particle_count(self):
        effects = MockEffects("dem", np.empty((0, 6), np.float32))

        def huge(operation, config):
            result = effects(operation, config)
            if operation == "solver_capture":
                result["count"] = CAPTURE._PARTICLE_LIMIT + 1
            return result

        with self.assertRaisesRegex(ValueError, "limit"):
            CAPTURE.capture(huge, "matter", "dem")
        self.assertEqual(effects.calls[-1], ("solver_release", {"snapshot": 7}))


if __name__ == "__main__":
    unittest.main()
