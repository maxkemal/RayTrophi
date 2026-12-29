"""Offline parity check for the native muscle-pose port.

The standalone native test reads one JSON request from stdin and writes one JSON
response. Use --self-test without a binary, or pass the built executable::

    python scripts/test/check_muscle_pose_port.py --exe tests/muscle_pose_port.exe
"""
import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "character"))
import body_cage as bc
import body_viewer as bv
import rig_motion as rm
from muscle_pose import MusclePose


ROOT = pathlib.Path(__file__).resolve().parents[2]
BODY = rm.ASSETS / "bodies/horse.json"
RIG = rm.ASSETS / "rigs/horse.json"
PROFILE = rm.ASSETS / "tissues/horse.json"


def reference():
    body = json.loads(BODY.read_text(encoding="utf-8"))
    rig = bv.Recorder(json.loads(RIG.read_text(encoding="utf-8")))
    mesh = bc.make(rig, body)
    pose = MusclePose(rig, body, mesh, json.loads(PROFILE.read_text(encoding="utf-8")))
    used, _ = bc.split(mesh, 0)
    identity = {name: np.eye(3) for name in rig.names}
    rest = ({name: rig.rest[name].copy() for name in rig.names}, identity)
    frames = [rest]
    solved = bv.clips(rig, {"walk", "trot", "gallop", "sprint", "kick"})
    for name in ("walk", "trot", "gallop", "sprint", "kick"):
        frames.extend(solved[name]["frames"])
    matrices = [bv.matrices(rig, frame) for frame in frames]
    request = {"names": rig.names,
               "frames": [matrix.reshape(len(rig.names), 12).tolist() for matrix in matrices]}
    if len(matrices) != 242:
        raise AssertionError("Expected rest and 241 motion frames")
    return pose, np.asarray(used), matrices, request


def _finite(value, label):
    array = np.asarray(value, dtype=float)
    if not np.isfinite(array).all():
        raise AssertionError(f"nonfinite {label}")
    return array


def check_response(response, pose, used, matrices):
    if not isinstance(response, dict):
        raise AssertionError("native output is not an object")
    ids = response.get("ids")
    frames = response.get("frames")
    if not isinstance(ids, list) or not isinstance(frames, list):
        raise AssertionError("native output needs ids and frames arrays")
    expected_ids = np.flatnonzero(np.any(pose.masks[:, used] > 0, axis=0))
    got_ids = np.asarray(ids, dtype=int)
    if got_ids.ndim != 1 or not np.array_equal(got_ids, expected_ids):
        raise AssertionError("sparse Body vertex support differs")
    if int(response.get("vertices", -1)) != len(used):
        raise AssertionError("native Body vertex count differs")
    source = used[expected_ids]
    for number, (item, matrix) in enumerate(zip(frames, matrices)):
        if not isinstance(item, dict):
            raise AssertionError(f"frame {number} is not an object")
        coefficients = _finite(item.get("coefficients", []), f"frame {number} coefficients")
        got_points = _finite(item.get("points", []), f"frame {number} points")
        want_coefficients = pose.coefficients(matrix)
        want_points = pose.apply(matrix)[source]
        if coefficients.shape != want_coefficients.shape:
            raise AssertionError(f"frame {number} coefficient count differs")
        if got_points.shape != (len(ids), 3):
            raise AssertionError(f"frame {number} point count differs")
        coefficient_gap = np.max(np.abs(coefficients - want_coefficients), initial=0.0)
        point_gap = np.max(np.linalg.norm(got_points - want_points, axis=1), initial=0.0)
        if coefficient_gap > 1e-8:
            raise AssertionError(f"frame {number} coefficients gap {coefficient_gap:.3e}")
        if point_gap > 0.00005:
            raise AssertionError(f"frame {number} points gap {point_gap * 1000:.6f} mm")
    if len(frames) != len(matrices):
        raise AssertionError(f"native returned {len(frames)} frames, expected {len(matrices)}")


def _synthetic(pose, used, matrices):
    ids = np.flatnonzero(np.any(pose.masks[:, used] > 0, axis=0)).tolist()
    out = {"vertices": int(len(used)), "ids": ids, "frames": []}
    source = used[ids]
    for matrix in matrices:
        coefficients = pose.coefficients(matrix)
        offset = np.einsum("i,ij->j", coefficients, pose.masks)
        out["frames"].append({"coefficients": coefficients.tolist(),
                              "points": (pose.points[source] + pose.normals[source]
                                         * offset[source, None]).tolist()})
    return out


def self_test():
    pose, used, matrices, request = reference()
    wire = np.asarray(request["frames"])
    if wire.shape != (242, len(request["names"]), 12):
        raise AssertionError("Expected 12 row-major numbers per joint")
    response = _synthetic(pose, used, wire.reshape(242, -1, 3, 4))
    check_response(response, pose, used, matrices)
    for row, delta, diagnostic in [
        (response["frames"][1]["coefficients"], 2e-8, "coefficients gap"),
        (response["frames"][1]["points"][0], .00006, "points gap"),
    ]:
        original = row[0]
        row[0] += delta
        try:
            check_response(response, pose, used, matrices)
        except AssertionError as error:
            if diagnostic not in str(error):
                raise
        else:
            raise AssertionError(f"negative check failed: {diagnostic}")
        row[0] = original
    print(f"PASS synthetic parity: {len(matrices)} frames, {len(used)} Body vertices, "
          f"{len(response['ids'])} sparse ids, two negative checks")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=pathlib.Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.exe is None:
        parser.error("--exe PATH is required unless --self-test is used")
    pose, used, matrices, request = reference()
    completed = subprocess.run([str(args.exe)], input=json.dumps(request), text=True,
                               capture_output=True, cwd=ROOT, check=False)
    if completed.returncode:
        raise SystemExit(f"native test failed ({completed.returncode}): {completed.stderr.strip()}")
    try:
        response = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise SystemExit(f"native output is not JSON: {error}") from error
    check_response(response, pose, used, matrices)
    print(f"PASS muscle pose parity: {len(matrices)} frames, {len(used)} Body vertices, "
          f"{len(np.flatnonzero(np.any(pose.masks[:, used] > 0, axis=0)))} sparse ids")


if __name__ == "__main__":
    main()
