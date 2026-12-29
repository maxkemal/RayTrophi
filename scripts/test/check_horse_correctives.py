"""Offline acceptance checks for the horse hip corrective pass.

This is deliberately independent of Studio and the renderer.  It uses the same
Recorder/matrix path as ``body_viewer.py`` and therefore exercises every solved
pose, including the (non-looping) kick action.  ``HorseCorrectives.evaluate``
returns the old and corrected *skinned* vertex positions.
"""

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "character"))

import body_cage as bc  # noqa: E402
import body_viewer as bv  # noqa: E402
import muscle_pose  # noqa: E402
import rig_motion as rm  # noqa: E402
from horse_correctives import HorseCorrectives  # noqa: E402


BODY = rm.ASSETS / "bodies" / "horse.json"
RIG = rm.ASSETS / "rigs" / "horse.json"
TISSUE = rm.ASSETS / "tissues" / "horse.json"
CLIP_NAMES = ("walk", "trot", "gallop", "sprint", "kick")


def _rest_matrix(count):
    result = np.zeros((count, 3, 4), dtype=float)
    result[:, :, :3] = np.eye(3)
    return result


def _areas(points, quads):
    corners = points[quads]
    return 0.5 * np.linalg.norm(
        np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1]), axis=1
    )


def _signed_volume(points, quads):
    triangles = np.vstack((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
    a, b, c = (points[triangles[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6.0)


def _frames(rig):
    result = {}
    for name in CLIP_NAMES[:4]:
        rig.log = {}
        poses = rm.measure(rig, rig.motions["gaits"][name], 48)[0]
        result[name] = [bv.matrices(rig, rig.log[id(pose)]) for pose in poses]
    # body_viewer uses the action's display sampling, which gives the required
    # 49 kick frames (192 gait frames + 49 action frames = 241).
    result["kick"] = [bv.matrices(rig, frame)
                      for frame in bv.clips(rig, ["kick"])["kick"]["frames"]]
    return result


def _check_finite(name, value):
    if value.shape != (value.shape[0], 3) or not np.isfinite(value).all():
        raise AssertionError(f"{name}: non-finite or malformed skinned vertices")


def main():
    body = json.loads(BODY.read_text(encoding="utf-8"))
    rig = bv.Recorder(json.loads(RIG.read_text(encoding="utf-8")))
    mesh = bc.make(rig, body)
    muscles = muscle_pose.MusclePose(
        rig, body, mesh, json.loads(TISSUE.read_text(encoding="utf-8"))
    )
    corrective = HorseCorrectives(rig, mesh, muscles)
    points = np.asarray(mesh["points"], dtype=float)
    quads = np.asarray(mesh["faces"], dtype=int)
    rest = _rest_matrix(len(rig.names))

    old_rest, new_rest = corrective.evaluate(rest)
    np.testing.assert_allclose(old_rest, points, atol=1e-9, rtol=0)
    np.testing.assert_allclose(new_rest, points, atol=1e-9, rtol=0)

    # A common world translation must commute with the corrective and skinning
    # paths.  This catches accidental use of world-space hip thresholds.
    translated = rest.copy()
    offset = np.array([1.25, -0.4, 0.7])
    translated[:, :, 3] = offset
    old_t, new_t = corrective.evaluate(translated)
    np.testing.assert_allclose(old_t, old_rest + offset, atol=1e-9, rtol=0)
    np.testing.assert_allclose(new_t, new_rest + offset, atol=1e-9, rtol=0)

    # Groups label faces. Protect their incident vertices and all four distal feet.
    groups = np.asarray(mesh["groups"])
    mouth = np.zeros(len(points), dtype=bool)
    mouth[quads[np.isin(groups, (1, 2))]] = True
    feet = points[:, 1] < 0.42
    protected = mouth | feet
    if not np.any(protected):
        raise AssertionError("horse mesh has no mouth/distal-foot protection vertices")

    all_frames = _frames(rig)
    if sum(len(frames) for frames in all_frames.values()) != 241:
        raise AssertionError("expected 241 frames across walk/trot/gallop/sprint/kick")

    rest_areas = _areas(points, quads)
    hip_centres = points[quads].mean(axis=1)
    hip = ((hip_centres[:, 1] >= 0.8) & (hip_centres[:, 1] <= 1.5)
           & (hip_centres[:, 2] >= -0.82) & (hip_centres[:, 2] <= -0.28))
    hip &= rest_areas > 1e-7
    if not np.any(hip):
        raise AssertionError("horse mesh has no hip quads in the requested rest bounds")
    full = _signed_volume(points, quads)
    if not np.isfinite(full) or abs(full) < 1e-12:
        raise AssertionError("horse rest mesh has an invalid signed volume")

    total_old_pinch = total_new_pinch = 0
    old_worst_loss = new_worst_loss = 0.0
    for clip, frames in all_frames.items():
        clip_old_volume = []
        clip_new_volume = []
        clip_old_pinch = clip_new_pinch = 0
        for matrix in frames:
            old, new = corrective.evaluate(matrix)
            _check_finite(f"{clip} old", old)
            _check_finite(f"{clip} new", new)
            np.testing.assert_allclose(new[protected], old[protected], atol=1e-9, rtol=0)

            old_ratio = _areas(old, quads) / np.maximum(rest_areas, 1e-7)
            new_ratio = _areas(new, quads) / np.maximum(rest_areas, 1e-7)
            old_pinch = int(np.count_nonzero(hip & (old_ratio < 0.3)))
            new_pinch = int(np.count_nonzero(hip & (new_ratio < 0.3)))
            clip_old_pinch += old_pinch
            clip_new_pinch += new_pinch
            old_volume = _signed_volume(old, quads) / full
            new_volume = _signed_volume(new, quads) / full
            clip_old_volume.append(old_volume)
            clip_new_volume.append(new_volume)

        old_min = float(np.min(clip_old_volume))
        new_min = float(np.min(clip_new_volume))
        old_loss = 1.0 - old_min
        new_loss = 1.0 - new_min
        if clip_new_pinch >= clip_old_pinch:
            raise AssertionError(f"{clip}: corrective did not reduce hip pinch count")
        if new_loss >= old_loss:
            raise AssertionError(f"{clip}: corrective did not improve worst signed volume loss")
        total_old_pinch += clip_old_pinch
        total_new_pinch += clip_new_pinch
        old_worst_loss = max(old_worst_loss, old_loss)
        new_worst_loss = max(new_worst_loss, new_loss)
        print(f"{clip}: frames={len(frames)} worst_volume={old_min:.6f}->{new_min:.6f} "
              f"hip_pinch={clip_old_pinch}->{clip_new_pinch}")

    if total_new_pinch >= total_old_pinch or new_worst_loss >= old_worst_loss:
        raise AssertionError("corrective aggregate metrics did not improve")
    print(f"PASS horse correctives: frames=241 hip_pinch={total_old_pinch}->{total_new_pinch} "
          f"worst_volume_loss={old_worst_loss:.6f}->{new_worst_loss:.6f}")


if __name__ == "__main__":
    main()
