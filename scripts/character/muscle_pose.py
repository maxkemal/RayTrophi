"""Pose-space muscle correctives for the reference body solver, in metres."""
import numpy as np

import body_cage as bc


class MusclePose:
    """Bind mirrored sculpt regions once. Evaluate any pose without frame history."""

    def __init__(self, rig, body, mesh, profile):
        if (profile.get("schema") != "raytrophi.muscle_pose.v1"
                or profile.get("rig") != body["rig"]):
            raise ValueError("Incompatible tissue schema or rig")
        drivers = profile.get("drivers")
        if not isinstance(drivers, list) or not 1 <= len(drivers) <= 64:
            raise ValueError("Expected 1..64 muscle drivers")
        self.points = mesh["points"]
        self.faces = mesh["faces"]
        self.normals = bc.normals(self.points, self.faces)
        self.bones = len(rig.names)
        self.labels = []
        anchors, bones, masks = [], [], []
        seen = set()
        for driver in drivers:
            name = driver.get("name")
            forms = [m for m in body["muscles"] if m["name"] == name]
            if len(forms) != 1 or name in seen:
                raise ValueError(f"Missing or duplicate muscle: {name}")
            seen.add(name)
            form = forms[0]
            peak = driver.get("peak_mm")
            if type(peak) not in (int, float) or not 0 < peak <= 25:
                raise ValueError(f"Invalid peak_mm: {name}")
            radius = form["radius"]
            if not np.isfinite(radius) or radius <= 0:
                raise ValueError(f"Invalid radius: {name}")
            for side, sign in (("left", 1), ("right", -1)):
                pair = []
                for key in ("origin", "insertion"):
                    link = driver.get(key)
                    if not isinstance(link, str) or link.replace("{side}", side) not in rig.names:
                        raise ValueError(f"Unknown {key} for {name}: {link}")
                    pair.append(rig.names.index(link.replace("{side}", side)))
                if pair[0] == pair[1]:
                    raise ValueError(f"Identical anchor bones: {name}")
                ends = np.array([form["from"], form["to"]], float) * [sign, 1, 1]
                axis = ends[1] - ends[0]
                if not np.isfinite(ends).all() or axis @ axis < 1e-12:
                    raise ValueError(f"Invalid attachment line: {name}")
                local = self.points - ends[0]
                t = np.clip(local @ axis / (axis @ axis), 0, 1)
                distance = np.linalg.norm(local - t[:, None] * axis, axis=1)
                falloff = np.maximum(0, 1 - (distance / radius) ** 2) ** 2
                belly = (4 * t * (1 - t)) ** 2
                mask = falloff * belly * np.clip(sign * self.points[:, 0] / .012, 0, 1)
                if not np.any(mask > 1e-5):
                    raise ValueError(f"Empty muscle region: {side} {name}")
                masks.append(mask * peak * .001)
                bones.append(pair)
                anchors.append(np.c_[ends, np.ones(2)])
                self.labels.append(f"{side} {name}")
        self.bone_ids = np.array(bones)
        self.anchors = np.array(anchors)
        self.lengths = self._lengths(self.anchors[:, :, :3])
        # Limit overlapping regions before playback so every blend stays bounded.
        masks = np.array(masks)
        self.masks = masks / np.maximum(1, masks.sum(axis=0) / .025)

    @staticmethod
    def _lengths(ends):
        return np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)

    def coefficients(self, matrices):
        if matrices.shape != (self.bones, 3, 4) or not np.isfinite(matrices).all():
            raise ValueError("Expected a finite 3x4 skin matrix per bone")
        ends = np.einsum("abij,abj->abi", matrices[self.bone_ids], self.anchors)
        strain = 1 - self._lengths(ends) / self.lengths
        # Smooth saturation at 20% shortening. Elongation flattens the existing relief.
        return np.tanh(5 * strain) * np.where(strain < 0, .35, 1.)

    def apply(self, matrices):
        offset = np.einsum("i,ij->j", self.coefficients(matrices), self.masks)
        return self.points + self.normals * offset[:, None]

    def targets(self):
        """Sparse blend shapes, including a one-ring normal correction for lighting."""
        for label, mask in zip(self.labels, self.masks):
            delta = self.normals * mask[:, None]
            dn = bc.normals(self.points + delta, self.faces) - self.normals
            ids = np.flatnonzero((mask > 0) | (np.abs(dn).max(axis=1) > 1e-10))
            yield dict(label=label, ids=ids.tolist(), dp=delta[ids], dn=dn[ids])
