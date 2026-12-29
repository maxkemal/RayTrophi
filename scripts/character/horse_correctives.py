"""Offline horse preview. Fit rotated surface edges while keeping distal joints pinned."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


def ramp(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def rotate(m, v):
    return np.einsum("ijk,ik->ij", m, v)


class HorseCorrectives:
    def __init__(self, rig, mesh, muscles):
        self.muscles = muscles
        self.points = x = mesh["points"]
        self.faces = f = np.asarray(mesh["faces"])
        w = mesh["weights"]
        self.bones = np.argsort(-w, axis=1)[:, :4]
        self.weights = np.take_along_axis(w, self.bones, axis=1)
        # Restrict the solve to the trunk and proximal limbs. Keep the neck, tail,
        # lower legs and every vertex outside the patch at their original pose.
        _, y, z = x.T
        region = (ramp((y - .59) / .27) * ramp((z + .89) / .17)
                  * ramp((.91 - z) / .21) * ramp((1.76 - y) / .22))
        tail = [i for i, name in enumerate(rig.names) if name.startswith("tail.")]
        region *= 1 - ramp(w[:, tail].sum(1) / .35)
        self.ids = ids = np.flatnonzero(region > .001)
        self.region = region[ids, None]
        self.pelvis = rig.names.index("pelvis")
        self.hips = []
        for side in ("left", "right"):
            upper = rig.names.index(side + "_hind.upper")
            lower = rig.names.index(side + "_hind.lower")
            share = (w[:, upper] + w[:, lower]) * ramp((y - .69) / .36) * region
            self.hips.append((upper, share))
        edges = np.column_stack((f.ravel(), np.roll(f, 1, axis=1).ravel()))
        edges = np.unique(np.sort(edges, axis=1), axis=0)
        a, b = edges[np.any(region[edges] > .001, axis=1)].T
        self.a, self.b = a, b
        self.edge = x[a] - x[b]
        self.support, self.ia = np.unique(np.r_[a, b], return_inverse=True)
        self.ia, self.ib = np.split(self.ia, 2)
        self.local = np.searchsorted(self.support, ids)
        # One screened Poisson factorization per rest mesh, reused across poses.
        n = len(a)
        gradient = sparse.csr_matrix((np.tile([1., -1.], n),
                                      (np.repeat(np.arange(n), 2), np.column_stack((a, b)).ravel())),
                                     shape=(n, len(x)))[:, ids]
        self.div = gradient.T.tocsr()
        # Keep the abdominal midline close to the animated trunk, while letting
        # the broad outer thigh redistribute compression over the curved surface.
        midline = ramp((.18 - np.abs(x[ids, 0])) / .15) * ramp((z[ids] + .55) / .25)
        stiffness = .0008 + .002 * midline + .6 * (1 - region[ids]) ** 2
        self.solver = splu((self.div @ gradient + sparse.diags(stiffness)).tocsc())
        self.masks = self.spread_masks(muscles.masks[:, ids], gradient)
        self.tris = np.vstack([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
        self.volume = self.measure(x)
        # Apply the volume constraint on the connected patch only.
        patch = self.tris[np.any(region[self.tris] > .001, axis=1)]
        self.patch = patch
        self.scatter = sparse.csr_matrix((np.ones(patch.size), (patch.ravel(),
                                          np.repeat(np.arange(len(patch)), 3))),
                                         shape=(len(x), len(patch)))[ids]

    def measure(self, points):
        a, b, c = self.tris.T
        return np.einsum("ij,ij->", points[a], np.cross(points[b], points[c])) / 6

    def restore(self, points):
        a, b, c = self.patch.T
        normal = np.cross(points[b] - points[a], points[c] - points[a])
        gradient = (self.scatter @ normal) / 6
        direction = self.solver.solve(gradient * self.region) * self.region
        rate = (gradient * direction).sum()
        target = .88 * (self.volume - self.measure(points))
        scale = target / max(rate, 1e-12)
        return direction * np.clip(scale, -1., 1.)

    def spread_masks(self, masks, gradient):
        # Extend the belly preferentially along each muscle's attachment axis.
        # The graph follows connected skin, never crossing the gap between thighs.
        spread = np.zeros_like(masks)
        unit = self.edge / np.maximum(np.linalg.norm(self.edge, axis=1)[:, None], 1e-10)
        for i, (start, end) in enumerate(self.muscles.anchors[:, :, :3]):
            axis = (end - start) / np.linalg.norm(end - start)
            along = np.einsum("ij,j->i", unit, axis)
            diffusion = sparse.diags(1.8 + 7.5 * along ** 2)
            laplace = gradient.T @ diffusion @ gradient
            system = sparse.eye(len(self.ids)) + laplace
            row = splu(system.tocsc()).solve(masks[i])
            side = ramp(np.sign(start[0]) * self.points[self.ids, 0] / .035)
            row *= side * self.region[:, 0]
            spread[i] = row * masks[i].max() / max(row.max(), 1e-12)
        return spread / np.maximum(1., spread.sum(axis=0) / .025)

    def solve(self, matrix):
        m = np.einsum("ij,ijkl->ikl", self.weights, matrix[self.bones])
        base = rotate(m[:, :, :3], self.points) + m[:, :, 3]
        old = base + rotate(m[:, :, :3], self.muscles.apply(matrix) - self.points)
        pelvis = matrix[self.pelvis]
        for upper, share in self.hips:
            cosine = (np.sum(pelvis[:, :3] * matrix[upper, :, :3]) - 1) * .5
            amount = (.03 + .07 * ramp((.93 - cosine) / .88)) * share
            m += amount[:, None, None] * (pelvis - m)
        guided = rotate(m[:, :, :3], self.points) + m[:, :, 3]
        # Closest proper rotations remove the scale loss of blended skin matrices.
        u, _, vt = np.linalg.svd(m[self.support, :, :3])
        u[:, :, 2] *= np.sign(np.linalg.det(u @ vt))[:, None]
        rotations = u @ vt
        desired = rotate(.5 * (rotations[self.ia] + rotations[self.ib]), self.edge)
        residual = desired - (guided[self.a] - guided[self.b])
        correction = self.solver.solve(self.div @ residual) * self.region
        correction += guided[self.ids] - base[self.ids]
        guided[self.ids] = base[self.ids] + correction
        correction += self.restore(guided)
        weights = self.muscles.coefficients(matrix)
        offsets = np.einsum("i,ij->j", weights, self.masks)
        direction = rotate(rotations[self.local], self.muscles.normals[self.ids])
        return old, base, correction, offsets[:, None] * direction

    def evaluate(self, matrix):
        old, new, correction, bulge = self.solve(matrix)
        new[self.ids] += correction + bulge
        return old, new
