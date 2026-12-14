"""Bake selected exterior shelter meshes into a compact roof-height PNG.

The resulting image is intentionally a BGR ``uint8`` array suitable for
``cv2.imencode``.  The red/green channels contain a 16-bit height code while
the blue channel is a constant marker, including for pixels with no roof.
"""

import numpy as np


_SIZE = 512
_BLUE_MARKER = 73


def bake_roofs(meshes, origin=(-12.0, -32.0), extent=(64.0, 64.0)):
    """Rasterize roof triangles and return a 512x512 BGR ``uint8`` image.

    ``meshes`` is an iterable of objects exposing flat world-space
    ``positions`` and ``indices`` arrays.  Positions are expected to contain
    XYZ triples and indices are triangle indices (either ``(T, 3)`` or a
    flat array).  Image row zero is the minimum world Z and column zero is the
    minimum world X.  At overlapping triangles the maximum world Y wins.
    """
    ox, oz = map(float, origin)
    sx, sz = map(float, extent)
    if sx <= 0.0 or sz <= 0.0:
        raise ValueError("extent must be positive")

    # Keep the marker in every pixel.  Empty pixels have zero height code.
    height = np.full((_SIZE, _SIZE), -np.inf, dtype=np.float64)
    pixel_x = ox + (np.arange(_SIZE, dtype=np.float64) + 0.5) * sx / _SIZE
    pixel_z = oz + (np.arange(_SIZE, dtype=np.float64) + 0.5) * sz / _SIZE

    for mesh in meshes:
        positions = np.asarray(mesh.positions, dtype=np.float64).reshape(-1, 3)
        indices = np.asarray(mesh.indices, dtype=np.int64).reshape(-1, 3)
        if indices.size == 0 or positions.size == 0:
            continue
        if np.any(indices < 0) or np.any(indices >= len(positions)):
            raise ValueError("mesh index is outside positions")

        for i0, i1, i2 in indices:
            tri = positions[[i0, i1, i2]]
            if not np.isfinite(tri).all():
                continue
            x0, z0 = tri[0, 0], tri[0, 2]
            x1, z1 = tri[1, 0], tri[1, 2]
            x2, z2 = tri[2, 0], tri[2, 2]
            area = (x1 - x0) * (z2 - z0) - (x2 - x0) * (z1 - z0)
            if abs(area) <= np.finfo(np.float64).eps:
                continue

            # Restrict work to pixels whose centers lie in the triangle's
            # projected bounding box.  Clamp to the requested bake extent.
            col0 = max(0, int(np.ceil((min(x0, x1, x2) - ox) * _SIZE / sx - 0.5)))
            col1 = min(_SIZE - 1, int(np.floor((max(x0, x1, x2) - ox) * _SIZE / sx - 0.5)))
            row0 = max(0, int(np.ceil((min(z0, z1, z2) - oz) * _SIZE / sz - 0.5)))
            row1 = min(_SIZE - 1, int(np.floor((max(z0, z1, z2) - oz) * _SIZE / sz - 0.5)))
            if col0 > col1 or row0 > row1:
                continue

            xs = pixel_x[col0:col1 + 1][None, :]
            zs = pixel_z[row0:row1 + 1][:, None]
            # Barycentric coordinates work for either triangle winding.
            w0 = ((x1 - xs) * (z2 - zs) - (x2 - xs) * (z1 - zs)) / area
            w1 = ((x2 - xs) * (z0 - zs) - (x0 - xs) * (z2 - zs)) / area
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
            if not inside.any():
                continue
            ys = w0 * tri[0, 1] + w1 * tri[1, 1] + w2 * tri[2, 1]
            patch = height[row0:row1 + 1, col0:col1 + 1]
            np.maximum(patch, np.where(inside, ys, -np.inf), out=patch)

    occupied = np.isfinite(height)
    code = np.zeros(height.shape, dtype=np.uint16)
    code[occupied] = np.clip(np.rint((height[occupied] + 128.0) * 128.0), 1, 65534)
    image = np.empty((_SIZE, _SIZE, 3), dtype=np.uint8)
    image[:, :, 0] = _BLUE_MARKER
    image[:, :, 1] = (code >> 8).astype(np.uint8)
    image[:, :, 2] = (code & 0xFF).astype(np.uint8)
    return image

