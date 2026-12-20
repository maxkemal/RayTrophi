#!/usr/bin/env python3
"""Offline contract checks for RT shadow alpha-mask handling.

These checks intentionally inspect the source plus a tiny CPU mirror of the
shader's UV/alpha decisions.  They do not require Vulkan or shader compilation.
"""

from __future__ import annotations

import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SHADER = ROOT / "RayTrophiStudio/source/shaders/rayfusion_rt_shadow.comp"
WIND_SHADER = ROOT / "RayTrophiStudio/source/shaders/rayfusion_shadow_instances.comp"


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def barycentric_uv(a: tuple[float, float], b: tuple[float, float],
                  c: tuple[float, float], bary: tuple[float, float]) -> tuple[float, float]:
    """Mirror the ray-query barycentric interpolation and mesh UV Y flip."""
    u, v = bary
    return (a[0] * (1.0 - u - v) + b[0] * u + c[0] * v,
            1.0 - (a[1] * (1.0 - u - v) + b[1] * u + c[1] * v))


def coverage(opacity: float, red: float, alpha: float, in_alpha: bool, cutout: bool) -> bool:
    """Binary coverage precedes the fractional shadow threshold."""
    value = max(0.0, min(1.0, opacity)) * (alpha if in_alpha else red)
    return value >= (0.5 if cutout else 0.1)


def source_contract() -> None:
    shader = read(SHADER)
    wind = read(WIND_SHADER)
    shared = read(SHADER.with_name("surface_coverage.h"))
    assert "cutout ? (opacity >= float(0.5)" in shared
    assert "materialCoverageOpacity(opacity*(alpha?texel.a:texel.r)" in shader
    assert "MATERIAL_FLAGS_PREVIEW_CUTOUT" in shader

    required = {
        "indexed corner lookup": "corner=uvec3(table.idx[corner.x],table.idx[corner.y],table.idx[corner.z])",
        "barycentric UV": "a*(1.0-bary.x-bary.y)+b*bary.x+c*bary.y",
        "mesh UV Y flip": "uv.y=1.0-uv.y",
        "explicit material LOD": "sampleMaterialTextureLod(slot,materialSlotUV(uv,mat),0.0)",
        "alpha-channel selection": "(mat.flags&256u)!=0u || mat.opacity_tex==mat.albedo_tex",
        "shadow threshold": ")>=0.1",
        "two-sided candidate traversal": "gl_RayFlagsNoOpaqueEXT",
    }
    for label, needle in required.items():
        assert needle in shader, f"missing {label}: {needle}"

    # A future edit must not silently reintroduce implicit derivatives or
    # back-face-only traversal in this compute ray query.
    assert "texture(" not in shader, "compute shadow path must use explicit texture LOD"
    assert "gl_RayFlagsCullBackFacingTrianglesEXT" not in shader
    assert "gl_RayFlagsCullFrontFacingTrianglesEXT" not in shader
    assert shader.count("gl_RayFlagsNoOpaqueEXT") >= 1
    assert shader.count("query, fullScene, flags") == 1
    assert shader.count("query, rfScene, flags") == 1

    # The shadow-only instance pass must carry the same animated source as the
    # raster path.  A missing sway call would make alpha cards lag behind wind.
    for label, needle in {
        "wind source": "void sway(inout Instance inst, uint src)",
        "plant spring state": "vec2 theta = state[plant * 6u].xy",
        "wind dispatch": "if (edit.x != 0xffffffffu) sway(inst, edit.x)",
    }.items():
        assert needle in wind, f"missing {label}: {needle}"


def numerical_contract() -> None:
    uv = barycentric_uv((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.25, 0.25))
    assert math.isclose(uv[0], 0.25, abs_tol=1e-7)
    assert math.isclose(uv[1], 0.75, abs_tol=1e-7)

    # Both storage conventions are accepted: alpha in A, or a scalar opacity
    # texture in R.  The threshold is inclusive, matching the shader.
    for cutout, threshold in ((True, 0.5), (False, 0.1)):
        for use_alpha in (True, False):
            for value in (0.0, threshold - 0.0001, threshold, 1.0):
                other = 0.0 if value >= threshold else 1.0
                red, alpha = (other, value) if use_alpha else (value, other)
                assert coverage(1.0, red, alpha, use_alpha, cutout) == (value >= threshold)
                assert not coverage(0.0, red, alpha, use_alpha, cutout)
    assert not coverage(0.75, 0.0, 0.6, True, True)
    # A reversed winding with the matching barycentrics samples the same UV.
    coords = [(0.1, 0.7), (0.7, 0.8), (0.2, 0.4), (0.3, 0.5)]
    front = barycentric_uv(*(coords[i] for i in (3, 0, 2)), (0.15, 0.6))
    back = barycentric_uv(*(coords[i] for i in (3, 2, 0)), (0.6, 0.15))
    assert all(math.isclose(a, b) for a, b in zip(front, back))


def main() -> None:
    source_contract()
    numerical_contract()
    print("PASS RT shadow alpha UV/mip/threshold/two-sided/wind checks")


if __name__ == "__main__":
    main()
