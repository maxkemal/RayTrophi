"""Offline contracts for the directional scatter card. No Studio connection."""

import math
from pathlib import Path


SOURCE = Path(__file__).resolve().parents[2] / "RayTrophiStudio" / "source"
SHADERS = SOURCE / "shaders"


def shader(name):
    return (SHADERS / name).read_text(encoding="utf-8")


def packed_card(yaw, material):
    view = yaw / 45.0
    sector = math.floor(view)
    x = min(1.0, max(0.0, (view - sector - 0.25) * 2))
    weight = math.floor(x * x * (3 - 2 * x) * 1023 + 0.5)
    if weight == 1023:
        sector += 1
        weight = 0
    return 0x40000000 | (weight << 19) | ((sector & 7) << 16) | material


def check_angles():
    for sector in range(8):
        angle = sector * 45
        for material in (0, 1, 65534):
            for step in range(181):
                yaw = angle + step / 4
                bits = packed_card(yaw, material)
                assert bits == packed_card(yaw - 360, material)
                assert bits & 0xE0000000 == 0x40000000
                assert bits & 0xFFFF == material
                first = (bits >> 16) & 7
                weight = (bits >> 19) & 1023
                assert first in (sector, (sector + 1) % 8)
                value = weight if first == sector else 1023
                if step == 0:
                    assert value == 0
                else:
                    assert previous <= value <= previous + 18
                if step == 90:
                    assert value == 512
                previous = value
            assert previous == 1023
        # Same point on adjacent views, including both row boundaries.
        other = (sector + 1) % 8
        for px in (8, 48, 88):
            for axis, cells in ((0, 4), (1, 2)):
                a = (sector % 4, sector // 4)[axis]
                b = (other % 4, other // 4)[axis]
                uv = (a + px / 96) / cells
                shifted = uv + (b - a) / cells
                assert math.isclose((shifted * cells - b) * 96, px)


def check_receiver():
    # Oblique camera basis, both atlas rows and both sides of the light plane.
    dx, dy = (0.004, 0.001), (-0.002, 0.003)
    det = dx[0] * dy[1] - dx[1] * dy[0]
    for tile in range(8):
        for x, y in ((8, 88), (48, 48), (88, 8)):
            u = (tile % 4 + x / 96) / 4
            v = (tile // 4 + y / 96) / 2
            a, b = ((u * 4) % 1 - .5) / 4, ((v * 2) % 1 - .5) / 2
            px = (a * dy[1] - b * dy[0]) / det
            py = (b * dx[0] - a * dx[1]) / det
            depth = px * dx[0] + py * dy[0]
            assert math.isclose(depth, (x - 48) / 384, abs_tol=1e-8)
            assert math.isclose(depth + max(0, -depth), max(0, depth))


def check_sources():
    header = (SOURCE / "src/Viewport/PlantCardMesh.h").read_text(encoding="utf-8")
    backend = SOURCE / "src/Backend"
    viewport = (backend / "VulkanViewportBackend.cpp").read_text(encoding="utf-8")
    lod = (backend / "VulkanBackend_ScatterLod.cpp").read_text(encoding="utf-8")
    refresh = (backend / "VulkanBackend.cpp").read_text(encoding="utf-8")
    # A material-table refresh must not replace GPU words with lookup-only IDs.
    assert "proxyMesh.packedPlantIds = PlantCard::restoreMaterialIds(matIds)" in viewport
    assert "rmb.packedPlantIds ? grp.plantTintIds : grp.matIds" in viewport
    assert "m.packedPlantIds = true" in lod
    assert "if (!rmb.packedPlantIds && !rmb.cpuMatIds.empty() && rmb.matIdBuffer.buffer)" in refresh
    assert "packed = true" in header and "return packed" in header
    assert "0xe0000000u" in header and "0xe0000000u" in shader("plant_card_id.glsl")
    card = shader("plant_card.glsl")
    assert "smoothstep(0.25, 0.75, fract(view))" in card
    assert "evalWindRecord(crown" in card and "sourceY - record.base.y" in card
    assert "sin(" not in card and "applyFoliageWind(" not in card
    for name in ("material_preview.vert", "material_preview_shadow.vert"):
        stage = shader(name)
        assert "inMaterialID | blendBits" in stage
        assert "if (hasPlantTint(inMaterialID)) vMaterialID &= 0xffffu" in stage
        assert "bendPlantCard(" in stage and "loadWindRecord(" in stage
    main = shader("material_preview.vert")
    assert "bendPlantCard(prevWindPos" in main and "mat3(previousModel), true" in main
    for name in ("material_preview_frag.frag", "material_preview_shadow_frag.frag"):
        stage = shader(name)
        assert "previewMaterialIndex(vMaterialID)" in stage
        assert "previewCardOpacity(vMaterialID" in stage
        assert "plantCardGradients(vMaterialID" in stage
    assert "previewCardAlbedo(vMaterialID" in shader("material_preview_frag.frag")
    frag = shader("material_preview_frag.frag")
    assert "albedo *= vPlantTint" in frag
    assert "vPlantTint = plantVertexTint(inMaterialID)" in main
    assert "0x20000000u" in shader("plant_vertex_tint.glsl")
    for rgb in range(8192):
        word = 0x20000000 | (rgb << 16) | 65534
        assert word & 0xe0000000 == 0x20000000 and word & 65535 == 65534
    assert frag.index("plantCardLighting(vMaterialID") < frag.index("plantCardGradients(vMaterialID")
    assert "plantShadowPoint(cardLight" in frag and "plantDiffuse(cardLight" in frag
    diffuse = frag.index("diffuseLit += lightDiffuse")
    assert diffuse < frag.index("if (plantCard) continue;", diffuse) < frag.index("vec3 lightSpec", diffuse)
    assert "rfEnvSpecularWeight = vec3(0.0);" in frag[frag.index("if (plantCard) {", diffuse):]
    assert frag.count("plantCard ? cardLight.up : N") == 2
    assert "max(0.0, -dot(card.fromCenter, light))" in shader("plant_card_lighting.glsl")


if __name__ == "__main__":
    check_angles()
    check_receiver()
    check_sources()
    print("PASS plant card sectors, material packing and wind paths")
