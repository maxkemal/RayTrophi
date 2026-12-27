"""Offline contract checks for RTP v9 mesh-shape persistence.

This intentionally does not build or launch Studio. It verifies that the v9
block is appended after the v8 skin payload, that v8 remains accepted, and that
the loader enforces resource and vertex validation before publishing shapes.
"""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = (ROOT / "RayTrophiStudio/source/src/Core/ProjectManager.cpp").read_text(
    encoding="utf-8"
)
CODEC = (ROOT / "RayTrophiStudio/source/src/Core/RtpShapeSerialization.cpp").read_text(
    encoding="utf-8"
)
TEMPLATE = (ROOT / "RayTrophiStudio/source/src/Template/TemplateLoader.cpp").read_text(
    encoding="utf-8"
)

assert "RTP_MAGIC[4] = {'R', 'T', 'P', '9'}" in SOURCE
assert "static constexpr uint32_t RTP_VERSION = 9" in SOURCE
assert "magic[3] == '8'" in SOURCE and "magic[3] == '9'" in SOURCE
assert "if (version >= 9) {\n      for (const auto& mesh : loaded_meshes)" in SOURCE
assert "RtpShapeSerialization::write(out, *pm->geometry)" in SOURCE
assert "delta.vertex >= vertex_count" in CODEC
assert "kMaxMeshShapes" in CODEC and "kMaxShapeDeltas" in CODEC
assert "std::isfinite(shape.weight)" in CODEC
assert "value.size() > kMaxShapeStringBytes" in CODEC
assert "RtpShapeSerialization::write" in SOURCE
assert "RtpShapeSerialization::read" in SOURCE
assert "mesh->applySkinning({})" in SOURCE
assert '"RTP8", "RTP9"' in TEMPLATE

# The shape block is a trailer after standalone triangles, keeping all RTP8
# offsets unchanged. Old executables cannot accept the new magic.
assert SOURCE.index("loaded_meshes.push_back(triMesh)") < SOURCE.index("PlantSourceIO::ReadScope::capture")
for kind in ("expression", "corrective", "body"):
    assert '"' + kind + '"' in CODEC
assert "v9 extension after the complete v8 payload" in SOURCE
assert SOURCE.index("scene.world.objects.push_back(tri);") < SOURCE.index(
    "if (version >= 9) {\n      for (const auto& mesh : loaded_meshes)")

print("PASS RTP v9 shape persistence contract and v8 compatibility checks")
