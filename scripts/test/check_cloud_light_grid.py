"""Regression check after retiring the 3D light grid. No application required."""
from pathlib import Path

src = Path(__file__).resolve().parents[2] / "RayTrophiStudio/source"
sh = src / "shaders"
backend = src / "src/Backend"
host = (backend / "VulkanDeviceClouds.cpp").read_text(encoding="utf-8")
march = (sh / "cloud_rt.glsl").read_text(encoding="utf-8")
frame = (sh / "cloud_raster_frame.glsl").read_text(encoding="utf-8")
raster = (sh / "cloud_raster.comp").read_text(encoding="utf-8")
scene = (sh / "cloud_scene.comp").read_text(encoding="utf-8")
assert not (backend / "CloudLightGrid.h").exists()
assert not (sh / "cloud_light_grid.glsl").exists()
for symbol in ("CloudLightGrid", "lightGrid", "refreshGrid", "CLOUD_LIGHT_GRID",
               "gridStorage", "cloudGrid", "gridTau"):
    assert symbol not in host + march + frame + raster, symbol
assert "readonly buffer CloudRasterFrame" in frame
assert "ci.size = kCloudSceneFrameBytes;" in host
assert "sizeof(Backend::SnowLocalLights)" in host
assert "worldData.frameTail.length() - 20" in scene
assert "smoothstep(0.6, 1.4, footprint * L.c.y)" in march
assert "wantDetail = wantDetail && farLod < 1.0;" in march
assert "lightDetail = lightDetail && farLod < 1.0;" in march
assert "tau += cloudDensity(q, false) * 3000.0;" in march
assert "cloudVolumeLastSdf" in march
print("Direct cloud lighting, snow layout and distant LOD checks passed")
