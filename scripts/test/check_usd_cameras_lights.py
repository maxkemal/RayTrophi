"""Blender background test. Supply the native USD fixture directory after --."""
import sys
from pathlib import Path

import bpy
from pxr import Usd, UsdGeom, UsdLux

folder = Path(sys.argv[sys.argv.index("--") + 1])
for suffix in ("usd", "usda", "usdc", "usdz"):
    stage = Usd.Stage.Open(str(folder / ("views." + suffix)))
    assert stage.GetEndTimeCode() == 24
    cam = UsdGeom.Camera.Get(stage, "/World/Camera0_Portrait")
    assert abs(cam.GetFocalLengthAttr().Get(0) - .55) < 1e-5
    assert cam.GetFocusDistanceAttr().Get(0) == 4
    assert cam.GetLocalTransformation(24).ExtractTranslation()[0] == 3
    key = stage.GetPrimAtPath("/World/Light1_Key")
    assert UsdLux.ShapingAPI(key).GetShapingConeAngleAttr().Get() == 31
    assert not UsdLux.ShadowAPI(key).GetShadowEnableAttr().Get()
    print("USD_VIEW", suffix)

bpy.ops.wm.read_factory_settings(use_empty=True)
assert "FINISHED" in bpy.ops.wm.usd_import(filepath=str(folder / "views.usdz"))
cameras = {o.data.type: o for o in bpy.context.scene.objects if o.type == "CAMERA"}
lights = {o.data.type: o for o in bpy.context.scene.objects if o.type == "LIGHT"}
assert set(cameras) == {"PERSP", "ORTHO"}
assert set(lights) == {"AREA", "SUN", "SPOT", "POINT"}
assert abs(lights["SPOT"].data.spot_size - 1.082104) < .001
assert abs(lights["AREA"].data.size - 3) < .001
assert abs(lights["AREA"].data.size_y - 2) < .001
bpy.context.scene.frame_set(24)
camera = cameras["PERSP"]
assert abs(camera.data.lens - 55) < .001
assert abs(camera.data.dof.focus_distance - 4) < .001
assert abs(camera.matrix_world.translation.x - 3) < .001
plan = UsdGeom.Camera.Get(stage, "/World/Camera1_Plan").GetCamera(0)
extent = plan.frustum.window.GetSize()
assert abs(extent[0] - 12) < .001 and abs(extent[1] - 8) < .001
print("Ortho USD extent", extent, "Blender scale", cameras["ORTHO"].data.ortho_scale)
# Blender derives its exported vertical gate from the scene render aspect.
bpy.context.scene.render.resolution_x = 1536
bpy.context.scene.render.resolution_y = 1024
bpy.context.scene.frame_start = 0
bpy.context.scene.frame_end = 24
bpy.context.scene.frame_set(0)
assert "FINISHED" in bpy.ops.wm.usd_export(
    filepath=str(folder / "blender-views.usda"), export_animation=True)
