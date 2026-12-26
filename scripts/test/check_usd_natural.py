"""Run from Blender in background after usd_export_roundtrip and the VDB fixture."""
import sys
from pathlib import Path
from zipfile import ZipFile

import bpy
from pxr import Usd, UsdGeom, UsdVol

base = Path(sys.argv[sys.argv.index("--") + 1])
for ext in ("usd", "usda", "usdc", "usdz"):
    stage = Usd.Stage.Open(str(base / ("natural." + ext)))
    curves = UsdGeom.BasisCurves.Get(stage, "/World/Hair0")
    assert list(curves.GetCurveVertexCountsAttr().Get()) == [2, 3]
    assert curves.GetWidthsInterpolation() == "vertex"
    assert abs(curves.GetWidthsAttr().Get()[-1] - .001) < 1e-7
    volume = UsdVol.Volume.Get(stage, "/World/Volume0")
    asset = UsdVol.OpenVDBAsset.Get(stage, volume.GetFieldPath("density"))
    assert asset.GetFieldNameAttr().Get() == "density"
    assert asset.GetFilePathAttr().Get().resolvedPath
    assert UsdGeom.Xformable(volume).GetLocalTransformation().ExtractTranslation()[0] == 12
    print("USD_NATURAL", ext)

with ZipFile(base / "natural.usdz") as archive:
    assert archive.namelist()[0] == "scene.usdc"
    assert len(archive.read("textures/V0.vdb")) > 256

bpy.ops.wm.read_factory_settings(use_empty=True)
assert "FINISHED" in bpy.ops.wm.usd_import(filepath=str(base / "natural.usda"))
objects = list(bpy.context.scene.objects)
print("NATURAL_OBJECTS", [(o.name, o.type) for o in objects])
volume, = [obj for obj in objects if obj.type == "VOLUME"]
assert volume.data.grids.load()
assert "density" in volume.data.grids
assert abs(volume.matrix_world.translation.x - 12) < .001
assert any(o.type in {"CURVE", "CURVES"} for o in objects)
