"""Blender --background --factory-startup --disable-autoexec --python-exit-code 1
--python check_usd_export_blender.py -- <fresh fixture folder>
"""
from pathlib import Path
import sys
import zipfile
import bpy
from pxr import Usd, UsdGeom, UsdShade

root = Path(sys.argv[-1]).resolve()
for suffix in ("usd", "usda", "usdc", "usdz"):
    file = root / ("fixture." + suffix)
    stage = Usd.Stage.Open(str(file))
    assert stage and not stage.GetCompositionErrors()
    assert UsdGeom.GetStageUpAxis(stage) == "Y" and UsdGeom.GetStageMetersPerUnit(stage) == 1
    meshes = [UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
    assert len(meshes) == 2
    assert sum(len(m.GetFaceVertexCountsAttr().Get()) for m in meshes) == 4
    for m in meshes:
        assert len(m.GetPointsAttr().Get()) == 4
        subsets = UsdGeom.Subset.GetAllGeomSubsets(m)
        assert len(subsets) == 2
        for sub in subsets:
            mat = UsdShade.MaterialBindingAPI(sub.GetPrim()).ComputeBoundMaterial()[0]
            assert mat.ComputeSurfaceSource()[0].GetIdAttr().Get() == "UsdPreviewSurface"
    total = 0
    for p in stage.Traverse():
        if p.IsA(UsdGeom.PointInstancer):
            pi = UsdGeom.PointInstancer(p)
            total += len(pi.GetProtoIndicesAttr().Get())
            assert all(stage.GetPrimAtPath(t) for t in pi.GetPrototypesRel().GetTargets())
    assert total == 3
    assets = [UsdShade.Shader(p).GetInput("file").Get() for p in stage.Traverse()
              if p.IsA(UsdShade.Shader) and UsdShade.Shader(p).GetIdAttr().Get() == "UsdUVTexture"]
    assert len(assets) == 2 and all(a.resolvedPath for a in assets)
    if suffix == "usdz":
        with zipfile.ZipFile(file) as z:
            assert z.namelist() == ["scene.usdc", "textures/T0.png"]
            assert z.testzip() is None
            assert all(i.compress_type == zipfile.ZIP_STORED for i in z.infolist())
    print("PXR", suffix, len(meshes), total, flush=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
assert "FINISHED" in bpy.ops.wm.usd_import(filepath=str(root / "fixture.usdz"))
bpy.context.view_layer.update()
meshes = [ob for ob in bpy.context.scene.objects if ob.type == "MESH"]
assert meshes and any(ob.data.uv_layers for ob in meshes)
assert any(len(ob.material_slots) == 2 for ob in meshes)
image = next(i for i in bpy.data.images if i.name.startswith("T0"))
assert list(image.size) == [1, 1]
assert all(abs(actual*255-expected) < 1 for actual, expected in
           zip(image.pixels[:4], [255, 32, 0, 160]))
clouds = [o for o in bpy.context.scene.objects if o.type == "POINTCLOUD"]
assert sum(len(ob.data.points) for ob in clouds) == 3
instances = [o.matrix_world.copy() for o in bpy.context.evaluated_depsgraph_get().object_instances
             if o.is_instance]
# Studio Y up to Blender Z up. Half precision quaternion channels have
# a larger tolerance than the native float round trip.
expected = [
    [[1,0,0,5], [0,0,-1,-7], [0,1,0,6]],
    [[0,-2,0,8], [0,0,3,-2], [1,0,0,0]],
    [[1,.25,0,9], [0,0,-1,-2], [0,1,0,1]],
]
assert len(instances) == 3
for actual, target in zip(sorted(instances, key=lambda m: m[0][3]), expected):
    assert max(abs(actual[i][j]-target[i][j]) for i in range(3) for j in range(4)) < .002
assert any(node.type == "TEX_IMAGE" and node.image for m in bpy.data.materials if m.node_tree
           for node in m.node_tree.nodes)
back = root / "blender-return.usdc"
assert "FINISHED" in bpy.ops.wm.usd_export(filepath=str(back), export_materials=True, use_instancing=True)
stage = Usd.Stage.Open(str(back))
assert stage and any(p.IsA(UsdGeom.Mesh) for p in stage.Traverse())
assert sum(len(UsdGeom.PointInstancer(p).GetProtoIndicesAttr().Get())
           for p in stage.Traverse() if p.IsA(UsdGeom.PointInstancer)) == 3
print("BLENDER_RETURN", len(meshes), back.stat().st_size, flush=True)
