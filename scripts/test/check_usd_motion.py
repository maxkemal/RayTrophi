"""Blender background test. Pass the native fixture directory after --."""
from pathlib import Path
import sys

import bpy
from pxr import Usd, UsdGeom, UsdSkel

directory = Path(sys.argv[sys.argv.index("--") + 1])
for ext in ("usd", "usda", "usdc", "usdz"):
    path = directory / ("motion." + ext)
    stage = Usd.Stage.Open(str(path))
    assert stage.GetTimeCodesPerSecond() == 24 and stage.GetEndTimeCode() == 24
    root = UsdSkel.Root.Get(stage, "/World/Rig0")
    skeleton = UsdSkel.Skeleton.Get(stage, "/World/Rig0/Skeleton")
    variants = skeleton.GetPrim().GetVariantSets().GetVariantSet("clip")
    assert variants.GetVariantSelection() == "A0_Right"
    mesh = next(p for p in root.GetPrim().GetChildren() if p.IsA(UsdGeom.Mesh))
    prop = next(p for p in stage.Traverse() if p.GetName().endswith("_Prop"))
    assert UsdGeom.Xformable(prop).GetLocalTransformation(24).ExtractTranslation()[1] == 1
    stage.SetEditTarget(stage.GetSessionLayer())
    rigid = next(p for p in stage.Traverse() if p.GetName().endswith("_Rigid"))
    selection = rigid.GetVariantSets().GetVariantSet("clip")
    for key, y in (("A0_Up", 1), ("A1_Down", 0)):
        assert selection.SetVariantSelection(key)
        assert UsdGeom.Xformable(rigid).GetLocalTransformation(24).ExtractTranslation()[1] == y
    for clip, sign in (("A0_Right", 1), ("A1_Left", -1)):
        assert variants.SetVariantSelection(clip)
        cache = UsdSkel.Cache()
        cache.Populate(root, Usd.PrimDefaultPredicate)
        query = cache.GetSkelQuery(skeleton)
        skin = cache.GetSkinningQuery(mesh)
        assert query and skin
        for frame in (0, 12, 24):
            points = UsdGeom.Mesh(mesh).GetPointsAttr().Get()
            transforms = query.ComputeSkinningTransforms(frame)
            assert skin.ComputeSkinnedPoints(transforms, points, frame)
            assert abs(points[0][0] - sign * 1.5 * frame / 24) < 1e-5
    print("SKIN_OK", ext)

bpy.ops.wm.read_factory_settings(use_empty=True)
assert "FINISHED" in bpy.ops.wm.usd_import(filepath=str(directory / "motion.usdz"))
armature, = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
assert len(armature.data.bones) == 2
body, = [o for o in bpy.context.scene.objects
         if any(m.type == "ARMATURE" for m in o.modifiers)]


def vertex(frame):
    bpy.context.scene.frame_set(frame)
    evaluated = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return evaluated.matrix_world @ evaluated.data.vertices[0].co


start, end = vertex(0), vertex(24)
print("BLENDER_SKIN", start, end)
assert abs(start.x - 5) < 1e-4 and abs(end.x - 6.5) < 1e-4

# Also exercise an independent writer: Blender exports a Z-up SkelRoot.
bpy.context.scene.frame_start = 0
bpy.context.scene.frame_end = 24
bpy.context.scene.frame_set(0)
bpy.ops.object.select_all(action="DESELECT")
body.select_set(True)
armature.select_set(True)
assert "FINISHED" in bpy.ops.wm.usd_export(
    filepath=str(directory / "blender-motion.usdc"),
    selected_objects_only=True, export_animation=True,
    export_armatures=True, export_materials=False,
)
