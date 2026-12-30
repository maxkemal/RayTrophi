"""Offline route guard; live Studio proof is rt_hair_style_update_ipc.py."""
from pathlib import Path
s=Path(__file__).resolve().parents[2]/"RayTrophiStudio/source/src"
def part(rel,a,b):
    return (s/rel).read_text("utf-8").split(a,1)[1].split(b,1)[0]
af="Api/RtApiHair.cpp"
update=part(af,"Result updateHairGroom(","Result restyleHairGroom(")
untouched=update.split("if(!plan.reseed)",1)[1].split("Hair::HairGroom before",1)[0]
assert "return Result::success()" in untouched and "regenerateGroom(" not in untouched
assert update.index("if(!plan.reseed)")<update.index("system.regenerateGroom(")
assert "next.defaultMaterialID=groom->params.defaultMaterialID" in update
preset=part(af,"Result applyHairPreset(","Result trimHairGroom(")
assert "return updateHairGroom(groom_name, s, nullptr)" in preset
command=part(af,"class HairInPlaceCommand","void applyHairLighting(")
assert "if(plan_.guides())guidesBefore_=g.guides" in command
assert "if(plan_.guides())g->guides=forward?guidesAfter_:guidesBefore_" in command
assert "if(plan_.shape) system.restyleGroom(name_)" in command
assert "if(!plan_.shape&&(plan_.children||plan_.guides()))Hair::GroomEdit::refreshChildren" in command
assert "if(plan_.dynamics||plan_.shape||plan_.length)Hair::GuideDynamics::forget" in command
assert "system.markDirty(name_)" in command and "Type::Generic" in command
assert all(x not in command for x in ["removeGroom(","appendGroom(","regenerateGroom("])
sf="Hair/HairSystem.cpp"
children=part(sf,"void GroomEdit::refreshChildren(","void HairSystem::buildBVH(")
assert "ChildSurface::generate(" in children and "frameSurface(system,groom" in children
assert "system.proceduralChildren()" in children
assert all(x not in children for x in ["restyleGroom(","GuideDynamics::solve(","regenerateGroom("])
dirty=part(sf,"void HairSystem::markDirty(","void HairSystem::rebindGroomsToScene(")
assert "m_statsDirty = true" in dirty and "m_bvhDirty = true" in dirty
print("PASS hair.update/apply_preset split; visibility/child undo do not copy/reseed/solve guides; shared child generator + dirty caches.")
