"""Narrow offline call-path guard; does not replace live backend/undo acceptance."""
import re
from pathlib import Path
s=Path(__file__).resolve().parents[2]/"RayTrophiStudio/source/src"
def part(rel,left,right):
    return (s/rel).read_text("utf-8").split(left,1)[1].split(right,1)[0]
core=part("Api/RtApiHair.cpp","void applyHairMaterial(","Result getHairCinematicBounces(")
pub=part("Render/Renderer.cpp","void Renderer::setHairMaterial(","bool Renderer::isCPUAccumulationComplete")
optix=part("Render/OptixWrapper.cpp","void OptixWrapper::updateHairMaterialsOnly(","\n}")
for text in [core,pub,optix]:
    for forbidden in ["uploadHairToGPU(","buildBVH(","regenerate","generateOnMesh(","uploadHairStrands(","uploadHairGuidesGPU(","clearHairGeometry(","buildHairGeometry("]:
        assert forbidden not in re.sub(r"//[^\n]*","",text),forbidden
assert "ctx.renderer.setHairMaterial(" in core and "type::generic" in core.lower()
assert "applyHairMaterial(ctx,name_,before_)" in core and "applyHairMaterial(ctx,name_,after_)" in core
assert "uploadHairMaterials(allMaterials)" in pub and "updateHairMaterialsOnly(hairSystem)" in pub
assert "packTransfer(" in pub and "!groom->isVisible" in pub and "groom->guides.empty()" in pub and "vk->hairGpuActive() && groom->params.pointsPerStrand < 4" in pub
assert "updateCurveMaterial(" in optix
create=part("Api/RtApiHair.cpp","Result createHairGroom(","Result removeHairGroom(")
assert create.index("std::nullopt,*created")<create.index("system.removeGroom(name)")
assert create.index("std::nullopt,std::move(eg)")<create.index("system.removeGroom(egName)")
assert "runAtomic(*g_ctx, commands.size()" in create
for rel,anchor,end in [("Api/RtIpc.cpp",'if(params.contains("material_params"))','if(params.contains("cinematic_bounces"))'),("Api/RtPython.cpp",'if(kwargs.contains("material_params"))','if(kwargs.contains("cinematic_bounces"))')]:
    b=part(rel,anchor,end);assert "updateHairMaterialParams(" in b and "return" in b and "updateHairGroom(" not in b
print("PASS physical edit, undo and redo dispatch to material-only renderer; both Vulkan slot filters and OptiX material-only route; all creation budgets captured before registry removal.")
