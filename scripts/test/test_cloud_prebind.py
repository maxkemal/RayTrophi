"""Offline structural guard. Re-run --combined on a rebuilt validation Player."""
from pathlib import Path

base = Path(__file__).resolve().parents[2] / "RayTrophiStudio/source/src/Backend"


def read(name):
    return (base / name).read_text(encoding="utf-8")


backend = read("VulkanBackend.cpp")
prepare = read("CloudRasterBindings.inl")
record = backend.split("void VulkanBackendAdapter::recordCloudRasterPass(", 1)[1].split("\n}", 1)[0]
for mutation in ("ensureCloudRasterTargets(", "vkUpdateDescriptorSets(", "drainInteractiveViewportInFlight("):
    assert mutation in prepare and mutation not in record, mutation
assert (prepare.index("drainInteractiveViewportInFlight(") < prepare.index("ensureCloudRasterTargets(")
        < prepare.index("vkUpdateDescriptorSets("))
targets = read("VulkanDeviceClouds.cpp").split("bool VulkanDevice::ensureCloudRasterTargets(", 1)[1]
assert "waitIdle(" not in targets.split("\n}", 1)[0]
assert "m_cloudBoundPreviewSet !=" in prepare and "targetsRecreated" in prepare
assert "m_cloudRasterWritten = false" in prepare and "m_cloudRasterWritten = true" in record
for src, begin in ((backend, "beginSingleTimeCommands("),
                   (read("VulkanViewportBackend.cpp"), "m_rasterFrameRing->beginFrame(")):
    assert src.count('#include "CloudRasterBindings.inl"') == 1
    frame = src.split('#include "CloudRasterBindings.inl"', 1)[1]
    assert (frame.index("prepareCloudRasterBindings(") < frame.index(begin)
            < frame.index("recordMaterialPreviewShadowPass(cmd)")
            < frame.index("if (cloudsPrepared)") < frame.index("recordCloudRasterPass(cmd,"))
    destroy = src.split("m_interactiveViewport.materialPreviewDescPool = VK_NULL_HANDLE;", 1)[1]
    assert "m_cloudBoundPreviewSet = VK_NULL_HANDLE;" in destroy.split("}", 1)[0]
print("PASS cloud descriptors prepared before both command buffers and invalidated on pool teardown")

coverage = read("../Viewport/MaterialPreviewCoverage.cpp")
service = coverage.split("void VulkanViewportBackend::serviceMaterialPreviewFeatureSpec()", 1)[1]
assert service.index("activate(parked.opaque, parked.covered)") < service.index("readSpirv(")
for key in ("parked.mask == next", "parked.pages == nextPages", "parked.profile == profileKey"):
    assert key in service
assert "m_mpSpecRecipe.reset();" in read("VulkanViewportBackend.cpp")
vfx = read("TransientVfxRaster.cpp")
for key in ("r.pipelineDevice == r.device", "r.pipelineFormat == r.format",
            "r.clipBindings == clipBindings", "r.shaderDir == dir"):
    assert key in vfx
assert "TransientVfxRaster::release(this, keepPipeline)" in read("VulkanViewportBackend.cpp")
print("PASS material and VFX reuse guards (source checks only)")
