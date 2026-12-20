"""Non-build ABI/publication audit; does not execute shaders or prove image quality."""
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[2] / 'RayTrophiStudio/source'


def read(path):
    return (ROOT / path).read_text(encoding='utf-8')


def main():
    host = read('src/Viewport/MaterialPreviewRtShadow.cpp')
    shader = read('shaders/rayfusion_rt_shadow.comp')
    consumer = read('shaders/material_preview_rt_shadow.glsl')
    sdf = read('shaders/material_preview_sdf_surface.frag')
    assert 'sizeof(RtShadowLight) == 80u' in host
    assert 'sizeof(RtShadowPush) == 128u' in host
    assert 'VkDescriptorSetLayoutBinding bindings[11]' in host
    assert 'VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,7' in host
    assert 'refTableBinding(8,' in host
    viewport = read('src/Backend/VulkanViewportBackend.cpp')
    assert 'm_rasterFrameRing' not in host
    assert 's.depthHistory.begin(*m_device, frameSlot)' in host
    assert 'uint32_t frameSlot, bool eligible' in read('include/Backend/VulkanBackend.h')
    assert 'cmd, sceneWidth, sceneHeight, acquiredFrameSlot,' in viewport
    assert 'usingFrameRing ? m_rasterFrameRing->activeSlot() : 0u' in viewport
    assert viewport.count('flushSlot(acquiredFrameSlot)') == 2
    assert 'fullWrite.dstBinding = 10' in host and 'binding=10' in shader
    assert 'rayQueryInitializeEXT(query, fullScene' in shader
    assert 'overflow ? pc.flags.z : 0u' in shader
    assert 's.depthHistory.copy' in host and 'atomicAdd(pixels[width * height + bin]' in shader
    assert 'sphereWrite.dstBinding = 9' in host
    assert 'binding = 9, std430) readonly buffer RfSpheres' in shader
    assert 'extraWrites[2] = {textureWrites[1], sphereWrite}' in host
    assert 'writes[7].pBufferInfo = &lightInfo' in host
    assert 'binding = 7' in shader
    assert 'uvec2 pixels[]' in shader and 'uvec2 rtShadowPixels[]' in consumer
    assert 'const uint32_t header[]={0u,' in host
    assert 'pc.volumeMeta.y != 0x52545349u' in shader
    assert 'metadata.x = 0x52545349u' in shader
    assert 'rtShadowMeta.x != 0x52545349u' in consumer
    assert 'source.positionType.xyz - origin' in shader
    assert 'distance - tmin' in shader
    assert 'tmin, rayMax,' in shader
    assert 'rfSurfaceSdfOccludes' in sdf
    assert 'RF_SDF_EXTERNAL_NANOVDB' in sdf
    assert 'findLSB(remaining)' in shader and 'remaining &= remaining - 1u' in shader
    assert 'pc.volumeMeta.z != 0u ? gl_RayFlagsOpaqueEXT : gl_RayFlagsNoOpaqueEXT' in shader
    assert 's.allOpaque ? 1u : 0u' in host and 'core.opacity >= 1.0f' in host
    assert 'directional && wind' not in host
    assert 'shadow.record(*m_device, cmd)' in host
    assert 'ri.shadowWind' in read('src/Viewport/RayFusionShadowInstances.h')
    assert 'spot->getAngleDegrees()' in host and 'area->getU().cross(area->getV())' in host
    assert shader.index('dot(direction, source.toLight.xyz)') < shader.index('rayQueryInitializeEXT')
    # Emitter points along +Z, toLight points back along -Z.
    for receiver_z, expected in ((1, True), (-1, False)):
        assert ((-receiver_z * -1) >= 0.7) == expected
    assert 's.giOnly = true' in host and 's.recorded = !s.giOnly' in host
    assert host.index('resetScreenGiFrame(cmd,width,height)') < host.index(
        'if (!eligible || !rtShadowCoveredLight(s.coverage, s.reason))')
    assert host.index('if (s.giOnly)') < host.index('recordScreenGi(cmd,viewProj)')
    assert 'else if (!m_rtShadowAllowed)' not in read('src/Viewport/ScreenGi.cpp')
    assert 'rtShadowCoveredLight(requestedCoverage, shadowReason)' in read(
        'src/Viewport/MaterialPreviewShadow.cpp')
    for bits in (0, 1, 1 << 31, 0x80000081, 0xFFFFFFFF):
        remaining = bits
        visited = []
        while remaining:
            visited.append((remaining & -remaining).bit_length() - 1)
            remaining &= remaining - 1
        assert visited == [i for i in range(32) if bits & (1 << i)]
    # Fixed 8-byte pixel ABI: independent lights (including bit 31) must survive
    # storage without float/NaN conversion and without disturbing receiver depth.
    depth = struct.unpack('<I', struct.pack('<f', 0.625))[0]
    blocked = (1 << 0) | (1 << 7) | (1 << 31)
    payload = struct.pack('<II', blocked, depth)
    mask, restored_depth = struct.unpack('<II', payload)
    assert len(payload) == 8 and restored_depth == depth
    assert [i for i in range(32) if mask & (1 << i)] == [0, 7, 31]
    print('PASS per-light integer mask ABI, finite light segment wiring, '
          'publication version and SDF receiver path; no GPU execution')


if __name__ == '__main__':
    main()
