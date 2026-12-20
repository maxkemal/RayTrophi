"""Small Vulkan smoke test for the F13 matter bake compute shader.

This is intentionally independent of Studio.  It feeds the shader a liquid
and DEM-like point set, checks point packing, surface/foam accumulation and the
non-finite guard.  Run after ``sim_vfx_matter.comp`` has been compiled.
"""
from contextlib import ExitStack
from pathlib import Path
import struct
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SHADER = ROOT / "RayTrophiStudio/source/shaders/sim_vfx_matter.spv"


def run():
    try:
        import vulkan as vk
    except ImportError as exc:
        raise SystemExit("python vulkan is required") from exc
    if not SHADER.is_file():
        raise FileNotFoundError(SHADER)

    with ExitStack() as cleanup:
        app = vk.VkApplicationInfo(apiVersion=vk.VK_MAKE_VERSION(1, 2, 0))
        instance = vk.vkCreateInstance(vk.VkInstanceCreateInfo(pApplicationInfo=app), None)
        cleanup.callback(vk.vkDestroyInstance, instance, None)
        gpu = vk.vkEnumeratePhysicalDevices(instance)[0]
        family = next(i for i, p in enumerate(vk.vkGetPhysicalDeviceQueueFamilyProperties(gpu))
                      if p.queueFlags & vk.VK_QUEUE_COMPUTE_BIT)
        qinfo = vk.VkDeviceQueueCreateInfo(queueFamilyIndex=family, queueCount=1,
                                           pQueuePriorities=[1.0])
        device = vk.vkCreateDevice(gpu, vk.VkDeviceCreateInfo(pQueueCreateInfos=[qinfo]), None)
        cleanup.callback(vk.vkDestroyDevice, device, None)
        queue = vk.vkGetDeviceQueue(device, family, 0)
        props = vk.vkGetPhysicalDeviceMemoryProperties(gpu)
        pool = vk.vkCreateCommandPool(device, vk.VkCommandPoolCreateInfo(
            queueFamilyIndex=family,
            flags=vk.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT), None)
        cleanup.callback(vk.vkDestroyCommandPool, device, pool, None)
        cmd = vk.vkAllocateCommandBuffers(device, vk.VkCommandBufferAllocateInfo(
            commandPool=pool, commandBufferCount=1,
            level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY))[0]
        storage = vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER

        def make_buffer(data):
            usage = vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT
            obj = vk.vkCreateBuffer(device, vk.VkBufferCreateInfo(size=len(data), usage=usage,
                sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE), None)
            req = vk.vkGetBufferMemoryRequirements(device, obj)
            flags = vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            index = next(i for i in range(props.memoryTypeCount)
                         if req.memoryTypeBits & (1 << i) and
                         props.memoryTypes[i].propertyFlags & flags == flags)
            mem = vk.vkAllocateMemory(device, vk.VkMemoryAllocateInfo(
                allocationSize=req.size, memoryTypeIndex=index), None)
            cleanup.callback(vk.vkFreeMemory, device, mem, None)
            cleanup.callback(vk.vkDestroyBuffer, device, obj, None)
            vk.vkBindBufferMemory(device, obj, mem, 0)
            mapped = vk.vkMapMemory(device, mem, 0, len(data), 0)
            mapped[:] = data
            cleanup.callback(vk.vkUnmapMemory, device, mem)
            return obj, mapped

        def dispatch(buffers, push, groups):
            layout = vk.vkCreateDescriptorSetLayout(device,
                vk.VkDescriptorSetLayoutCreateInfo(pBindings=[
                    vk.VkDescriptorSetLayoutBinding(binding=i, descriptorType=storage,
                        descriptorCount=1, stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT)
                    for i in range(len(buffers))]), None)
            cleanup.callback(vk.vkDestroyDescriptorSetLayout, device, layout, None)
            dp = vk.vkCreateDescriptorPool(device, vk.VkDescriptorPoolCreateInfo(
                maxSets=1, pPoolSizes=[vk.VkDescriptorPoolSize(type=storage,
                descriptorCount=len(buffers))]), None)
            cleanup.callback(vk.vkDestroyDescriptorPool, device, dp, None)
            ds = vk.vkAllocateDescriptorSets(device, vk.VkDescriptorSetAllocateInfo(
                descriptorPool=dp, pSetLayouts=[layout]))[0]
            writes = [vk.VkWriteDescriptorSet(dstSet=ds, dstBinding=i,
                descriptorType=storage, descriptorCount=1,
                pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=b, offset=0, range=len(m))])
                for i, (b, m) in enumerate(buffers)]
            vk.vkUpdateDescriptorSets(device, len(writes), writes, 0, None)
            pl = vk.vkCreatePipelineLayout(device, vk.VkPipelineLayoutCreateInfo(
                pSetLayouts=[layout], pPushConstantRanges=[vk.VkPushConstantRange(
                    stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=len(push))]), None)
            cleanup.callback(vk.vkDestroyPipelineLayout, device, pl, None)
            code = SHADER.read_bytes()
            module = vk.vkCreateShaderModule(device, vk.VkShaderModuleCreateInfo(
                codeSize=len(code), pCode=code), None)
            cleanup.callback(vk.vkDestroyShaderModule, device, module, None)
            stage = vk.VkPipelineShaderStageCreateInfo(
                stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=module, pName="main")
            spec = vk.VkComputePipelineCreateInfo(layout=pl, stage=stage)
            pipe = vk.vkCreateComputePipelines(device, vk.VK_NULL_HANDLE, 1, [spec], None)[0]
            cleanup.callback(vk.vkDestroyPipeline, device, pipe, None)
            vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipe)
            vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, [ds], 0, None)
            vk.vkCmdPushConstants(cmd, pl, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, len(push),
                                  vk.ffi.from_buffer(push))
            vk.vkCmdDispatch(cmd, *groups)
            barrier = vk.VkMemoryBarrier(srcAccessMask=vk.VK_ACCESS_SHADER_WRITE_BIT,
                dstAccessMask=vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_HOST_READ_BIT)
            vk.vkCmdPipelineBarrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk.VK_PIPELINE_STAGE_HOST_BIT,
                0, 1, [barrier], 0, None, 0, None)

        rng = np.random.default_rng(13)
        points = np.zeros((480, 3), dtype=np.float32)
        points[:, 0] = rng.uniform(-.32, .32, len(points))
        points[:, 2] = rng.uniform(-.15, .15, len(points))
        points[:, 1] = .32 + .08*np.sin(13*points[:, 0]) + rng.uniform(-.04,.04,len(points))
        points[-40:] = rng.normal([.09,.55,0], [.025,.075,.035], (40,3))
        velocity = rng.normal(0.0, .55, points.shape).astype(np.float32)

        def run_point_case(count, edge):
            """Exercise the packed point path and its explicit zero padding."""
            local_rng = np.random.default_rng(1000 + count)
            local_points = local_rng.uniform(-.3, .3, (count, 3)).astype(np.float32)
            local_points[:, 1] += .4
            local_velocity = local_rng.normal(0.0, .45, (count, 3)).astype(np.float32)
            positions = make_buffer(local_points.tobytes())
            velocities = make_buffer(local_velocity.tobytes())
            # One uint32 error word follows edge*edge*2 packed words.
            output = make_buffer(b'\xff' * (edge * edge * 8 + 4))
            push = struct.pack("<4f3f3I", 0., .4, 0., .4, .03, 1 / 60,
                               1., count, edge, 3)
            vk.vkResetCommandBuffer(cmd, 0)
            vk.vkBeginCommandBuffer(cmd, vk.VkCommandBufferBeginInfo())
            dispatch([positions, velocities, output], push,
                     (edge * edge * 2 // 128 + 1, 1, 1))
            push = struct.pack("<4f3f3I", 0., .4, 0., .4, .03, 1 / 60,
                               1., count, edge, 0)
            dispatch([positions, velocities, output], push, ((count + 127) // 128, 1, 1))
            vk.vkEndCommandBuffer(cmd)
            vk.vkQueueSubmit(queue, 1, [vk.VkSubmitInfo(pCommandBuffers=[cmd])],
                             vk.VK_NULL_HANDLE)
            vk.vkQueueWaitIdle(queue)
            words = np.frombuffer(bytes(output[1]), dtype=np.uint32)
            assert words[-1] == 0, f"{count} point shader error flag {words[-1]}"
            packed_words = edge * edge * 2
            assert np.count_nonzero(words[count * 4:packed_words]) == 0, \
                f"{count}/{edge}: point padding was written"
            unpacked = words[:count * 4].view(np.float16).reshape(count, 8)
            expected = (local_points - [0, .4, 0]) / .4
            np.testing.assert_allclose(unpacked[:, :3], expected, atol=.0005)
            np.testing.assert_allclose(unpacked[:, 3], .075, atol=.0001)
            np.testing.assert_allclose(unpacked[:, 4:7], local_velocity / 24, atol=.0001)
            return bytes(output[1][:packed_words * 4])

        point_payload_100k = None
        for count, edge in ((10_000, 144), (50_000, 320),
                            (100_000, 448), (131_072, 512)):
            payload = run_point_case(count, edge)
            if count == 100_000:
                point_payload_100k = payload
            print(f"Packed points GPU case passed: {count} points, edge {edge}")

        positions = make_buffer(points.tobytes())
        velocities = make_buffer(velocity.tobytes())

        # Surface mode has a larger, separate target.  Run both foam settings
        # so a zero foam gain cannot accidentally write the foam channel.
        surface_results = []
        for foam_gain in (0., 1.):
            surface = make_buffer(b'\xff' * (32768 * 12 + 4))
            vk.vkResetCommandBuffer(cmd, 0)
            vk.vkBeginCommandBuffer(cmd, vk.VkCommandBufferBeginInfo())
            push = struct.pack("<4f3f3I", 0., .4, 0., .4, .03, 1 / 60,
                               foam_gain, len(points), 128, 1)
            dispatch([positions, velocities, surface], push[:-4]+struct.pack("<I", 4),
                     (32768*3//128+1, 1, 1))
            dispatch([positions, velocities, surface], push,
                     ((len(points) + 127) // 128, 1, 1))
            push = struct.pack("<4f3f3I", 0., .4, 0., .4, .03, 1 / 60,
                               foam_gain, len(points), 128, 2)
            dispatch([positions, velocities, surface], push, (32768 // 128, 1, 1))
            vk.vkEndCommandBuffer(cmd)
            vk.vkQueueSubmit(queue, 1, [vk.VkSubmitInfo(pCommandBuffers=[cmd])], vk.VK_NULL_HANDLE)
            vk.vkQueueWaitIdle(queue)
            words_surface = np.frombuffer(surface[1], dtype=np.uint32)
            assert words_surface[-1] == 0, f"surface shader error flag {words_surface[-1]}"
            surface_results.append(words_surface[:32768].copy())
        density = surface_results[0] & 255
        assert 0 < np.count_nonzero(density) < 32768
        assert np.array_equal(density, surface_results[1] & 255)
        foam_off = (surface_results[0] >> 8) & 0xff
        foam_on = (surface_results[1] >> 8) & 0xff
        assert np.count_nonzero(foam_off) == 0 and np.count_nonzero(foam_on) > 0

        edge = 32
        bad = points.copy()
        bad[0, 0] = np.nan
        bad_positions = make_buffer(bad.tobytes())
        bad_output = make_buffer(bytes(edge * edge * 8 + 4))
        vk.vkResetCommandBuffer(cmd, 0)
        vk.vkBeginCommandBuffer(cmd, vk.VkCommandBufferBeginInfo())
        push = struct.pack("<4f3f3I", 0., .4, 0., .4, .03, 1 / 60, 1., len(points), edge, 0)
        dispatch([bad_positions, velocities, bad_output], push,
                 ((len(points) + 127) // 128, 1, 1))
        vk.vkEndCommandBuffer(cmd)
        vk.vkQueueSubmit(queue, 1, [vk.VkSubmitInfo(pCommandBuffers=[cmd])], vk.VK_NULL_HANDLE)
        vk.vkQueueWaitIdle(queue)
        assert np.frombuffer(bad_output[1], dtype=np.uint32)[-1] != 0, "NaN was not rejected"
        print("F13 matter points/surface/foam GPU smoke passed",
              "and NaN guard passed")
    return np.stack(surface_results).tobytes(), point_payload_100k


def playback(result):
    payload, point_frame = result
    from tempfile import TemporaryDirectory
    from test_fx_asset_draw import render
    from fx_asset import write
    with TemporaryDirectory() as folder:
        path = Path(folder) / "surface.rtvfx"
        write(path, "liquid", 128, 2, "surface", False, .5, {}, payload)
        plain, foam = render(path, .01), render(path, .99)
        covered = np.count_nonzero(plain[:, :, 3])
        assert 0 < covered < plain.shape[0]*plain.shape[1]//2
        assert np.abs(foam.astype(float) - plain).max() > 8
        print("Surface draw and foam response passed", covered)
        if point_frame is None:
            raise AssertionError("100K point payload was not produced by the compute test")
        points_path = Path(folder) / "points_100k.rtvfx"
        write(points_path, "liquid", 448, 2, "points", False, .5, {},
              point_frame + point_frame)
        drawn = render(points_path, .5)
        drawn_pixels = np.count_nonzero(drawn[:, :, 3])
        assert drawn_pixels > 0, "100K point asset produced no visible pixels"
        print("100K point draw passed", drawn_pixels)
        return plain, foam


if __name__ == "__main__":
    playback(run())
