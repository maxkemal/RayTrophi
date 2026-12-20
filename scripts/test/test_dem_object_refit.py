"""Standalone Vulkan test for DEM rigid transforms and bottom-up swept BVH refit."""
from contextlib import ExitStack
from pathlib import Path
import struct

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SHADER = ROOT / "RayTrophiStudio/source/shaders/sim_dem_object_refit.spv"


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
            # Keep the CFFI entry point alive when the stage is copied by value.
            entry = vk.ffi.new("char[]", b"main")
            stage = vk.VkPipelineShaderStageCreateInfo(
                stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=module, pName=entry)
            info = vk.VkComputePipelineCreateInfo(layout=pl, stage=stage)
            pipe = vk.vkCreateComputePipelines(device, vk.VK_NULL_HANDLE, 1, [info], None)[0]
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

        # Two rigid objects and one directly supplied world-space mesh.
        dt = .25
        poses = np.zeros((3, 8, 4), dtype='<f4')
        poses[0, 0, :3] = [2, 3, 1]
        poses[0, 1:4, :3] = np.eye(3)
        poses[0, 1:4, 3] = [4, 0, 5]
        poses[0, 4:7, 3] = [8, -12, 16]
        poses[1, 0, :3] = [1, 2, 3]
        poses[1, 1:4, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        poses[1, 1:4, 3] = [-4, 3, 2]
        poses[1, 4:7, :3] = (poses[1, 1:4, :3] - np.eye(3)) / dt
        poses[1, 4:7, 3] = [-20, 4, -4]
        poses[2, 7, 0] = 1.
        # Four leaves with two faces in the last leaf. Internal indices are
        # absolute, including the nonzero base at the first internal level.
        owners = np.repeat([0, 0, 1, 2, 2], 3)
        corners = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 1]], dtype='<f4')
        origins = np.array([[2, 3, 1], [4, 5, 3], [1, 2, 3],
                            [10, 4, 7], [12, 2, 9]], dtype='<f4')
        start = (origins[:, None, :] + corners).reshape(-1, 3)
        local = np.zeros((len(start), 4), dtype='<f4')
        local[:, :3] = start
        local.view('<u4')[:, 3] = owners
        local[9:, :3] = -999  # direct rows must never use local coordinates
        end = start.copy()
        end[:6] += [2, -3, 4]
        for i, (x, y, z) in enumerate(start[6:9], 6):
            end[i] = [-4 - (y - 2), 3 + (x - 1), 2 + (z - 3)]
        end[9:] += [-1, 3, -5]
        expected = np.stack((end, (end - start) / dt))
        world = np.full_like(expected, np.nan)
        world[:, 9:] = expected[:, 9:]
        nodes = np.full((7, 8), np.nan, dtype='<f4')
        children = np.array([[1, 2], [3, 4], [5, 6], [0x80000000, 1],
                             [0x80000001, 1], [0x80000002, 1], [0x80000003, 2]], dtype='<u4')
        nodes.view('<u4')[:, [3, 7]] = children
        records = make_buffer(poses.tobytes() + local.tobytes())
        vertices = make_buffer(world.tobytes())
        tree = make_buffer(nodes.tobytes())
        vk.vkBeginCommandBuffer(cmd, vk.VkCommandBufferBeginInfo())
        for mode, count, base in [(0, len(start), 0), (1, 4, 3), (1, 2, 1), (1, 1, 0)]:
            push = struct.pack("<5If", mode, count, base, len(start) // 3, len(poses), dt)
            dispatch([records, vertices, tree], push, ((count + 127) // 128, 1, 1))
        vk.vkEndCommandBuffer(cmd)
        vk.vkQueueSubmit(queue, 1, [vk.VkSubmitInfo(pCommandBuffers=[cmd])], vk.VK_NULL_HANDLE)
        vk.vkQueueWaitIdle(queue)
        result = np.frombuffer(vertices[1], dtype='<f4').reshape(world.shape)
        np.testing.assert_allclose(result, expected, atol=1e-6)
        actual = np.frombuffer(tree[1], dtype='<f4').reshape(nodes.shape)
        np.testing.assert_array_equal(actual.view('<u4')[:, [3, 7]], children)
        for i, (first, stop) in enumerate([(0, 15), (0, 6), (6, 15), (0, 3),
                                           (3, 6), (6, 9), (9, 15)]):
            sweep = np.vstack((start[first:stop], end[first:stop]))
            np.testing.assert_allclose(actual[i, :3], sweep.min(axis=0), atol=1e-6)
            np.testing.assert_allclose(actual[i, 4:7], sweep.max(axis=0), atol=1e-6)
        print("PASS DEM GPU refit: translation, rotation, direct mesh, swept leaves and parents")


if __name__ == "__main__":
    run()
