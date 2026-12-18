"""Exercise the production DEM support selection on Vulkan without launching Studio."""
from contextlib import ExitStack
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "RayTrophiStudio/source/shaders/sim_matter_grain.glsl"


def selection_shader():
    text = SOURCE.read_text(encoding="utf-8")
    arrays = text[text.index("// One list serves"):text.index("// Moving colliders:")]
    end = "manifold_count = unique_count;"
    selection = text[text.index("// Compare unsigned distance"):text.index(end) + len(end)]
    patch = next(line for line in text.splitlines() if line.startswith("const uint PATCH_KEY "))
    # The production block closes both the leaf loop and the traversal loop.
    return """#version 450
layout(local_size_x=1) in;
layout(binding=0, std430) readonly buffer Candidates { vec4 items[]; };
layout(binding=1, std430) buffer Results { uint diagnostics[]; };
layout(push_constant) uniform Input { uint count; } pc;
""" + patch + """
void main() {
    float r = 1.0;
    uint manifold_count = 0u;
    """ + arrays + """
    for (uint leaf = 0u; leaf < 1u; ++leaf) {
        for (uint k = 0u; k < pc.count; ++k) {
            vec3 n = items[2*k].xyz;
            float d = items[2*k].w;
            vec3 wall = items[2*k+1].xyz;
            uint shell = floatBitsToUint(items[2*k+1].w);
            """ + selection + """
    diagnostics[0] = manifold_count;
    for (uint i = 0u; i < manifold_count; ++i) {
        diagnostics[8 + 3*i] = manifold_key[i] & 0x3fffffffu;
        diagnostics[9 + 3*i] = floatBitsToUint(manifold_d[i]);
        diagnostics[10 + 3*i] = floatBitsToUint(manifold_v[i].x);
    }
}
"""


def exercise(shader, run_case=None):
    try:
        import vulkan as vk
    except ImportError as exc:
        raise SystemExit("python vulkan is required") from exc
    if not shader.is_file():
        raise FileNotFoundError(shader)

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
            eligible = [i for i in range(props.memoryTypeCount)
                        if req.memoryTypeBits & (1 << i) and
                        props.memoryTypes[i].propertyFlags & flags == flags]
            index = max(eligible, key=lambda i: props.memoryTypes[i].propertyFlags &
                        vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
            mem = vk.vkAllocateMemory(device, vk.VkMemoryAllocateInfo(
                allocationSize=req.size, memoryTypeIndex=index), None)
            cleanup.callback(vk.vkFreeMemory, device, mem, None)
            cleanup.callback(vk.vkDestroyBuffer, device, obj, None)
            vk.vkBindBufferMemory(device, obj, mem, 0)
            mapped = vk.vkMapMemory(device, mem, 0, len(data), 0)
            mapped[:] = data
            cleanup.callback(vk.vkUnmapMemory, device, mem)
            return obj, mapped

        def dispatch(buffers, push, groups, more=()):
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
            code = shader.read_bytes()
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
            barrier = vk.VkMemoryBarrier(srcAccessMask=vk.VK_ACCESS_SHADER_WRITE_BIT,
                dstAccessMask=vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT |
                vk.VK_ACCESS_HOST_READ_BIT)
            for data in (push, *more):
                vk.vkCmdPushConstants(cmd, pl, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, len(data),
                                      vk.ffi.from_buffer(data))
                vk.vkCmdDispatch(cmd, *groups)
                vk.vkCmdPipelineBarrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk.VK_PIPELINE_STAGE_HOST_BIT,
                    0, 1, [barrier], 0, None, 0, None)

        if run_case is not None:
            def record(buffers, constants, groups):
                vk.vkResetCommandBuffer(cmd, 0)
                vk.vkBeginCommandBuffer(cmd, vk.VkCommandBufferBeginInfo())
                dispatch(buffers, constants[0], groups, constants[1:])
                vk.vkEndCommandBuffer(cmd)
                info = vk.VkSubmitInfo(pCommandBuffers=[cmd])
                def replay():
                    vk.vkQueueSubmit(queue, 1, [info], vk.VK_NULL_HANDLE)
                    vk.vkQueueWaitIdle(queue)
                return replay

            return run_case(make_buffer, record)

        def check(candidates, expected, clipped=0):
            data = np.zeros((len(candidates), 8), dtype="<f4")
            for i, (key, distance, speed) in enumerate(candidates):
                data[i, :5] = (0, 1, 0, distance, speed)
                data.view("<u4")[i, 7] = key | (0x40000000 if distance < 0 else 0)
            inputs = make_buffer(data.tobytes())
            result = make_buffer(bytes(256))
            vk.vkResetCommandBuffer(cmd, 0)
            vk.vkBeginCommandBuffer(cmd, vk.VkCommandBufferBeginInfo())
            dispatch([inputs, result], struct.pack("<I", len(data)), (1, 1, 1))
            vk.vkEndCommandBuffer(cmd)
            submit = vk.VkSubmitInfo(pCommandBuffers=[cmd])
            vk.vkQueueSubmit(queue, 1, [submit], vk.VK_NULL_HANDLE)
            vk.vkQueueWaitIdle(queue)
            bits = np.frombuffer(result[1], dtype="<u4")
            values = bits.view("<f4")
            assert bits[0] == len(expected) and bits[6] == clipped, (bits, expected)
            actual = sorted((bits[8+3*i], values[9+3*i], values[10+3*i])
                            for i in range(int(bits[0])))
            np.testing.assert_allclose(actual, sorted(expected), atol=1e-6, rtol=0)

        independent = [(i, .02 * i, 0) for i in range(1, 14)]
        for n in (5, 12, 13):
            check(independent[:n], independent[:min(12, n)], int(n > 12))
        check(independent[::-1], independent[:12], 1)
        check(independent[:12] + [(15, -.4, 0)], independent[:11] + [(15, -.4, 0)], 1)
        check([(9, -.8, 0), (9, -.1, 0)], [(9, -.1, 0)])
        check([(9, -.1, 0), (9, -.8, 0)], [(9, -.1, 0)])
        check([(9, .2, 0), (4, .2, 0), (8, .2, 0)], [(4, .2, 0)])
        check([(9, .2, 0), (4, .3, 0), (4, .2, 0)], [(4, .2, 0)])
        check([(9, .2, 1), (4, .2, -1)], [(9, .2, 1), (4, .2, -1)])
        print("PASS DEM Vulkan supports: 5/12/13, signed depth, duplicates, moving walls")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        shader = Path(tmp) / "supports.spv"
        subprocess.run(["glslc", "-fshader-stage=compute", "--target-env=vulkan1.2",
                        "-O", "-", "-o", str(shader)], input=selection_shader(),
                       text=True, check=True)
        subprocess.run(["spirv-val", "--target-env", "vulkan1.2", str(shader)], check=True)
        exercise(shader)
