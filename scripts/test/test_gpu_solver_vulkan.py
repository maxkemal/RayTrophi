"""Optional hardware check. Requires Python vulkan, numpy, scipy, Pillow and Vulkan 1.2."""
from contextlib import ExitStack
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/vfx"))


def run(side=96, shape=(32, 32, 32)):
    import numpy as np
    import vulkan as vk
    from bake_volume_library import pack
    from bc7_volume import encode, decode

    with ExitStack() as cleanup:
        app = vk.VkApplicationInfo(apiVersion=vk.VK_MAKE_VERSION(1, 2, 0))
        instance = vk.vkCreateInstance(vk.VkInstanceCreateInfo(pApplicationInfo=app), None)
        cleanup.callback(vk.vkDestroyInstance, instance, None)
        for gpu in vk.vkEnumeratePhysicalDevices(instance):
            features = vk.VkPhysicalDeviceBufferDeviceAddressFeatures()
            vk.vkGetPhysicalDeviceFeatures2(gpu, vk.VkPhysicalDeviceFeatures2(pNext=features))
            if features.bufferDeviceAddress:
                break
        else:
            raise RuntimeError("no device with buffer device address")
        print(vk.vkGetPhysicalDeviceProperties(gpu).deviceName)
        family = next(i for i, prop in enumerate(vk.vkGetPhysicalDeviceQueueFamilyProperties(gpu))
                      if prop.queueFlags & vk.VK_QUEUE_COMPUTE_BIT)
        queue_info = vk.VkDeviceQueueCreateInfo(queueFamilyIndex=family, queueCount=1,
                                                pQueuePriorities=[1.])
        enabled = vk.VkPhysicalDeviceBufferDeviceAddressFeatures(bufferDeviceAddress=True)
        info = vk.VkDeviceCreateInfo(pQueueCreateInfos=[queue_info], pNext=enabled)
        device = vk.vkCreateDevice(gpu, info, None)
        cleanup.callback(vk.vkDestroyDevice, device, None)
        queue = vk.vkGetDeviceQueue(device, family, 0)
        memory = vk.vkGetPhysicalDeviceMemoryProperties(gpu)
        pool = vk.vkCreateCommandPool(device, vk.VkCommandPoolCreateInfo(
            queueFamilyIndex=family), None)
        cleanup.callback(vk.vkDestroyCommandPool, device, pool, None)
        allocation = vk.VkCommandBufferAllocateInfo(commandPool=pool, commandBufferCount=1,
                                                     level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY)
        cmd = vk.vkAllocateCommandBuffers(device, allocation)[0]
        storage = vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
        size = vk.VkDescriptorPoolSize(type=storage, descriptorCount=3)
        descriptors = vk.vkCreateDescriptorPool(device, vk.VkDescriptorPoolCreateInfo(
            maxSets=2, pPoolSizes=[size]), None)
        cleanup.callback(vk.vkDestroyDescriptorPool, device, descriptors, None)

        def buffer(data):
            # Core BDA flags are missing in some Python Vulkan binding versions.
            desc = vk.VkBufferCreateInfo(size=len(data), usage=vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                         | 0x20000, sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE)
            obj = vk.vkCreateBuffer(device, desc, None)
            req = vk.vkGetBufferMemoryRequirements(device, obj)
            flags = vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            index = next(i for i in range(memory.memoryTypeCount)
                         if req.memoryTypeBits & (1 << i) and
                         memory.memoryTypes[i].propertyFlags & flags == flags)
            alloc = vk.VkMemoryAllocateInfo(allocationSize=req.size, memoryTypeIndex=index,
                                             pNext=vk.VkMemoryAllocateFlagsInfo(flags=2))
            mem = vk.vkAllocateMemory(device, alloc, None)
            cleanup.callback(vk.vkFreeMemory, device, mem, None)
            cleanup.callback(vk.vkDestroyBuffer, device, obj, None)
            vk.vkBindBufferMemory(device, obj, mem, 0)
            mapped = vk.vkMapMemory(device, mem, 0, len(data), 0)
            cleanup.callback(vk.vkUnmapMemory, device, mem)
            mapped[:] = data
            info = vk.VkBufferDeviceAddressInfo(buffer=obj)
            address = vk.lib.vkGetBufferDeviceAddress(device, vk.ffi.addressof(info))
            assert address
            return obj, mapped, address

        stage = vk.VK_SHADER_STAGE_COMPUTE_BIT

        def dispatch(kernel, buffers, push, groups):
            bindings = [vk.VkDescriptorSetLayoutBinding(binding=i, descriptorType=storage,
                        descriptorCount=1, stageFlags=stage) for i in range(len(buffers))]
            layout = vk.vkCreateDescriptorSetLayout(device,
                vk.VkDescriptorSetLayoutCreateInfo(pBindings=bindings), None)
            cleanup.callback(vk.vkDestroyDescriptorSetLayout, device, layout, None)
            alloc = vk.VkDescriptorSetAllocateInfo(descriptorPool=descriptors, pSetLayouts=[layout])
            ds = vk.vkAllocateDescriptorSets(device, alloc)[0]
            for i, (buf, mapped, _) in enumerate(buffers):
                ref = vk.VkDescriptorBufferInfo(buffer=buf, offset=0, range=len(mapped))
                write = vk.VkWriteDescriptorSet(dstSet=ds, dstBinding=i, descriptorType=storage,
                                                descriptorCount=1, pBufferInfo=[ref])
                vk.vkUpdateDescriptorSets(device, 1, [write], 0, None)
            region = vk.VkPushConstantRange(stageFlags=stage, offset=0, size=len(push))
            pl = vk.vkCreatePipelineLayout(device, vk.VkPipelineLayoutCreateInfo(
                pSetLayouts=[layout], pPushConstantRanges=[region]), None)
            cleanup.callback(vk.vkDestroyPipelineLayout, device, pl, None)
            code = (ROOT / "RayTrophiStudio/source/shaders" / (kernel + ".spv")).read_bytes()
            module = vk.vkCreateShaderModule(device, vk.VkShaderModuleCreateInfo(
                codeSize=len(code), pCode=code), None)
            cleanup.callback(vk.vkDestroyShaderModule, device, module, None)
            shader = vk.VkPipelineShaderStageCreateInfo(stage=stage, module=module, pName="main")
            create = vk.VkComputePipelineCreateInfo(layout=pl, stage=shader)
            pipe = vk.vkCreateComputePipelines(device, vk.VK_NULL_HANDLE, 1, [create], None)[0]
            cleanup.callback(vk.vkDestroyPipeline, device, pipe, None)
            point = vk.VK_PIPELINE_BIND_POINT_COMPUTE
            vk.vkCmdBindPipeline(cmd, point, pipe)
            vk.vkCmdBindDescriptorSets(cmd, point, pl, 0, 1, [ds], 0, None)
            vk.vkCmdPushConstants(cmd, pl, stage, 0, len(push), vk.ffi.from_buffer(push))
            vk.vkCmdDispatch(cmd, *groups)
            barrier = vk.VkMemoryBarrier(srcAccessMask=vk.VK_ACCESS_SHADER_WRITE_BIT,
                dstAccessMask=vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_HOST_READ_BIT)
            compute = vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
            vk.vkCmdPipelineBarrier(cmd, compute, compute | vk.VK_PIPELINE_STAGE_HOST_BIT,
                                    0, 1, [barrier], 0, None, 0, None)

        edge = 2 * side
        rng = np.random.default_rng(11)
        # Independent reaction values catch accidental reuse of the heat channel.
        fields = [rng.random(shape, dtype=np.float32) for _ in range(3)]
        addresses = [buffer(a.tobytes())[2] for a in fields]
        rgba = buffer(bytes(8 * edge**2 + 4))
        blocks = buffer(bytes(2 * edge**2))
        vk.vkBeginCommandBuffer(cmd, vk.VkCommandBufferBeginInfo())
        push = struct.pack("<3Q4I3f", *addresses, *reversed(shape), side, 1, 1, 1)
        dispatch("sim_vfx_gas_bake", [rgba], push, ((side + 31) // 32, 8, 1))
        dispatch("sim_vfx_bc7", [rgba, blocks], struct.pack("<I", edge),
                 ((2 * (edge // 4)**2 + 63) // 64, 1, 1))
        vk.vkEndCommandBuffer(cmd)
        submit = vk.VkSubmitInfo(pCommandBuffers=[cmd])
        vk.vkQueueSubmit(queue, 1, [submit], vk.VK_NULL_HANDLE)
        vk.vkQueueWaitIdle(queue)
        assert rgba[1][-4:] == bytes(4)
        from bake_volume_library import _resample_gas
        density, heat = _resample_gas(fields, side, 1., 1.)[:2]
        reaction = _resample_gas(fields[1:], side, 1., 1.)[1]
        reference = pack((density, heat, reaction, None))
        actual = np.frombuffer(rgba[1][:-4], np.uint8).reshape(reference.shape)
        delta = np.abs(actual.astype(int) - reference)
        print("RGBA8 max and mean error", delta.max(), delta.mean())
        assert delta.max() <= 1 and delta.mean() < .01
        encoded = blocks[1][:]
        assert encoded == encode(actual.reshape(2 * edge, edge, 4))
        assert decode(encoded, edge, 2 * edge).shape == (2 * edge, edge, 4)
        print("GPU BC7 byte match", len(encoded))


if __name__ == "__main__":
    run()
    run(68, (17, 25, 40))
