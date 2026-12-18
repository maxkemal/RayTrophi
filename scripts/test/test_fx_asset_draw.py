"""Render independent RTVFX004 assets offscreen with the deployed Vulkan shaders."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import struct
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/vfx"))
from fx_asset import inspect, HEADER


def make_lighting_push(style, direction, color, *, layer=0, cone=0, fill=0, side=256,
                       stride=1, softness=0, strength=1.):
    """Match the local DEM modes of TransientVfxLighting.h."""
    axis = sum(round((v + 1) * 511) << (10 * i) for i, v in enumerate(direction))
    inverse = np.diag([1., -1., 4., 1.]).astype("<f4")
    inverse[2, 3] = -2.
    if style in (13, 14):
        matrix = inverse
        wind = struct.pack("<2I2f", axis, cone, strength, side)
        control = (style, layer | (softness << 16), (stride << 16) | side, color)
    else:
        matrix = np.linalg.inv(inverse)
        wind = struct.pack("<4I", axis, cone, axis if fill else 0, 0)
        control = (style, layer, color, fill)
    return (matrix.T.astype("<f4").tobytes() +
            struct.pack("<8f", 0, 0, -2, 0, 0, 0, 0, .85) + wind +
            struct.pack("<4I", *control))


def render(path, phase=.28, side=256, *, legacy=False, timings=None, stream_frame=None,
           mapped_slot=None, contact=None, depth_byte=255, push_override=None):
    import vulkan as v
    info = inspect(path)
    points = info["format_code"] == 2
    edge, frames = info["edge"], info["frames"]
    payload = path.read_bytes()[HEADER.size + info["metadata_bytes"]:]
    if stream_frame is not None:
        sample = (phase % 1 if info["loop"] else min(1., max(0., phase))) * frames
        logical = min(int(sample), frames - 1)
        slot = logical % 4 if mapped_slot is None else mapped_slot
        frame_bytes = edge * edge * 8
        assert len(stream_frame) == frame_bytes and points and not legacy
        payload = stream_frame
        stream_fraction = sample - logical if logical + 1 < frames else 0.
        frames = 4 if mapped_slot is None else 16
        assert 0 <= slot < frames
    with ExitStack() as cleanup:
        app = v.VkApplicationInfo(apiVersion=v.VK_MAKE_VERSION(1, 2, 0))
        instance = v.vkCreateInstance(v.VkInstanceCreateInfo(pApplicationInfo=app), None)
        cleanup.callback(v.vkDestroyInstance, instance, None)
        gpu = v.vkEnumeratePhysicalDevices(instance)[0]
        family = next(i for i, prop in enumerate(v.vkGetPhysicalDeviceQueueFamilyProperties(gpu))
                      if prop.queueFlags & v.VK_QUEUE_GRAPHICS_BIT)
        queue = v.VkDeviceQueueCreateInfo(queueFamilyIndex=family, queueCount=1, pQueuePriorities=[1.])
        features = v.VkPhysicalDeviceFeatures(textureCompressionBC=info["format_code"] == 1)
        device = v.vkCreateDevice(gpu, v.VkDeviceCreateInfo(pQueueCreateInfos=[queue],
                                  pEnabledFeatures=features), None)
        cleanup.callback(v.vkDestroyDevice, device, None)
        memory = v.vkGetPhysicalDeviceMemoryProperties(gpu)

        def create(name, spec):
            obj = getattr(v, "vkCreate" + name)(device, spec, None)
            cleanup.callback(getattr(v, "vkDestroy" + name), device, obj, None)
            return obj

        pool = create("CommandPool", v.VkCommandPoolCreateInfo(queueFamilyIndex=family))
        cmd = v.vkAllocateCommandBuffers(device, v.VkCommandBufferAllocateInfo(
            commandPool=pool, commandBufferCount=1, level=v.VK_COMMAND_BUFFER_LEVEL_PRIMARY))[0]
        v.vkBeginCommandBuffer(cmd, v.VkCommandBufferBeginInfo())

        def resource(name, spec, flags):
            obj = getattr(v, "vkCreate" + name)(device, spec, None)
            req = getattr(v, "vkGet" + name + "MemoryRequirements")(device, obj)
            idx = next(i for i in range(memory.memoryTypeCount)
                       if req.memoryTypeBits & (1 << i) and
                       memory.memoryTypes[i].propertyFlags & flags == flags)
            mem = v.vkAllocateMemory(device, v.VkMemoryAllocateInfo(
                allocationSize=req.size, memoryTypeIndex=idx), None)
            cleanup.callback(v.vkFreeMemory, device, mem, None)
            cleanup.callback(getattr(v, "vkDestroy" + name), device, obj, None)
            getattr(v, "vkBind" + name + "Memory")(device, obj, mem, 0)
            return obj, mem

        def buffer(data, usage):
            obj, mem = resource("Buffer", v.VkBufferCreateInfo(size=len(data), usage=usage),
                v.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | v.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
            mapped = v.vkMapMemory(device, mem, 0, len(data), 0)
            cleanup.callback(v.vkUnmapMemory, device, mem)
            mapped[:] = data
            return obj, mapped

        rgba = v.VK_FORMAT_R8G8B8A8_UNORM
        color = v.VK_IMAGE_ASPECT_COLOR_BIT
        sampled = v.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        undefined = v.VK_IMAGE_LAYOUT_UNDEFINED
        transfer = v.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
        src = v.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
        vertex, fragment = v.VK_SHADER_STAGE_VERTEX_BIT, v.VK_SHADER_STAGE_FRAGMENT_BIT

        def image(fmt, n, layers, data=None, volume=False):
            usage = (v.VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | v.VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                     if data is None else
                     v.VK_IMAGE_USAGE_TRANSFER_DST_BIT | v.VK_IMAGE_USAGE_SAMPLED_BIT)
            extent = v.VkExtent3D(width=n, height=n, depth=1)
            obj, _ = resource("Image", v.VkImageCreateInfo(
                imageType=v.VK_IMAGE_TYPE_3D if volume else v.VK_IMAGE_TYPE_2D,
                format=fmt, extent=extent, mipLevels=1, arrayLayers=layers, samples=1,
                tiling=v.VK_IMAGE_TILING_OPTIMAL, usage=usage, initialLayout=undefined),
                v.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
            region = v.VkImageSubresourceRange(aspectMask=color, levelCount=1, layerCount=layers)
            viewtype = (v.VK_IMAGE_VIEW_TYPE_3D if volume else
                        v.VK_IMAGE_VIEW_TYPE_2D_ARRAY if layers > 1 else v.VK_IMAGE_VIEW_TYPE_2D)
            view = create("ImageView", v.VkImageViewCreateInfo(
                image=obj, viewType=viewtype, format=fmt, subresourceRange=region))
            sub = v.VkImageSubresourceLayers(aspectMask=color, layerCount=layers)
            copy = v.VkBufferImageCopy(imageSubresource=sub, imageExtent=extent)
            if data is not None:
                if data is stream_frame and mapped_slot is not None:
                    # Exercise a nonzero coherent staging offset independently of the layer.
                    staging, _ = buffer(bytes(len(data)) + data, v.VK_BUFFER_USAGE_TRANSFER_SRC_BIT)
                    sub = v.VkImageSubresourceLayers(aspectMask=color, baseArrayLayer=slot,
                                                     layerCount=1)
                    copy = v.VkBufferImageCopy(bufferOffset=len(data), imageSubresource=sub,
                                               imageExtent=extent)
                elif stream_frame is not None and data is stream_frame:
                    usage = v.VK_BUFFER_USAGE_TRANSFER_SRC_BIT | v.VK_BUFFER_USAGE_TRANSFER_DST_BIT
                    staging, _ = resource("Buffer", v.VkBufferCreateInfo(size=len(data), usage=usage),
                                          v.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                    for pos in range(0, len(data), 65536):
                        block = data[pos:pos+65536]
                        v.vkCmdUpdateBuffer(cmd, staging, pos, len(block), v.ffi.from_buffer(block))
                    sync = v.VkMemoryBarrier(srcAccessMask=v.VK_ACCESS_TRANSFER_WRITE_BIT,
                                             dstAccessMask=v.VK_ACCESS_TRANSFER_READ_BIT)
                    stage = v.VK_PIPELINE_STAGE_TRANSFER_BIT
                    v.vkCmdPipelineBarrier(cmd, stage, stage, 0, 1, [sync], 0, None, 0, None)
                    sub = v.VkImageSubresourceLayers(aspectMask=color, baseArrayLayer=slot, layerCount=1)
                    copy = v.VkBufferImageCopy(imageSubresource=sub, imageExtent=extent)
                else:
                    staging, _ = buffer(data, v.VK_BUFFER_USAGE_TRANSFER_SRC_BIT)
                def barrier(before, after, access, dest):
                    b = v.VkImageMemoryBarrier(srcAccessMask=access, dstAccessMask=dest,
                        oldLayout=before, newLayout=after, image=obj, subresourceRange=region,
                        srcQueueFamilyIndex=v.VK_QUEUE_FAMILY_IGNORED,
                        dstQueueFamilyIndex=v.VK_QUEUE_FAMILY_IGNORED)
                    stages = v.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT
                    v.vkCmdPipelineBarrier(cmd, stages, stages, 0, 0, None, 0, None, 1, [b])
                barrier(undefined, transfer, 0, v.VK_ACCESS_TRANSFER_WRITE_BIT)
                v.vkCmdCopyBufferToImage(cmd, staging, obj, transfer, 1, [copy])
                barrier(transfer, sampled, v.VK_ACCESS_TRANSFER_WRITE_BIT, v.VK_ACCESS_SHADER_READ_BIT)
            return obj, view, copy

        target, view, region = image(rgba, side, 1)
        readback, result = buffer(bytes(side * side * 4), v.VK_BUFFER_USAGE_TRANSFER_DST_BIT)
        white = image(rgba, side, 1, bytes([depth_byte]) * (side * side * 4))[1]
        fmt = [rgba, v.VK_FORMAT_BC7_UNORM_BLOCK, v.VK_FORMAT_R16G16B16A16_SFLOAT,
               rgba][info["format_code"]]
        track = image(fmt, edge, frames * (1 if points else 2), payload)[1]
        images = {2: white, 4: track}
        if not points:
            images.update({1: image(rgba, 1, 1, bytes(4), True)[1], 5: white})
        filt = v.VK_FILTER_NEAREST if points else v.VK_FILTER_LINEAR
        sampler = create("Sampler", v.VkSamplerCreateInfo(minFilter=filt, magFilter=filt))
        kind = v.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
        bindings = [v.VkDescriptorSetLayoutBinding(binding=k, descriptorType=kind,
                    descriptorCount=1, stageFlags=vertex if k == 4 and points else fragment)
                    for k in images]
        layout = create("DescriptorSetLayout", v.VkDescriptorSetLayoutCreateInfo(pBindings=bindings))
        ds_pool = create("DescriptorPool", v.VkDescriptorPoolCreateInfo(maxSets=1,
            pPoolSizes=[v.VkDescriptorPoolSize(type=kind, descriptorCount=len(images))]))
        ds = v.vkAllocateDescriptorSets(device, v.VkDescriptorSetAllocateInfo(
            descriptorPool=ds_pool, pSetLayouts=[layout]))[0]
        for k, texture in images.items():
            ref = v.VkDescriptorImageInfo(sampler=sampler, imageView=texture, imageLayout=sampled)
            write = v.VkWriteDescriptorSet(dstSet=ds, dstBinding=k, descriptorType=kind,
                                           descriptorCount=1, pImageInfo=[ref])
            v.vkUpdateDescriptorSets(device, 1, [write], 0, None)
        push_range = v.VkPushConstantRange(stageFlags=vertex | fragment, size=128)
        pl = create("PipelineLayout", v.VkPipelineLayoutCreateInfo(
            pSetLayouts=[layout], pPushConstantRanges=[push_range]))
        ref = v.VkAttachmentReference(attachment=0, layout=v.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
        graphics = v.VK_PIPELINE_BIND_POINT_GRAPHICS
        subpass = v.VkSubpassDescription(pipelineBindPoint=graphics, pColorAttachments=[ref])
        attachment = v.VkAttachmentDescription(format=rgba, samples=1,
            loadOp=v.VK_ATTACHMENT_LOAD_OP_CLEAR, storeOp=v.VK_ATTACHMENT_STORE_OP_STORE,
            initialLayout=undefined, finalLayout=src)
        dep = v.VkSubpassDependency(srcSubpass=0, dstSubpass=v.VK_SUBPASS_EXTERNAL,
            srcStageMask=v.VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            dstStageMask=v.VK_PIPELINE_STAGE_TRANSFER_BIT, srcAccessMask=v.VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            dstAccessMask=v.VK_ACCESS_TRANSFER_READ_BIT)
        rp = create("RenderPass", v.VkRenderPassCreateInfo(pAttachments=[attachment],
                    pSubpasses=[subpass], pDependencies=[dep]))
        fb = create("Framebuffer", v.VkFramebufferCreateInfo(renderPass=rp, pAttachments=[view],
                                                            width=side, height=side, layers=1))
        def shader(name, stage):
            code = (ROOT / "x64/Release/shaders" / (name + ".spv")).read_bytes()
            mod = create("ShaderModule", v.VkShaderModuleCreateInfo(codeSize=len(code), pCode=code))
            return v.VkPipelineShaderStageCreateInfo(stage=stage, module=mod, pName="main")

        stages = [shader("transient_vfx_points" if points else "transient_vfx", vertex),
                  shader("transient_vfx_detail_frag" if points else "transient_vfx_cache", fragment)]
        area = v.VkRect2D(extent=v.VkExtent2D(width=side, height=side))
        viewport = v.VkViewport(width=side, height=side, maxDepth=1.)
        spec = v.VkGraphicsPipelineCreateInfo(pStages=stages, layout=pl, renderPass=rp,
            pVertexInputState=v.VkPipelineVertexInputStateCreateInfo(),
            pInputAssemblyState=v.VkPipelineInputAssemblyStateCreateInfo(
                topology=v.VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST),
            pViewportState=v.VkPipelineViewportStateCreateInfo(pViewports=[viewport], pScissors=[area]),
            pRasterizationState=v.VkPipelineRasterizationStateCreateInfo(lineWidth=1.),
            pMultisampleState=v.VkPipelineMultisampleStateCreateInfo(rasterizationSamples=1),
            pColorBlendState=v.VkPipelineColorBlendStateCreateInfo(pAttachments=[
                v.VkPipelineColorBlendAttachmentState(colorWriteMask=15,
                    blendEnable=timings is not None, srcColorBlendFactor=v.VK_BLEND_FACTOR_ONE,
                    dstColorBlendFactor=v.VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                    srcAlphaBlendFactor=v.VK_BLEND_FACTOR_ONE,
                    dstAlphaBlendFactor=v.VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA)]))
        pipe = v.vkCreateGraphicsPipelines(device, v.VK_NULL_HANDLE, 1, [spec], None)[0]
        cleanup.callback(v.vkDestroyPipeline, device, pipe, None)
        clear = v.VkClearValue(color=v.VkClearColorValue(float32=[0., 0., 0., 0.]))
        begin = v.VkRenderPassBeginInfo(renderPass=rp, framebuffer=fb, renderArea=area,
                                        pClearValues=[clear])
        inv = np.diag([1., -1., 4., 1.]).astype("<f4")
        inv[2, 3] = -2.
        flags = 36 | 8192 | 16384 | (32768 if info["loop"] else 0)
        style = 10 if info["format_code"] == 3 else info["kind_code"]
        control = (style, int(phase * 65535) << 16, flags,
                   int(info["loop"]) if points else 0xff80ff80)
        instances = 1
        if points:
            instances = edge * edge // 2
            if not legacy:
                sample = (phase % 1 if info["loop"] else min(1., max(0., phase))) * frames
                layer = min(int(sample), frames - 1)
                control = (style, layer, flags, 2)
                phase = sample - layer
                if stream_frame is not None:
                    layer = slot
                    control = (style, layer, flags, 3)
                    phase = stream_fraction
                inv = np.linalg.inv(inv).astype("<f4")
                if stream_frame is not None:
                    radii = np.frombuffer(stream_frame, "<f2").reshape(-1, 8)[:, 3]
                else:
                    radii = np.frombuffer(payload, "<f2").reshape(frames, -1, 8)[layer, :, 3]
                active = np.flatnonzero(radii > 0)
                instances = int(active[-1]) + 1 if active.size else 0
        push = inv.T.tobytes() + struct.pack("<12f4I", 0, 0, -2, phase, 0, 0, 0, .85,
                                             0, 0, 0, 1, *control)
        if contact is not None:
            assert points and style == 9 and not legacy
            stride = 1
            while stride * 4096 < instances:
                stride *= 2
            instances = (instances + stride - 1) // stride
            control = (style, layer, (stride << 16) | side, 5 if stream_frame is not None else 4)
            inverse = np.linalg.inv(inv).astype("<f4")
            push = inverse.T.tobytes() + struct.pack("<12f4I", 0, 0, -2, phase, 0, 0, 0, .85,
                                                     *contact, side, *control)
        if push_override is not None:
            if not points or len(push_override) != 128:
                raise ValueError("push_override requires a 128-byte point push")
            push = bytes(push_override)
        profile = timings is not None
        if profile:
            bits = v.vkGetPhysicalDeviceQueueFamilyProperties(gpu)[family].timestampValidBits
            if not bits:
                raise RuntimeError("graphics timestamps unavailable")
            props = v.vkGetPhysicalDeviceProperties(gpu)
            queries = create("QueryPool", v.VkQueryPoolCreateInfo(
                queryType=v.VK_QUERY_TYPE_TIMESTAMP, queryCount=240))
            v.vkCmdResetQueryPool(cmd, queries, 0, 240)
        for index in range(120 if profile else 1):
            if profile:
                v.vkCmdPipelineBarrier(cmd, v.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    v.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, None, 0, None, 0, None)
                v.vkCmdWriteTimestamp(cmd, v.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queries, index*2)
            v.vkCmdBeginRenderPass(cmd, begin, v.VK_SUBPASS_CONTENTS_INLINE)
            v.vkCmdBindPipeline(cmd, graphics, pipe)
            v.vkCmdBindDescriptorSets(cmd, graphics, pl, 0, 1, [ds], 0, None)
            v.vkCmdPushConstants(cmd, pl, vertex | fragment, 0, 128, v.ffi.from_buffer(push))
            if not profile or index % 2:
                v.vkCmdDraw(cmd, 6 if points else 3, instances, 0, 0)
            v.vkCmdEndRenderPass(cmd)
            if profile:
                v.vkCmdWriteTimestamp(cmd, v.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, index*2+1)
        v.vkCmdCopyImageToBuffer(cmd, target, src, readback, 1, [region])
        v.vkEndCommandBuffer(cmd)
        queue = v.vkGetDeviceQueue(device, family, 0)
        v.vkQueueSubmit(queue, 1, [v.VkSubmitInfo(pCommandBuffers=[cmd])], v.VK_NULL_HANDLE)
        v.vkQueueWaitIdle(queue)
        if profile:
            stamps = v.ffi.new("uint64_t[240]")
            v.vkGetQueryPoolResults(device, queries, 0, 240, 240*8, stamps, 8,
                                    v.VK_QUERY_RESULT_64_BIT | v.VK_QUERY_RESULT_WAIT_BIT)
            ms = np.array([((stamps[j+1] - stamps[j]) & ((1 << bits)-1))
                           * props.limits.timestampPeriod / 1e6 for j in range(40, 240, 2)])
            timings.update(device=props.deviceName, side=side, instances=instances)
            for name, values in (("off", ms[::2]), ("on", ms[1::2]), ("delta", ms[1::2]-ms[::2])):
                timings[name] = np.percentile(values, [50, 95]).tolist()
        return np.frombuffer(result[:], np.uint8).reshape(side, side, 4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.clips:
        image = render(path)
        count = np.count_nonzero(image[:, :, 3])
        print(path.name, "covered", count, "max RGB", image[:, :, :3].max(axis=(0, 1)))
        assert count and image[:, :, :3].max()

