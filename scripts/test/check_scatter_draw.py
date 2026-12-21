"""Check the shared scatter list on Vulkan 1.2, or verify Player audit logs."""
from contextlib import ExitStack
from pathlib import Path
import re
import struct
import sys

SHADER = Path(__file__).resolve().parents[2] / "RayTrophiStudio/source/shaders/raster_cull_regions.spv"


def check_log(path):
    from check_scatter_cut import check
    lines = path.read_text(encoding="utf8", errors="replace").splitlines()
    print(check(lines))
    active = set()
    samples = 0
    for line in lines:
        if "[ScatterCutCheck] jobs=" in line:
            active.clear()
            samples = 0
        if "[ScatterDrawCheck]" not in line:
            continue
        row = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}
        if row["errors"] or row["passes"] not in (0, 3) or row["triangles"] > row["original"]:
            raise ValueError(line)
        if row["passes"] == 3 and row["instances"]:
            active.add(row["mesh"])
            samples += row["instances"]
    if not samples:
        raise ValueError("no nonempty shared depth and main draws")
    print("PASS shared meshes", sorted(active), "instance samples", samples)


def fixture(stride,mode):
    # Four source instances, one hidden. 12 roots with two leaves apiece
    # cross a mask word. Middle distance alternates coarse and detailed.
    buffers = [bytearray(n) for n in
               (320, 80, 448, 384, 48, (4*stride+5)*20, 240+4*(12+36*4+4+16), (17+36*8+8)*4,
                320, 384, 0, 16, 64, 64, 64)]
    for i, z in enumerate((.25, 10., 1000., 5.)):
        for binding in (0, 8):
            struct.pack_into("16f", buffers[binding], (i+1)*64,
                             1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,z+(1 if binding == 8 else 0),1)
        struct.pack_into("4f", buffers[1], (i+1)*16, 0,0,z,-1 if i == 3 else 1)
    mesh = memoryview(buffers[2]).cast("I")
    mesh[0], mesh[2] = 1, 2  # deliberately different source and output bases
    mesh[1] = mesh[3] = 4
    mesh[5] = mesh[13] = mesh[17] = mesh[26] = 0xffffffff
    mesh[6], mesh[7], mesh[8] = 2, 24, 72
    struct.pack_into("f", buffers[6], 18*4, 1.)
    struct.pack_into("I", buffers[6], 124, 1)
    struct.pack_into("f", buffers[6], 132, 100.)
    paged = mode in ("paged","missing","flat")
    struct.pack_into("5I", buffers[7], 48, 0, 1, stride, 0, 36)
    struct.pack_into("I", buffers[6],240,1 if paged else 2 if mode in ("exact","wind") else 0)
    if mode == "flat":
        mesh[6] = 0
    if mode == "wind":
        mesh[26] = 0
        struct.pack_into("4f", buffers[14],0,1.,0.,.6,1.)
    if mode.startswith("hiz"):
        for k in range(3):
            struct.pack_into("f",buffers[1],(k+1)*16+12,2000.)
        struct.pack_into("I",buffers[6],140,1)
        struct.pack_into("16f",buffers[6],144,1,0,0,0, 0,1,0,0, 0,0,.7,1, 0,0,0,0)
        struct.pack_into("4f",buffers[6],208,1,1,0,.0001)
        struct.pack_into("I",buffers[6],240,4)
        if mode == "hiz_repeat":
            struct.pack_into("8I",buffers[6],len(buffers[6])-32,*([0xffffffff]*8))
    if mode in ("edge","wind"):
        struct.pack_into("f",buffers[6],0,1.)
    for i in range(36):
        root, part = divmod(i, 3)
        first = 72+3*root if not part else 6*root+3*(part-1)
        base = 1024 if paged and root<6 else 0
        offset = first+(7168 if base else 0)
        n = 3
        if mode in ("exact","wind") and part == 0:
            offset,n = 6*root,6
        if mode in ("missing","flat") and i == 6:
            offset = 0xffffffff
        struct.pack_into("4I",buffers[6],240+48+16*i,offset,base,n | ((1 if part else 0)<<30),0)
        x = -200 if mode in ("edge","wind") and root == 0 else 0
        struct.pack_into("5f3I", buffers[7], 68+32*i, x,0,0,0,
                         .2 if root%2 else .01, 1, i+1 if part else i+3, first)
    return buffers


def verify(data, stride, mode):
    commands = list(struct.iter_unpack("5I", data[5]))
    assert commands[0] == (72,3,0,0,0), commands[0]
    assert not any(data[5][(1+3*stride)*20:(1+4*stride)*20])
    m = memoryview(data[6])[240:].cast("I")
    paged = bool(m[0] & 1)
    slots = set()
    triangles = missed = overflow = 0
    for local, z in enumerate((.25,10.,1000.)):
        block = commands[1+local*stride:1+(local+1)*stride]
        tag = m[12+36*4+local]
        relative = (tag & 0x7fffffff)-1
        slots.add(relative)
        assert struct.unpack_from("f", data[3], (2+relative)*64+56)[0] == z
        assert struct.unpack_from("f", data[9], (2+relative)*64+56)[0] == z+1
        expected = []
        missing = False
        for root in range(12):
            if mode == "hiz_repeat" or (mode == "edge" and root == 0):
                continue
            parent = local == 2 or (local == 1 and root%2 == 0)
            if mode in ("missing","flat") and root == 2 and parent:
                missing = True
            if mode in ("exact","wind"):
                parent = False
            start = 72+3*root if parent else 6*root
            base = 1024 if paged and root < 6 else 0
            first = start + (7168 if base else 0)
            n = 3 if parent else 6
            if expected and expected[-1][1]+expected[-1][0] == first and expected[-1][2] == base:
                expected[-1][0] += n
            else:
                expected.append([n,first,base])
        restore = missing or len(expected)>stride
        assert bool(tag>>31) == restore
        if restore:
            missed += int(missing)
            overflow += int(not missing)
            expected = [] if paged else [[72,0,0]]
        if paged:
            backup = (72,1,0,relative,0) if mode=="flat" else (72,1,0,0,relative)
            assert commands[1+4*stride+local] == (backup if restore else (0,)*5)
            if restore:
                triangles += 24
        triangles += sum(n//3 for n,_,_ in expected)
        assert block == [(n,1,first,base,relative) for n,first,base in expected] + [
            (0,0,0,0,0)]*(stride-len(expected)), block
    assert slots == {0,1,2}
    assert list(m[1:5]) == [triangles,72,overflow,missed], list(m[:8])
    assert m[6] == 3
    if mode == "hiz_repeat":
        assert sum(m[8:11]) == 0 and m[5] == 54
    else:
        assert sum(m[8:11]) > 0 and m[10] == 0
    if mode == "wind":
        assert any(struct.unpack_from("f",data[3],(2+j)*64+60)[0] != 1. for j in range(3))
    if paged:
        assert all(m[12+4*i+3] for i in range(36))
    print("PASS GPU", mode, "stride", stride, "triangles",triangles,"misses",missed,"overflow",overflow)


CASES = (("resident",3),("resident",12),("resident",16),("exact",3),("edge",16),
         ("paged",16),("missing",16),("paged",3),("flat",16),("wind",3),
         ("hiz_first",16),("hiz_repeat",16))


def run(stride, mode, *, prepare=fixture, inspect=verify, shader_path=SHADER,
        passes=((3, 15), (4 + 15, 0), (1, 0))):
    import collections.abc
    if not hasattr(collections,"Iterable"):  # legacy Python Vulkan bindings
        collections.Iterable = collections.abc.Iterable
    import vulkan as vk
    with ExitStack() as cleanup:
        def create(kind, **kw):
            parent = () if kind == "Instance" else (gpu,) if kind == "Device" else (dev,)
            info = getattr(vk, "Vk"+kind+"CreateInfo")(**kw)
            obj = getattr(vk, "vkCreate"+kind)(*parent, info, None)
            cleanup.callback(getattr(vk, "vkDestroy"+kind), *((dev,) if kind not in
                             ("Instance","Device") else ()), obj, None)
            return obj

        instance = create("Instance", pApplicationInfo=vk.VkApplicationInfo(
            apiVersion=vk.VK_MAKE_VERSION(1,2,0)))
        gpu = vk.vkEnumeratePhysicalDevices(instance)[0]
        print(vk.vkGetPhysicalDeviceProperties(gpu).deviceName)
        family = next(i for i, p in enumerate(vk.vkGetPhysicalDeviceQueueFamilyProperties(gpu))
                      if p.queueFlags & vk.VK_QUEUE_COMPUTE_BIT)
        dev = create("Device", pQueueCreateInfos=[vk.VkDeviceQueueCreateInfo(
            queueFamilyIndex=family, queueCount=1, pQueuePriorities=[1.])])
        queue = vk.vkGetDeviceQueue(dev, family, 0)
        memory = vk.vkGetPhysicalDeviceMemoryProperties(gpu)
        allocations = []

        def bind(obj, kind, flags):
            req = getattr(vk, "vkGet"+kind+"MemoryRequirements")(dev, obj)
            idx = next(i for i in range(memory.memoryTypeCount)
                       if req.memoryTypeBits & (1<<i) and memory.memoryTypes[i].propertyFlags & flags == flags)
            mem = vk.vkAllocateMemory(dev, vk.VkMemoryAllocateInfo(
                allocationSize=req.size, memoryTypeIndex=idx), None)
            allocations.append(mem)
            getattr(vk, "vkBind"+kind+"Memory")(dev,obj,mem,0)
            return mem

        def free():
            for mem in allocations:
                vk.vkFreeMemory(dev,mem,None)
        cleanup.callback(free)
        pool = create("CommandPool", queueFamilyIndex=family)
        cmd = vk.vkAllocateCommandBuffers(dev, vk.VkCommandBufferAllocateInfo(
            commandPool=pool,commandBufferCount=1,level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY))[0]
        vk.vkBeginCommandBuffer(cmd,vk.VkCommandBufferBeginInfo())
        stage = vk.VK_SHADER_STAGE_COMPUTE_BIT
        compute = vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
        storage = vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
        image_type = vk.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
        layout = create("DescriptorSetLayout",pBindings=[vk.VkDescriptorSetLayoutBinding(
            binding=i,descriptorType=image_type if i==10 else storage,descriptorCount=1,
            stageFlags=stage) for i in range(15)])
        descriptors = create("DescriptorPool",maxSets=1,pPoolSizes=[
            vk.VkDescriptorPoolSize(type=storage,descriptorCount=14),
            vk.VkDescriptorPoolSize(type=image_type,descriptorCount=1)])
        ds = vk.vkAllocateDescriptorSets(dev,vk.VkDescriptorSetAllocateInfo(
            descriptorPool=descriptors,pSetLayouts=[layout]))[0]
        data = prepare(stride, mode)
        mapped = {}
        for i, initial in enumerate(data):
            if i == 10:
                continue
            buf = create("Buffer",size=len(initial),usage=vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
            mem = bind(buf,"Buffer",vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                       vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
            mapped[i] = vk.vkMapMemory(dev,mem,0,len(initial),0)
            cleanup.callback(vk.vkUnmapMemory,dev,mem)
            mapped[i][:] = bytes(initial)
            ref = vk.VkDescriptorBufferInfo(buffer=buf,offset=0,range=len(initial))
            vk.vkUpdateDescriptorSets(dev,1,[vk.VkWriteDescriptorSet(dstSet=ds,dstBinding=i,
                descriptorType=storage,descriptorCount=1,pBufferInfo=[ref])],0,None)
        # Single opaque occluder for the two stationary Hi-Z fixtures.
        image = create("Image",imageType=vk.VK_IMAGE_TYPE_2D,format=vk.VK_FORMAT_R32_SFLOAT,
            extent=vk.VkExtent3D(width=1,height=1,depth=1),mipLevels=1,arrayLayers=1,
            samples=1,usage=vk.VK_IMAGE_USAGE_SAMPLED_BIT | vk.VK_IMAGE_USAGE_TRANSFER_DST_BIT)
        bind(image,"Image",0)
        sub = vk.VkImageSubresourceRange(aspectMask=1,levelCount=1,layerCount=1)
        view = create("ImageView",image=image,viewType=vk.VK_IMAGE_VIEW_TYPE_2D,
                      format=vk.VK_FORMAT_R32_SFLOAT,subresourceRange=sub)
        sampler = create("Sampler")
        read = vk.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        dst = vk.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
        transfer = vk.VK_PIPELINE_STAGE_TRANSFER_BIT
        init = vk.VkImageMemoryBarrier(oldLayout=vk.VK_IMAGE_LAYOUT_UNDEFINED,newLayout=dst,
            srcQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,dstQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
            dstAccessMask=vk.VK_ACCESS_TRANSFER_WRITE_BIT,image=image,subresourceRange=sub)
        vk.vkCmdPipelineBarrier(cmd,vk.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,transfer,0,0,None,0,None,1,[init])
        vk.vkCmdClearColorImage(cmd,image,dst,vk.VkClearColorValue(float32=[.1,0,0,0]),1,[sub])
        barrier = vk.VkImageMemoryBarrier(oldLayout=dst,newLayout=read,
            srcAccessMask=vk.VK_ACCESS_TRANSFER_WRITE_BIT,
            srcQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,dstQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
            dstAccessMask=vk.VK_ACCESS_SHADER_READ_BIT,image=image,subresourceRange=sub)
        vk.vkCmdPipelineBarrier(cmd,transfer,compute,0,0,None,0,None,1,[barrier])
        ref = vk.VkDescriptorImageInfo(imageView=view,sampler=sampler,imageLayout=read)
        vk.vkUpdateDescriptorSets(dev,1,[vk.VkWriteDescriptorSet(dstSet=ds,dstBinding=10,
            descriptorType=image_type,descriptorCount=1,pImageInfo=[ref])],0,None)
        pl = create("PipelineLayout",pSetLayouts=[layout],pPushConstantRanges=[
            vk.VkPushConstantRange(stageFlags=stage,offset=0,size=8)])
        code = shader_path.read_bytes()
        module = create("ShaderModule",codeSize=len(code),pCode=code)
        shader = vk.VkPipelineShaderStageCreateInfo(stage=stage,module=module,pName="main")
        info = vk.VkComputePipelineCreateInfo(layout=pl,stage=shader)
        pipe = vk.vkCreateComputePipelines(dev,vk.VK_NULL_HANDLE,1,[info],None)[0]
        cleanup.callback(vk.vkDestroyPipeline,dev,pipe,None)
        point = vk.VK_PIPELINE_BIND_POINT_COMPUTE
        vk.vkCmdBindPipeline(cmd,point,pipe)
        vk.vkCmdBindDescriptorSets(cmd,point,pl,0,1,[ds],0,None)
        for op, arg in passes:
            push = struct.pack("II",op,arg)
            vk.vkCmdPushConstants(cmd,pl,stage,0,8,vk.ffi.from_buffer(push))
            vk.vkCmdDispatch(cmd,1,1,1)
            mb = vk.VkMemoryBarrier(srcAccessMask=vk.VK_ACCESS_SHADER_WRITE_BIT,
                dstAccessMask=vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT |
                              vk.VK_ACCESS_HOST_READ_BIT)
            vk.vkCmdPipelineBarrier(cmd,compute,compute|vk.VK_PIPELINE_STAGE_HOST_BIT,0,1,[mb],0,None,0,None)
        vk.vkEndCommandBuffer(cmd)
        vk.vkQueueSubmit(queue,1,[vk.VkSubmitInfo(pCommandBuffers=[cmd])],vk.VK_NULL_HANDLE)
        vk.vkQueueWaitIdle(queue)
        inspect({i:buf[:] for i,buf in mapped.items()}, stride, mode)


if __name__ == "__main__":
    if sys.argv[1:]:
        for arg in sys.argv[1:]:
            check_log(Path(arg))
    else:
        for mode,n in CASES:
            run(n,mode)
