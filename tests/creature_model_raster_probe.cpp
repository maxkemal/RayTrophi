// Standalone Vulkan raster benchmark for fauna_model.vert +
// fauna_model_frag.frag. This intentionally owns all Vulkan objects and
// mirrors fauna_model.glsl's BDA table.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <vulkan/vulkan.h>

namespace {
constexpr uint32_t kVerticesPerCreature = 3000;
constexpr uint32_t kWidth = 1280, kHeight = 720;
void check(VkResult r, const char *what) {
    if (r != VK_SUCCESS)
        throw std::runtime_error(std::string(what) + " (" + std::to_string(r) + ")");
}
uint32_t memoryType(VkPhysicalDevice gpu, uint32_t bits, VkMemoryPropertyFlags flags) {
    VkPhysicalDeviceMemoryProperties p{};
    vkGetPhysicalDeviceMemoryProperties(gpu, &p);
    for (uint32_t i = 0; i < p.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (p.memoryTypes[i].propertyFlags & flags) == flags)
            return i;
    throw std::runtime_error("no compatible Vulkan memory type");
}
struct Buffer {
    VkDevice d{};
    VkBuffer b{};
    VkDeviceMemory m{};
    void *mapped{};
    VkDeviceAddress address{};
    void destroy() {
        if (mapped)
            vkUnmapMemory(d, m);
        if (b)
            vkDestroyBuffer(d, b, nullptr);
        if (m)
            vkFreeMemory(d, m, nullptr);
    }
};
Buffer buffer(VkPhysicalDevice gpu, VkDevice d, VkDeviceSize size, VkBufferUsageFlags usage,
              bool host) {
    Buffer out{};
    out.d = d;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = usage;
    check(vkCreateBuffer(d, &bi, nullptr, &out.b), "vkCreateBuffer");
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(d, out.b, &req);
    VkMemoryAllocateFlagsInfo af{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) {
        af.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    }
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex =
        memoryType(gpu, req.memoryTypeBits,
                   host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                        : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)
        ai.pNext = &af;
    check(vkAllocateMemory(d, &ai, nullptr, &out.m), "vkAllocateMemory");
    check(vkBindBufferMemory(d, out.b, out.m, 0), "vkBindBufferMemory");
    if (host)
        check(vkMapMemory(d, out.m, 0, size, 0, &out.mapped), "vkMapMemory");
    if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) {
        VkBufferDeviceAddressInfo a{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        a.buffer = out.b;
        out.address = vkGetBufferDeviceAddress(d, &a);
    }
    return out;
}
struct Image {
    VkDevice d{};
    VkImage i{};
    VkDeviceMemory m{};
    VkImageView v{};
    VkFormat f{};
};
Image image(VkPhysicalDevice gpu, VkDevice d, VkFormat f, VkImageUsageFlags usage,
            VkImageAspectFlags aspect, uint32_t w, uint32_t h) {
    Image out{};
    out.d = d;
    out.f = f;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = f;
    ci.extent = {w, h, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    check(vkCreateImage(d, &ci, nullptr, &out.i), "vkCreateImage");
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(d, out.i, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memoryType(gpu, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    check(vkAllocateMemory(d, &ai, nullptr, &out.m), "vkAllocateImageMemory");
    check(vkBindImageMemory(d, out.i, out.m, 0), "vkBindImageMemory");
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = out.i;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = f;
    vi.subresourceRange = {aspect, 0, 1, 0, 1};
    check(vkCreateImageView(d, &vi, nullptr, &out.v), "vkCreateImageView");
    return out;
}
void destroy(Image &x) {
    if (x.v)
        vkDestroyImageView(x.d, x.v, nullptr);
    if (x.i)
        vkDestroyImage(x.d, x.i, nullptr);
    if (x.m)
        vkFreeMemory(x.d, x.m, nullptr);
}
std::vector<uint32_t> readSpv(const char *path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f)
        throw std::runtime_error(std::string("missing shader: ") + path);
    auto n = f.tellg();
    if (n <= 0 || (n % 4) != 0)
        throw std::runtime_error("invalid SPIR-V");
    std::vector<uint32_t> x(static_cast<size_t>(n) / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char *>(x.data()), n);
    return x;
}
struct alignas(16) Frame {
    float viewProj[16], sunCascade[64], sunCascadeRect[16], sunShadow[4], skyEnv[4], skyFallback[4],
        sunDir[4], sunRadiance[4], eye[4], looks[1280], beasts[640];
};
static_assert(sizeof(Frame) == 8160);
struct Vertex {
    float place[4], rotation[4];
    uint32_t ref[4];
    float blend[4];
};
} // namespace

int main(int argc, char **argv) try {
    const bool fixture = argc == 4;
    const std::string path = fixture ? argv[3] : "";
    const bool bird = path.ends_with("sparrow.bin");
    const bool deer = path.ends_with("deer.bin");
    const unsigned kCreatures = deer ? 1 : bird ? 300 : fixture ? 500 : 60;
    const unsigned nearCount = deer ? 1 : 4;
    unsigned nearCorners = 0, farCorners = 0;
    if (!fixture && argc != 3)
        throw std::runtime_error("usage: creature_model_raster_probe.exe "
                                 "fauna_model.spv fauna_model_frag.spv [butterfly.bin|deer.bin|sparrow.bin]");
    auto vs = readSpv(argv[1]), fs = readSpv(argv[2]);
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "RayTrophi fauna raster probe";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance instance{};
    check(vkCreateInstance(&ici, nullptr, &instance), "vkCreateInstance");
    uint32_t dc = 0;
    check(vkEnumeratePhysicalDevices(instance, &dc, nullptr), "vkEnumeratePhysicalDevices");
    std::vector<VkPhysicalDevice> devs(dc);
    check(vkEnumeratePhysicalDevices(instance, &dc, devs.data()), "vkEnumeratePhysicalDevices");
    VkPhysicalDevice gpu{};
    uint32_t family = UINT32_MAX;
    VkPhysicalDeviceProperties props{};
    for (auto candidate : devs) {
        uint32_t n = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &n, nullptr);
        std::vector<VkQueueFamilyProperties> q(n);
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &n, q.data());
        for (uint32_t i = 0; i < n; ++i)
            if ((q[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && q[i].timestampValidBits) {
                gpu = candidate;
                family = i;
                break;
            }
        if (gpu)
            break;
    }
    if (!gpu)
        throw std::runtime_error("no Vulkan graphics queue with timestamps");
    vkGetPhysicalDeviceProperties(gpu, &props);
    std::cout << "GPU: " << props.deviceName << "\n";
    float prio = 1;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkPhysicalDeviceVulkan12Features feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    feat.bufferDeviceAddress = VK_TRUE;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &feat;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VkDevice device{};
    check(vkCreateDevice(gpu, &dci, nullptr, &device), "vkCreateDevice");
    VkQueue queue{};
    vkGetDeviceQueue(device, family, 0, &queue);
    uint32_t words = 6 + kVerticesPerCreature * 13;
    uint64_t low = 0;
    std::ifstream input;
    if (fixture) {
        input.open(argv[3], std::ios::binary | std::ios::ate);
        const auto size = std::streamoff(input.tellg());
        if (size < 32 || size > 128 * 1024 * 1024 || size % 4)
            throw std::runtime_error("Invalid butterfly fixture");
        words = uint32_t((size - 8) / 4);
        input.seekg(0);
        input.read(reinterpret_cast<char*>(&low), 8);
        if (low >= words * 4) throw std::runtime_error("Invalid LOD offset");
    }
    Buffer table = buffer(
        gpu, device, words * 4,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, true);
    if (fixture) {
        if (!input.read(static_cast<char*>(table.mapped), words * 4))
            throw std::runtime_error("Incomplete butterfly fixture");
    } else {
        std::memset(table.mapped, 0, words * 4);
        auto *tw = static_cast<uint32_t *>(table.mapped);
        tw[0] = kVerticesPerCreature;
        tw[1] = kVerticesPerCreature * 6;
        tw[2] = 0;
        tw[3] = tw[4] = tw[5] = kVerticesPerCreature * 12;
        auto bits = [](float v) {
            uint32_t x;
            std::memcpy(&x, &v, 4);
            return x;
        };
        for (uint32_t v = 0; v < kVerticesPerCreature; ++v) {
            const uint32_t corner = v % 3;
            const uint32_t tri = v / 3;
            const float baseX = (tri % 25) * .002f - .025f;
            const float baseY = (tri / 25 % 40) * .002f - .04f;
            const float dx = corner == 1 ? .0012f : (corner == 2 ? -.0005f : 0.0f);
            const float dy = corner == 2 ? .0011f : 0.0f;
            uint32_t p = 6 + v * 6;
            tw[p] = bits(baseX + dx);
            tw[p + 1] = bits(baseY + dy);
            tw[p + 2] = bits((tri / 1000) * .01f - .005f);
            tw[p + 3] = bits(0);
            tw[p + 4] = bits(1);
            tw[p + 5] = bits(0);
            uint32_t c = 6 + tw[1] + v * 6;
            tw[c] = bits(.25f);
            tw[c + 1] = bits(.48f);
            tw[c + 2] = bits(.18f);
            tw[c + 3] = bits(.48f);
            tw[6 + kVerticesPerCreature * 12 + v] = v;
        }
        for (uint32_t v = 0; v < kVerticesPerCreature; ++v) {
            if (tw[6 + kVerticesPerCreature * 12 + v] >= kVerticesPerCreature)
                throw std::runtime_error("fauna index out of bounds");
            if (6 + v * 6 + 5 >= words || 6 + tw[1] + v * 6 + 2 >= words || 6 + tw[3] + v >= words)
                throw std::runtime_error("fauna BDA stream out of bounds");
        }
    }
    if (fixture) {
        const auto* header = static_cast<const uint32_t*>(table.mapped);
        const auto* distant = header + low / 4;
        if (low % 4 || low / 4 + 6 > words) throw std::runtime_error("Invalid LOD header");
        nearCorners = header[4] - header[3];
        farCorners = distant[4] - distant[3];
        if (uint64_t(header[4]) + 6 > words || uint64_t(distant[4]) + low / 4 + 6 > words ||
            !nearCorners || !farCorners) throw std::runtime_error("Invalid fixture index range");
    }
    Buffer verts =
        buffer(gpu, device, sizeof(Vertex) * kCreatures, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, true);
    auto *vv = static_cast<Vertex *>(verts.mapped);
    for (uint32_t i = 0; i < kCreatures; ++i) {
        float x = -.9f + float(i % 10) * .2f, y = .78f - float(i / 10) * .26f;
        Vertex one{};
        one.place[0] = x;
        one.place[1] = y;
        one.place[2] = .5f;
        one.place[3] = 1;
        one.rotation[1] = 1;
        one.rotation[3] = 0;
        one.ref[0] = uint32_t(table.address);
        one.ref[1] = uint32_t(table.address >> 32);
        one.blend[2] = 1;
        if (fixture) {
            const bool close = i < 4;
            const auto address = table.address + (close ? 0 : low);
            one.ref[0] = uint32_t(address);
            one.ref[1] = uint32_t(address >> 32);
            one.place[0] = close ? -.75f + .5f * i : -.95f + .060f * ((i - 4) % 32);
            one.place[1] = close ? -.75f : -.45f + .09f * ((i - 4) / 32);
            one.place[3] = (close ? 110.f : 10.f) / (.0524f * kWidth * .5f);
            one.rotation[1] = .6f;
            one.rotation[2] = .8f;
            if (bird || deer) {
                one.ref[3] = 1u << 16;
                one.blend[1] = .5f;
                one.place[3] *= .0524f / .23f;
            }
            if (deer) {
                one.place[0] = 0;
                one.place[1] = -.5f;
                one.place[3] = .42f;
                one.rotation[1] = 1;
                one.rotation[2] = 0;
                one.rotation[3] = 1.5707963f;
            }
        }
        vv[i] = one;
    }
    Buffer ubo = buffer(gpu, device, sizeof(Frame), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true);
    Frame frame{};
    for (int i = 0; i < 16; i += 5)
        frame.viewProj[i] = 1;
    if (fixture) frame.eye[2] = 3;
    frame.sunDir[1] = .8f;
    frame.sunDir[3] = 0;
    frame.sunRadiance[0] = frame.sunRadiance[1] = frame.sunRadiance[2] = 1;
    frame.sunRadiance[3] = 1;
    frame.skyFallback[0] = .2f;
    frame.skyFallback[1] = .3f;
    frame.skyFallback[2] = .5f;
    frame.sunShadow[0] = 0;
    frame.skyEnv[3] = 0;
    std::memcpy(ubo.mapped, &frame, sizeof(frame));
    Image color = image(gpu, device, VK_FORMAT_R8G8B8A8_UNORM,
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                        VK_IMAGE_ASPECT_COLOR_BIT, kWidth, kHeight),
          depth =
              image(gpu, device, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                    VK_IMAGE_ASPECT_DEPTH_BIT, kWidth, kHeight),
          sky = image(gpu, device, VK_FORMAT_R8G8B8A8_UNORM,
                      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                      VK_IMAGE_ASPECT_COLOR_BIT, 1, 1),
          shadow = image(gpu, device, VK_FORMAT_D32_SFLOAT,
                         VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                         VK_IMAGE_ASPECT_DEPTH_BIT, 1, 1);
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = sci.minFilter = VK_FILTER_NEAREST;
    sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.compareEnable = VK_TRUE;
    sci.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    VkSampler sampler{};
    check(vkCreateSampler(device, &sci, nullptr, &sampler), "vkCreateSampler");
    VkDescriptorSetLayoutBinding bs[3] = {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
         VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr}};
    VkDescriptorSetLayoutCreateInfo sl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    sl.bindingCount = 3;
    sl.pBindings = bs;
    VkDescriptorSetLayout setLayout{};
    check(vkCreateDescriptorSetLayout(device, &sl, nullptr, &setLayout),
          "vkCreateDescriptorSetLayout");
    VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
                                  {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2}};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = 1;
    pi.poolSizeCount = 2;
    pi.pPoolSizes = ps;
    VkDescriptorPool pool{};
    check(vkCreateDescriptorPool(device, &pi, nullptr, &pool), "vkCreateDescriptorPool");
    VkDescriptorSetAllocateInfo sai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    sai.descriptorPool = pool;
    sai.descriptorSetCount = 1;
    sai.pSetLayouts = &setLayout;
    VkDescriptorSet set{};
    check(vkAllocateDescriptorSets(device, &sai, &set), "vkAllocateDescriptorSets");
    VkDescriptorBufferInfo ubi{ubo.b, 0, sizeof(Frame)};
    VkDescriptorImageInfo skyI{sampler, sky.v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        shI{sampler, shadow.v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet wr[3] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 1,
         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &ubi, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 1, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &skyI, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 2, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &shI, nullptr, nullptr}};
    vkUpdateDescriptorSets(device, 3, wr, 0, nullptr);
    VkAttachmentDescription ad[2]{};
    ad[0].format = VK_FORMAT_R8G8B8A8_UNORM;
    ad[0].samples = VK_SAMPLE_COUNT_1_BIT;
    ad[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ad[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    ad[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ad[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ad[1].format = VK_FORMAT_D32_SFLOAT;
    ad[1].samples = VK_SAMPLE_COUNT_1_BIT;
    ad[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ad[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    ad[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    ad[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    ad[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ad[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkAttachmentReference cr{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
        dr{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &cr;
    sub.pDepthStencilAttachment = &dr;
    VkRenderPassCreateInfo rpc{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rpc.attachmentCount = 2;
    rpc.pAttachments = ad;
    rpc.subpassCount = 1;
    rpc.pSubpasses = &sub;
    VkRenderPass pass{};
    check(vkCreateRenderPass(device, &rpc, nullptr, &pass), "vkCreateRenderPass");
    VkImageView views[] = {color.v, depth.v};
    VkFramebufferCreateInfo fci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    fci.renderPass = pass;
    fci.attachmentCount = 2;
    fci.pAttachments = views;
    fci.width = kWidth;
    fci.height = kHeight;
    fci.layers = 1;
    VkFramebuffer fb{};
    check(vkCreateFramebuffer(device, &fci, nullptr, &fb), "vkCreateFramebuffer");
    VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sm.codeSize = vs.size() * 4;
    sm.pCode = vs.data();
    VkShaderModule vsm{};
    check(vkCreateShaderModule(device, &sm, nullptr, &vsm), "vertex shader");
    sm.codeSize = fs.size() * 4;
    sm.pCode = fs.data();
    VkShaderModule fsm{};
    check(vkCreateShaderModule(device, &sm, nullptr, &fsm), "fragment shader");
    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    lci.setLayoutCount = 1;
    lci.pSetLayouts = &setLayout;
    VkPipelineLayout layout{};
    check(vkCreatePipelineLayout(device, &lci, nullptr, &layout), "vkCreatePipelineLayout");
    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
         VK_SHADER_STAGE_VERTEX_BIT, vsm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
         VK_SHADER_STAGE_FRAGMENT_BIT, fsm, "main", nullptr}};
    VkVertexInputBindingDescription bind{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_INSTANCE};
    VkVertexInputAttributeDescription attrs[4] = {{0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
                                                  {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16},
                                                  {2, 0, VK_FORMAT_R32G32B32A32_UINT, 32},
                                                  {3, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 48}};
    VkPipelineVertexInputStateCreateInfo vi{
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vi.vertexBindingDescriptionCount = 1;
    vi.pVertexBindingDescriptions = &bind;
    vi.vertexAttributeDescriptionCount = 4;
    vi.pVertexAttributeDescriptions = attrs;
    VkPipelineInputAssemblyStateCreateInfo ia{
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0, 0, float(kWidth), float(kHeight), 0, 1};
    VkRect2D sc{{0, 0}, {kWidth, kHeight}};
    VkPipelineViewportStateCreateInfo vsci{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vsci.viewportCount = 1;
    vsci.pViewports = &vp;
    vsci.scissorCount = 1;
    vsci.pScissors = &sc;
    VkPipelineRasterizationStateCreateInfo rs{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1;
    VkPipelineMultisampleStateCreateInfo ms{
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cb{};
    cb.colorWriteMask = 0xf;
    VkPipelineColorBlendStateCreateInfo cbs{
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cbs.attachmentCount = 1;
    cbs.pAttachments = &cb;
    VkPipelineDepthStencilStateCreateInfo ds{
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipeline pipeline{};
    VkGraphicsPipelineCreateInfo g{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    g.stageCount = 2;
    g.pStages = stages;
    g.pVertexInputState = &vi;
    g.pInputAssemblyState = &ia;
    g.pViewportState = &vsci;
    g.pRasterizationState = &rs;
    g.pMultisampleState = &ms;
    g.pColorBlendState = &cbs;
    g.pDepthStencilState = &ds;
    g.layout = layout;
    g.renderPass = pass;
    check(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &g, nullptr, &pipeline),
          "vkCreateGraphicsPipelines");
    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qi.queryCount = 2;
    VkQueryPool query{};
    check(vkCreateQueryPool(device, &qi, nullptr, &query), "vkCreateQueryPool");
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.queueFamilyIndex = family;
    VkCommandPool cp{};
    check(vkCreateCommandPool(device, &cpi, nullptr, &cp), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = cp;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VkCommandBuffer cmd{};
    check(vkAllocateCommandBuffers(device, &cai, &cmd), "vkAllocateCommandBuffers");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    check(vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer");
    VkImageMemoryBarrier bars[2]{};
    for (auto &b : bars) {
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = 0;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    }
    bars[1].image = shadow.i;
    bars[1].subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    bars[0].image = sky.i;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, 2, bars);
    vkCmdResetQueryPool(cmd, query, 0, 2);
    VkClearValue clears[2]{};
    clears[0].color = {{.02f, .03f, .05f, 1}};
    clears[1].depthStencil = {1, 0};
    VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    rbi.renderPass = pass;
    rbi.framebuffer = fb;
    rbi.renderArea = sc;
    rbi.clearValueCount = 2;
    rbi.pClearValues = clears;
    vkCmdBeginRenderPass(cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query, 0);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set, 0, nullptr);
    VkDeviceSize zero = 0;
    if (fixture) {
        vkCmdBindVertexBuffers(cmd, 0, 1, &verts.b, &zero);
        vkCmdDraw(cmd, nearCorners, nearCount, 0, 0);
        if (kCreatures > nearCount) vkCmdDraw(cmd, farCorners, kCreatures - nearCount, 0, nearCount);
    } else for (uint32_t i = 0; i < kCreatures; ++i) {
        VkDeviceSize off = VkDeviceSize(i) * sizeof(Vertex);
        vkCmdBindVertexBuffers(cmd, 0, 1, &verts.b, &off);
        vkCmdDraw(cmd, kVerticesPerCreature, 1, 0, 0);
    }
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, query, 1);
    vkCmdEndRenderPass(cmd);
    check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    std::vector<double> samples;
    for (int i = 0; i < 35; ++i) {
        check(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
        check(vkQueueWaitIdle(queue), "vkQueueWaitIdle");
        uint64_t ts[2]{};
        check(vkGetQueryPoolResults(device, query, 0, 2, sizeof(ts), ts, 8,
                                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
              "vkGetQueryPoolResults");
        double us = double(ts[1] - ts[0]) * props.limits.timestampPeriod / 1000.0;
        if (i >= 5)
            samples.push_back(us);
    }
    std::sort(samples.begin(), samples.end());
    std::cout << std::fixed << std::setprecision(3)
              << "fauna_model_raster: PASS instances=" << kCreatures
              << " device=" << props.deviceName
              << " triangles=" << (fixture ? (nearCorners * nearCount + farCorners * (kCreatures - nearCount)) / 3
                                      : kCreatures * kVerticesPerCreature / 3)
              << " gpu_raster_us=" << samples[15] << " p95_us=" << samples[28]
              << " offscreen=" << kWidth << "x" << kHeight << "\n";
    vkDestroyCommandPool(device, cp, nullptr);
    vkDestroyQueryPool(device, query, nullptr);
    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyPipelineLayout(device, layout, nullptr);
    vkDestroyShaderModule(device, vsm, nullptr);
    vkDestroyShaderModule(device, fsm, nullptr);
    vkDestroyFramebuffer(device, fb, nullptr);
    vkDestroyRenderPass(device, pass, nullptr);
    vkDestroyDescriptorPool(device, pool, nullptr);
    vkDestroyDescriptorSetLayout(device, setLayout, nullptr);
    vkDestroySampler(device, sampler, nullptr);
    destroy(color);
    destroy(depth);
    destroy(sky);
    destroy(shadow);
    ubo.destroy();
    verts.destroy();
    table.destroy();
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    return 0;
} catch (const std::exception &e) {
    std::cerr << "creature_model_raster_probe: " << e.what() << '\n';
    return 2;
}
