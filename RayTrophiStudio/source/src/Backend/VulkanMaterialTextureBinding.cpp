#include "Backend/VulkanMaterialTextureBinding.h"
#include "Backend/VulkanBackend.h"
#include "Backend/VulkanMaterialTextureStorage.h"

#include <algorithm>

namespace Backend::MaterialTextureBinding {

namespace {

// The largest layout has 14 non-page samplers, 16 storage buffers, one storage
// image, one uniform buffer and four colour attachments. Reserve all of them
// before choosing a shader ABI. Auxiliary compute passes use fewer resources.
constexpr uint32_t selectPages(uint32_t samplers, uint32_t images, uint32_t resources) {
    return samplers >= kWidePages + 14 && images >= kWidePages + 14 &&
           resources >= kWidePages + 36 ? kWidePages : kPortablePages;
}

static_assert(selectPages(78, 78, 100) == 64);
static_assert(selectPages(77, 78, 100) == 32);
static_assert(selectPages(78, 77, 100) == 32);
static_assert(selectPages(78, 78, 99) == 32);

} // namespace

uint32_t pageCount(const VulkanRT::VulkanDevice& device) {
#ifdef __ANDROID__
    (void)device;
    return kPortablePages;
#else
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(device.getPhysicalDevice(), &properties);
    const auto& limits = properties.limits;
    return selectPages(
        (std::min)(limits.maxPerStageDescriptorSamplers, limits.maxDescriptorSetSamplers),
        (std::min)(limits.maxPerStageDescriptorSampledImages, limits.maxDescriptorSetSampledImages),
        limits.maxPerStageResources);
#endif
}

std::string shaderName(const VulkanRT::VulkanDevice& device, std::string name) {
    if (pageCount(device) == kWidePages) {
        name.insert(name.size() - 4, "_pages64");
    }
    return name;
}

void queryCoreFeatures(VkPhysicalDevice device, VkPhysicalDeviceFeatures& core) {
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    vkGetPhysicalDeviceFeatures2(device, &features);
    core = features.features;
}

VkDescriptorSetLayoutBinding pagesBinding(const VulkanRT::VulkanDevice& device,
                                          uint32_t binding, VkShaderStageFlags stages) {
    VkDescriptorSetLayoutBinding b{};
    b.binding = binding;
    b.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    b.descriptorCount = pageCount(device);
    b.stageFlags = stages;
    return b;
}

VkDescriptorSetLayoutBinding refTableBinding(uint32_t binding, VkShaderStageFlags stages) {
    VkDescriptorSetLayoutBinding b{};
    b.binding = binding;
    b.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    b.descriptorCount = 1;
    b.stageFlags = stages;
    return b;
}

VkDescriptorPoolSize pagesPoolSize(const VulkanRT::VulkanDevice& device, uint32_t extraSamplers) {
    return {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, pageCount(device) + extraSamplers};
}

bool collect(VulkanRT::VulkanDevice& device,
             std::unique_ptr<MaterialTextureStorage::Storage>& storage,
             Descriptors& out) {
    if (!storage) {
        storage = std::make_unique<MaterialTextureStorage::Storage>(device);
    }
    if (!storage->ensureDescriptorResources(device)) {
        return false;
    }
    out.count = storage->pageBudget();
    storage->pageDescriptorImages(out.pages.data());
    out.refTable = storage->refTableDescriptor();
    return true;
}

void makeWrites(VkDescriptorSet set, uint32_t pagesBindingIndex, uint32_t refBindingIndex,
                const Descriptors& d, VkWriteDescriptorSet out[2]) {
    out[0] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    out[0].dstSet = set;
    out[0].dstBinding = pagesBindingIndex;
    out[0].descriptorCount = d.count;
    out[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    out[0].pImageInfo = d.pages.data();
    out[1] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    out[1].dstSet = set;
    out[1].dstBinding = refBindingIndex;
    out[1].descriptorCount = 1;
    out[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    out[1].pBufferInfo = &d.refTable;
}

bool writeAll(VulkanRT::VulkanDevice& device,
              std::unique_ptr<MaterialTextureStorage::Storage>& storage,
              VkDescriptorSet set, uint32_t pagesBindingIndex, uint32_t refBindingIndex) {
    Descriptors d;
    if (!set || !collect(device, storage, d)) return false;
    VkWriteDescriptorSet w[2];
    makeWrites(set, pagesBindingIndex, refBindingIndex, d, w);
    vkUpdateDescriptorSets(device.getDevice(), 2, w, 0, nullptr);
    return true;
}

} // namespace Backend::MaterialTextureBinding
