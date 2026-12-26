#pragma once
#include <vulkan/vulkan.h>

namespace Fauna::Render {
// Called before recording, including empty frames. No queue wait on the frame thread.
void collectModels(VkDevice device, VkQueue queue, uint32_t family, bool tracing);
bool consumeModelInvalidation(VkDevice device);
void beginModelReaders(VkDevice device, VkBuffer records);
void retainModelReader(VkDevice device, const float* address);
} // namespace Fauna::Render
