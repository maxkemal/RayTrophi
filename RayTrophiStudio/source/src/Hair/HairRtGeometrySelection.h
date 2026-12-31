#pragma once
// Device capability, never GPU name/vendor selection. The extension feature
// ABI below is published by Khronos (Vulkan-Headers, Apache-2.0 OR MIT).
// Keep the compatibility declaration private for older SDK 1.3.275 headers.
#include <vulkan/vulkan.h>
#include <vector>
#include <cstring>
namespace Hair::RtGeometry {
enum class Path { Analytic, Dots, NativeLss };
struct Support {
    bool hardwareRt=false,nativeExtension=false,nativeFeature=false,maintenance5=false;
    bool nativeReady=false,dotsReady=false; // actual enabled device + valid installed pipeline
};
inline Path choose(const Support& s){
    if(!s.hardwareRt)return Path::Analytic;
    if(s.nativeExtension&&s.nativeFeature&&s.maintenance5&&s.nativeReady)return Path::NativeLss;
    if(s.dotsReady)return Path::Dots;
    return Path::Analytic;
}
// enabledApiVersion is the instance/device API contract, not the GPU name.
inline Support query(VkPhysicalDevice physical,uint32_t enabledApiVersion=VK_API_VERSION_1_2){
    Support s;if(!physical)return s;
    uint32_t count=0;if(vkEnumerateDeviceExtensionProperties(physical,nullptr,&count,nullptr)!=VK_SUCCESS)return s;
    std::vector<VkExtensionProperties> extensions(count);
    VkResult result=vkEnumerateDeviceExtensionProperties(physical,nullptr,&count,extensions.data());
    if(result!=VK_SUCCESS&&result!=VK_INCOMPLETE)return s;
    extensions.resize(count);
    auto has=[&](const char* n){for(const auto& e:extensions)if(!std::strcmp(e.extensionName,n))return true;return false;};
    s.nativeExtension=has("VK_NV_ray_tracing_linear_swept_spheres");
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR rt{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
    if(has(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME)&&has(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME)){
        as.pNext=&rt;VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};f.pNext=&as;
        vkGetPhysicalDeviceFeatures2(physical,&f);s.hardwareRt=as.accelerationStructure&&rt.rayTracingPipeline;
    }
    if(s.nativeExtension){
        // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_LINEAR_SWEPT_SPHERES_FEATURES_NV
        struct NativeFeature {VkStructureType sType;void* pNext;VkBool32 spheres,linearSweptSpheres;};
        NativeFeature native{static_cast<VkStructureType>(1000429008),nullptr,0,0};
        VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};f.pNext=&native;vkGetPhysicalDeviceFeatures2(physical,&f);
        s.nativeFeature=native.linearSweptSpheres!=0;
    }
#if defined(VK_KHR_maintenance5)
    VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(physical,&props);
    const uint32_t api14=VK_MAKE_API_VERSION(0,1,4,0);
    if(has(VK_KHR_MAINTENANCE_5_EXTENSION_NAME)||(enabledApiVersion>=api14&&props.apiVersion>=api14)){
        VkPhysicalDeviceMaintenance5FeaturesKHR m{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR};
        VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};f.pNext=&m;vkGetPhysicalDeviceFeatures2(physical,&f);
        s.maintenance5=m.maintenance5!=0;
    }
#endif
    return s;
}
}
