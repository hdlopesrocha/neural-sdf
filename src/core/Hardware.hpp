#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace tsl {

struct CpuInfo {
    int logicalCores = 0;
    std::string modelName;
    uint64_t totalMemoryKiB = 0;
};

struct VulkanDeviceInfo {
    std::string name;
    std::string driverName;
    uint32_t apiVersion = 0;
    uint32_t vendorId = 0;
    uint32_t deviceId = 0;
    uint32_t deviceType = 0;  // VkPhysicalDeviceType
    bool hasComputeQueue = false;
    uint64_t maxStorageBufferRange = 0;
    uint64_t maxComputeWorkGroupInvocations = 0;
};

CpuInfo detectCpu();
std::vector<VulkanDeviceInfo> enumerateVulkanDevices(std::string* error = nullptr);
std::string vulkanApiVersionString(uint32_t version);

}  // namespace tsl
