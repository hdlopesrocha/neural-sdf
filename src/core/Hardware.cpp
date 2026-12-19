#include "src/core/Hardware.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <thread>

#if defined(TSL_HAVE_VULKAN)
#include <vulkan/vulkan.h>
#endif

namespace tsl {

CpuInfo detectCpu() {
    CpuInfo info;
    info.logicalCores = static_cast<int>(std::thread::hardware_concurrency());
    std::ifstream cpuinfo("/proc/cpuinfo");
    std::string line;
    while (std::getline(cpuinfo, line)) {
        if (line.rfind("model name", 0) == 0) {
            auto pos = line.find(':');
            if (pos != std::string::npos) {
                info.modelName = line.substr(pos + 1);
                while (!info.modelName.empty() && info.modelName.front() == ' ') info.modelName.erase(info.modelName.begin());
            }
            break;
        }
    }
    std::ifstream meminfo("/proc/meminfo");
    while (std::getline(meminfo, line)) {
        if (line.rfind("MemTotal:", 0) == 0) {
            std::istringstream ss(line.substr(9));
            ss >> info.totalMemoryKiB;
            break;
        }
    }
    return info;
}

std::string vulkanApiVersionString(uint32_t version) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%u.%u.%u", VK_VERSION_MAJOR(version), VK_VERSION_MINOR(version),
                  VK_VERSION_PATCH(version));
    return buf;
}

std::vector<VulkanDeviceInfo> enumerateVulkanDevices(std::string* error) {
    std::vector<VulkanDeviceInfo> out;
#if defined(TSL_HAVE_VULKAN)
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "terrain-sdf-learning";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    VkResult r = vkCreateInstance(&ci, nullptr, &instance);
    if (r != VK_SUCCESS) {
        if (error) *error = "vkCreateInstance failed (" + std::to_string(r) + ")";
        return out;
    }
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance, &count, nullptr);
    std::vector<VkPhysicalDevice> devices(count);
    if (count) vkEnumeratePhysicalDevices(instance, &count, devices.data());
    for (VkPhysicalDevice dev : devices) {
        VulkanDeviceInfo info;
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(dev, &props);
        info.name = props.deviceName;
        info.apiVersion = props.apiVersion;
        info.vendorId = props.vendorID;
        info.deviceId = props.deviceID;
        info.deviceType = static_cast<uint32_t>(props.deviceType);
        info.maxStorageBufferRange = props.limits.maxStorageBufferRange;
        info.maxComputeWorkGroupInvocations = props.limits.maxComputeWorkGroupInvocations;
        uint32_t qcount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(dev, &qcount, nullptr);
        std::vector<VkQueueFamilyProperties> queues(qcount);
        vkGetPhysicalDeviceQueueFamilyProperties(dev, &qcount, queues.data());
        for (const auto& q : queues) {
            if (q.queueFlags & VK_QUEUE_COMPUTE_BIT) info.hasComputeQueue = true;
        }
        uint32_t extCount = 0;
        vkEnumerateDeviceExtensionProperties(dev, nullptr, &extCount, nullptr);
        std::vector<VkExtensionProperties> exts(extCount);
        vkEnumerateDeviceExtensionProperties(dev, nullptr, &extCount, exts.data());
        for (const auto& ext : exts) {
            if (std::string(ext.extensionName) == "VK_KHR_driver_properties") {
                auto fn = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
                    vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceProperties2"));
                if (fn) {
                    VkPhysicalDeviceDriverProperties driver{};
                    driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
                    VkPhysicalDeviceProperties2 props2{};
                    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                    props2.pNext = &driver;
                    fn(dev, &props2);
                    info.driverName = driver.driverName;
                }
            }
        }
        out.push_back(info);
    }
    vkDestroyInstance(instance, nullptr);
#else
    if (error) *error = "built without Vulkan (TSL_HAVE_VULKAN undefined)";
#endif
    return out;
}

}  // namespace tsl
