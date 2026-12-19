#include "src/vulkan/VulkanInference.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <cstdlib>
#include <fstream>

#include "src/core/Config.hpp"

#if defined(TSL_HAVE_VULKAN)
#include <vulkan/vulkan.h>
#endif

namespace tsl {

namespace {

constexpr uint32_t kMaxEncodingDim = 192;
constexpr uint32_t kMaxWidth = 192;
constexpr uint32_t kMaxLayers = 16;
constexpr uint32_t kWorkgroupSize = 64;

int activationCode(const std::string& name) {
    if (name == "silu") return 0;
    if (name == "tanh") return 1;
    if (name == "relu") return 2;
    if (name == "sine") return 3;
    if (name == "sigmoid") return 4;
    if (name == "softplus") return 5;
    return -1;
}

bool findSpirvPath(const std::string& requested, std::string& resolved) {
    std::vector<std::string> candidates;
    if (!requested.empty()) candidates.push_back(requested);
    if (const char* root = std::getenv("TSL_ROOT")) {
        candidates.push_back(std::string(root) + "/bin/shaders/neural_sdf.spv");
    }
    candidates.push_back("bin/shaders/neural_sdf.spv");
    candidates.push_back("../bin/shaders/neural_sdf.spv");
    for (const auto& c : candidates) {
        std::ifstream f(c, std::ios::binary);
        if (f.good()) {
            resolved = c;
            return true;
        }
    }
    return false;
}

std::string siblingSpvPath(const std::string& mainSpv, const std::string& fileName) {
    const size_t slash = mainSpv.find_last_of("/\\");
    if (slash == std::string::npos) return fileName;
    return mainSpv.substr(0, slash + 1) + fileName;
}

struct ShaderConfig {
    uint32_t cfg[4];
    float extra[4];
};
static_assert(sizeof(ShaderConfig) == 32, "config block must be 32 bytes");

bool packNeuralModel(const Model& model, ShaderConfig& cfg, std::vector<float>& weights,
                     std::vector<uint32_t>& layerDesc) {
    const NeuralSdf& n = model.neural();
    cfg = ShaderConfig{};
    cfg.cfg[0] = static_cast<uint32_t>(n.encodingDim());
    cfg.cfg[1] = static_cast<uint32_t>(n.layers().size());
    cfg.cfg[2] = static_cast<uint32_t>(n.encoding() == "none" ? 0 : n.fourierNumFrequencies());
    cfg.cfg[3] = static_cast<uint32_t>(activationCode(n.activation()));
    cfg.extra[0] = n.residualEnabled() ? n.residualAmplitude() : 0.0f;
    uint32_t flags = 0;
    if (n.encoding() == "none" || n.fourierIncludeInput()) flags |= 1u;
    cfg.extra[1] = static_cast<float>(flags);
    weights.clear();
    layerDesc.clear();
    const size_t m = 3u * static_cast<size_t>(n.encoding() == "none" ? 0 : n.fourierNumFrequencies());
    if (m > 0) weights.insert(weights.end(), n.fourierWeight().begin(), n.fourierWeight().end());
    for (const auto& l : n.layers()) {
        const uint32_t wOff = static_cast<uint32_t>(weights.size());
        weights.insert(weights.end(), l.W->begin(), l.W->end());
        const uint32_t bOff = static_cast<uint32_t>(weights.size());
        weights.insert(weights.end(), l.b->begin(), l.b->end());
        layerDesc.push_back(static_cast<uint32_t>(l.in));
        layerDesc.push_back(static_cast<uint32_t>(l.out));
        layerDesc.push_back(wOff);
        layerDesc.push_back(bOff);
    }
    return true;
}

}  // namespace

struct VulkanInference::Impl {
#if defined(TSL_HAVE_VULKAN)
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptorLayout = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkShaderModule shader = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkShaderModule blendShader = VK_NULL_HANDLE;
    VkPipeline blendPipeline = VK_NULL_HANDLE;
    bool blendEnabled = false;
    VkShaderModule renderShader = VK_NULL_HANDLE;
    VkPipeline renderPipeline = VK_NULL_HANDLE;
    bool renderEnabled = false;
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    struct Buffer {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        void* mapped = nullptr;
        VkDeviceSize capacity = 0;
    };
    Buffer configBuf, weightsBuf, layersBuf, inputBuf, outputBuf;
    Buffer configBufB, weightsBufB, layersBufB;
    Buffer renderOutBuf, renderParamsBuf;
    uint32_t maxPointsCapacity = 0;
    uint32_t renderCapacityPixels = 0;
    uint64_t maxStorageRange = 0;

    void destroyBuffer(Buffer& b) {
        if (b.mapped && b.memory != VK_NULL_HANDLE) vkUnmapMemory(device, b.memory);
        if (b.buffer != VK_NULL_HANDLE) vkDestroyBuffer(device, b.buffer, nullptr);
        if (b.memory != VK_NULL_HANDLE) vkFreeMemory(device, b.memory, nullptr);
        b = Buffer{};
    }

    bool createHostBuffer(Buffer& b, VkDeviceSize size, std::string* error) {
        if (size == 0) size = 1;
        if (b.buffer != VK_NULL_HANDLE && b.mapped != nullptr && b.capacity >= size) {
            return true;  // reuse existing mapped GPU buffer
        }
        destroyBuffer(b);
        VkBufferCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        ci.size = size;
        ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device, &ci, nullptr, &b.buffer) != VK_SUCCESS) {
            if (error) *error = "vkCreateBuffer failed";
            return false;
        }
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, b.buffer, &req);
        VkPhysicalDeviceMemoryProperties memProps{};
        vkGetPhysicalDeviceMemoryProperties(physical, &memProps);
        uint32_t typeIndex = UINT32_MAX;
        const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) &&
                (memProps.memoryTypes[i].propertyFlags & want) == want) {
                typeIndex = i;
                break;
            }
        }
        if (typeIndex == UINT32_MAX) {
            if (error) *error = "no host-visible coherent memory type for storage buffer";
            return false;
        }
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = typeIndex;
        if (vkAllocateMemory(device, &ai, nullptr, &b.memory) != VK_SUCCESS) {
            if (error) *error = "vkAllocateMemory failed";
            return false;
        }
        if (vkBindBufferMemory(device, b.buffer, b.memory, 0) != VK_SUCCESS) {
            if (error) *error = "vkBindBufferMemory failed";
            return false;
        }
        if (vkMapMemory(device, b.memory, 0, req.size, 0, &b.mapped) != VK_SUCCESS) {
            if (error) *error = "vkMapMemory failed";
            return false;
        }
        b.capacity = size;
        return true;
    }

    void destroyAll() {
        if (device != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device);
            if (pipeline != VK_NULL_HANDLE) { vkDestroyPipeline(device, pipeline, nullptr); pipeline = VK_NULL_HANDLE; }
            if (blendPipeline != VK_NULL_HANDLE) { vkDestroyPipeline(device, blendPipeline, nullptr); blendPipeline = VK_NULL_HANDLE; }
            if (renderPipeline != VK_NULL_HANDLE) { vkDestroyPipeline(device, renderPipeline, nullptr); renderPipeline = VK_NULL_HANDLE; }
            if (shader != VK_NULL_HANDLE) { vkDestroyShaderModule(device, shader, nullptr); shader = VK_NULL_HANDLE; }
            if (blendShader != VK_NULL_HANDLE) { vkDestroyShaderModule(device, blendShader, nullptr); blendShader = VK_NULL_HANDLE; }
            if (renderShader != VK_NULL_HANDLE) { vkDestroyShaderModule(device, renderShader, nullptr); renderShader = VK_NULL_HANDLE; }
            if (pipelineLayout != VK_NULL_HANDLE) { vkDestroyPipelineLayout(device, pipelineLayout, nullptr); pipelineLayout = VK_NULL_HANDLE; }
            if (descriptorPool != VK_NULL_HANDLE) { vkDestroyDescriptorPool(device, descriptorPool, nullptr); descriptorPool = VK_NULL_HANDLE; descriptorSet = VK_NULL_HANDLE; }
            if (descriptorLayout != VK_NULL_HANDLE) { vkDestroyDescriptorSetLayout(device, descriptorLayout, nullptr); descriptorLayout = VK_NULL_HANDLE; }
            if (fence != VK_NULL_HANDLE) { vkDestroyFence(device, fence, nullptr); fence = VK_NULL_HANDLE; }
            if (commandPool != VK_NULL_HANDLE) { vkDestroyCommandPool(device, commandPool, nullptr); commandPool = VK_NULL_HANDLE; commandBuffer = VK_NULL_HANDLE; }
            destroyBuffer(configBuf);
            destroyBuffer(weightsBuf);
            destroyBuffer(layersBuf);
            destroyBuffer(inputBuf);
            destroyBuffer(outputBuf);
            destroyBuffer(configBufB);
            destroyBuffer(weightsBufB);
            destroyBuffer(layersBufB);
            destroyBuffer(renderOutBuf);
            destroyBuffer(renderParamsBuf);
            renderCapacityPixels = 0;
            vkDestroyDevice(device, nullptr);
            device = VK_NULL_HANDLE;
        }
        if (instance != VK_NULL_HANDLE) {
            vkDestroyInstance(instance, nullptr);
            instance = VK_NULL_HANDLE;
        }
        physical = VK_NULL_HANDLE;
        queue = VK_NULL_HANDLE;
        blendEnabled = false;
        renderEnabled = false;
    }

    void updateDescriptors(const Buffer& weightsA, const Buffer& layersA,
                           const Buffer& weightsB, const Buffer& layersB) {
        VkDescriptorBufferInfo infos[8]{};
        VkBuffer bufs[8] = {configBuf.buffer, weightsA.buffer, layersA.buffer, inputBuf.buffer,
                            outputBuf.buffer, configBufB.buffer, weightsB.buffer, layersB.buffer};
        VkDeviceSize sizes[8] = {configBuf.capacity, weightsA.capacity, layersA.capacity,
                                 inputBuf.capacity, outputBuf.capacity, configBufB.capacity,
                                 weightsB.capacity, layersB.capacity};
        VkWriteDescriptorSet writes[8]{};
        for (int i = 0; i < 8; ++i) {
            infos[i].buffer = bufs[i];
            infos[i].offset = 0;
            infos[i].range = sizes[i];
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = descriptorSet;
            writes[i].dstBinding = static_cast<uint32_t>(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(device, 8, writes, 0, nullptr);
    }

    void updateRenderDescriptors(VkBuffer weightsA, VkBuffer layersA,
                                 VkBuffer output, VkBuffer params,
                                 VkBuffer weightsB, VkBuffer layersB) {
        VkDescriptorBufferInfo infos[8]{};
        VkBuffer bufs[8] = {configBuf.buffer, weightsA, layersA, output,
                            configBufB.buffer, weightsB, layersB, params};
        VkDeviceSize sizes[8] = {configBuf.capacity, weightsBuf.capacity, layersBuf.capacity,
                                 renderOutBuf.capacity, configBufB.capacity, weightsBufB.capacity,
                                 layersBufB.capacity, renderParamsBuf.capacity};
        // use capacities of locally provided buffers where they differ
        sizes[1] = std::max<VkDeviceSize>(sizes[1], 1);
        sizes[2] = std::max<VkDeviceSize>(sizes[2], 1);
        sizes[4] = std::max<VkDeviceSize>(sizes[4], 1);
        sizes[5] = std::max<VkDeviceSize>(sizes[5], 1);
        sizes[6] = std::max<VkDeviceSize>(sizes[6], 1);
        VkWriteDescriptorSet writes[8]{};
        for (int i = 0; i < 8; ++i) {
            infos[i].buffer = bufs[i];
            infos[i].offset = 0;
            infos[i].range = sizes[i];
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = descriptorSet;
            writes[i].dstBinding = static_cast<uint32_t>(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(device, 8, writes, 0, nullptr);
    }
#endif
};

VulkanInference::VulkanInference() : impl_(new Impl()) {}

VulkanInference::~VulkanInference() { shutdown(); }

bool VulkanInference::available(std::string* reason) {
#if defined(TSL_HAVE_VULKAN)
    (void)reason;
    return true;
#else
    if (reason) *reason = "built without Vulkan (TSL_HAVE_VULKAN undefined)";
    return false;
#endif
}

std::vector<VulkanDeviceDetails> VulkanInference::listDevices(std::string* error) {
    std::vector<VulkanDeviceDetails> out;
#if defined(TSL_HAVE_VULKAN)
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "neural-sdf";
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
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(dev, &props);
        VulkanDeviceDetails d;
        d.name = props.deviceName;
        d.apiVersion = std::to_string(VK_VERSION_MAJOR(props.apiVersion)) + "." +
                       std::to_string(VK_VERSION_MINOR(props.apiVersion)) + "." +
                       std::to_string(VK_VERSION_PATCH(props.apiVersion));
        d.vendorId = props.vendorID;
        d.deviceId = props.deviceID;
        d.deviceType = static_cast<uint32_t>(props.deviceType);
        d.maxStorageBufferRange = props.limits.maxStorageBufferRange;
        VkPhysicalDeviceDriverProperties drv{};
        drv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &drv;
        auto fn = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceProperties2"));
        if (fn) {
            fn(dev, &p2);
            d.driverName = drv.driverName;
        }
        out.push_back(d);
    }
    vkDestroyInstance(instance, nullptr);
#else
    if (error) *error = "built without Vulkan";
#endif
    return out;
}

bool VulkanInference::initialize(const std::string& spvPath, std::string* error,
                                 const VulkanSelectOptions& options) {
#if !defined(TSL_HAVE_VULKAN)
    (void)spvPath; (void)options;
    if (error) *error = "built without Vulkan (TSL_HAVE_VULKAN undefined)";
    return false;
#else
    shutdown();
    auto fail = [&](const std::string& msg) {
        if (error) *error = msg;
        return false;
    };
    std::string resolvedSpv;
    if (!findSpirvPath(spvPath, resolvedSpv)) {
        return fail("SPIR-V shader not found (run `make shaders` or pass the path): " + spvPath);
    }
    std::string spvBytes;
    if (!readTextFile(resolvedSpv, spvBytes, error)) return false;
    if (spvBytes.size() < 4 || (spvBytes.size() % 4) != 0) return fail("invalid SPIR-V size: " + resolvedSpv);

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "neural-sdf";
    app.applicationVersion = 1;
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkResult r = vkCreateInstance(&ici, nullptr, &impl_->instance);
    if (r != VK_SUCCESS) return fail("vkCreateInstance failed (" + std::to_string(r) + ")");

    uint32_t devCount = 0;
    vkEnumeratePhysicalDevices(impl_->instance, &devCount, nullptr);
    if (devCount == 0) return fail("no Vulkan physical devices");
    std::vector<VkPhysicalDevice> devices(devCount);
    vkEnumeratePhysicalDevices(impl_->instance, &devCount, devices.data());

    // Device selection: explicit index > name filter > discrete > integrated >
    // virtual > CPU (if allowed) > any device with a compute queue.
    int chosen = -1;
    int bestRank = 1000;
    for (uint32_t i = 0; i < devCount; ++i) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(devices[i], &props);
        if (options.deviceIndex >= 0) {
            if (static_cast<int>(i) == options.deviceIndex) { chosen = static_cast<int>(i); break; }
            continue;
        }
        if (!options.nameContains.empty() &&
            std::string(props.deviceName).find(options.nameContains) == std::string::npos) {
            continue;
        }
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU && !options.allowCpuDevices) continue;
        int rank = 10;
        switch (props.deviceType) {
            case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: rank = 0; break;
            case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: rank = 1; break;
            case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: rank = 2; break;
            case VK_PHYSICAL_DEVICE_TYPE_CPU: rank = 3; break;
            default: rank = 4; break;
        }
        if (rank < bestRank) { bestRank = rank; chosen = static_cast<int>(i); }
    }
    if (chosen < 0) return fail("no suitable Vulkan physical device (index/name filter rejected all)");
    impl_->physical = devices[static_cast<size_t>(chosen)];

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(impl_->physical, &props);
    device_.name = props.deviceName;
    device_.apiVersion = std::to_string(VK_VERSION_MAJOR(props.apiVersion)) + "." +
                         std::to_string(VK_VERSION_MINOR(props.apiVersion)) + "." +
                         std::to_string(VK_VERSION_PATCH(props.apiVersion));
    device_.vendorId = props.vendorID;
    device_.deviceId = props.deviceID;
    device_.deviceType = static_cast<uint32_t>(props.deviceType);
    device_.maxStorageBufferRange = props.limits.maxStorageBufferRange;
    impl_->maxStorageRange = props.limits.maxStorageBufferRange;
    VkPhysicalDeviceDriverProperties drv{};
    drv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &drv;
    auto fnProps2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        vkGetInstanceProcAddr(impl_->instance, "vkGetPhysicalDeviceProperties2"));
    if (fnProps2) {
        fnProps2(impl_->physical, &p2);
        device_.driverName = drv.driverName;
    }

    uint32_t qCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(impl_->physical, &qCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(qCount);
    vkGetPhysicalDeviceQueueFamilyProperties(impl_->physical, &qCount, families.data());
    bool hasCompute = false;
    for (uint32_t i = 0; i < qCount; ++i) {
        if (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            impl_->queueFamily = i;
            hasCompute = true;
            break;
        }
    }
    if (!hasCompute) return fail("selected Vulkan device has no compute queue");

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = impl_->queueFamily;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    r = vkCreateDevice(impl_->physical, &dci, nullptr, &impl_->device);
    if (r != VK_SUCCESS) return fail("vkCreateDevice failed (" + std::to_string(r) + ")");
    vkGetDeviceQueue(impl_->device, impl_->queueFamily, 0, &impl_->queue);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = impl_->queueFamily;
    if (vkCreateCommandPool(impl_->device, &cpci, nullptr, &impl_->commandPool) != VK_SUCCESS)
        return fail("vkCreateCommandPool failed");
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = impl_->commandPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(impl_->device, &cbai, &impl_->commandBuffer) != VK_SUCCESS)
        return fail("vkAllocateCommandBuffers failed");

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(impl_->device, &fci, nullptr, &impl_->fence) != VK_SUCCESS)
        return fail("vkCreateFence failed");

    // Descriptor set layout: 8 storage buffers (model A config/weights/layers,
    // input, output, model B config/weights/layers).  The single-model shader
    // uses bindings 0-4; the fused LoD blend shader uses all 8.
    VkDescriptorSetLayoutBinding bindings[8]{};
    for (uint32_t i = 0; i < 8; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 8;
    dslci.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(impl_->device, &dslci, nullptr, &impl_->descriptorLayout) != VK_SUCCESS)
        return fail("vkCreateDescriptorSetLayout failed");

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(uint32_t);
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &impl_->descriptorLayout;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(impl_->device, &plci, nullptr, &impl_->pipelineLayout) != VK_SUCCESS)
        return fail("vkCreatePipelineLayout failed");

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spvBytes.size();
    smci.pCode = reinterpret_cast<const uint32_t*>(spvBytes.data());
    if (vkCreateShaderModule(impl_->device, &smci, nullptr, &impl_->shader) != VK_SUCCESS)
        return fail("vkCreateShaderModule failed (invalid SPIR-V: " + resolvedSpv + ")");

    VkComputePipelineCreateInfo cpci2{};
    cpci2.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci2.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci2.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci2.stage.module = impl_->shader;
    cpci2.stage.pName = "main";
    cpci2.layout = impl_->pipelineLayout;
    r = vkCreateComputePipelines(impl_->device, VK_NULL_HANDLE, 1, &cpci2, nullptr, &impl_->pipeline);
    if (r != VK_SUCCESS) return fail("vkCreateComputePipelines failed (" + std::to_string(r) + ")");

    // Optional fused LoD blend pipeline (built by `make shaders` alongside
    // neural_sdf.spv).  Missing shader disables fused blending but not the
    // single-model path.
    {
        const std::string blendPath = siblingSpvPath(resolvedSpv, "lod_blend.spv");
        std::string blendBytes;
        if (readTextFile(blendPath, blendBytes, nullptr) && blendBytes.size() >= 4 && (blendBytes.size() % 4) == 0) {
            VkShaderModuleCreateInfo bsmci{};
            bsmci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            bsmci.codeSize = blendBytes.size();
            bsmci.pCode = reinterpret_cast<const uint32_t*>(blendBytes.data());
            if (vkCreateShaderModule(impl_->device, &bsmci, nullptr, &impl_->blendShader) == VK_SUCCESS) {
                VkComputePipelineCreateInfo bpci{};
                bpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
                bpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                bpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                bpci.stage.module = impl_->blendShader;
                bpci.stage.pName = "main";
                bpci.layout = impl_->pipelineLayout;
                if (vkCreateComputePipelines(impl_->device, VK_NULL_HANDLE, 1, &bpci, nullptr, &impl_->blendPipeline) == VK_SUCCESS) {
                    impl_->blendEnabled = true;
                } else {
                    vkDestroyShaderModule(impl_->device, impl_->blendShader, nullptr);
                    impl_->blendShader = VK_NULL_HANDLE;
                }
            }
        }
    }

    // Optional full renderer pipeline (terrain_render.comp).  Missing shader
    // disables the GPU renderer (callers fall back to CPU) without affecting
    // inference.
    {
        const std::string renderPath = siblingSpvPath(resolvedSpv, "terrain_render.spv");
        std::string renderBytes;
        if (readTextFile(renderPath, renderBytes, nullptr) && renderBytes.size() >= 4 && (renderBytes.size() % 4) == 0) {
            VkShaderModuleCreateInfo rsmci{};
            rsmci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            rsmci.codeSize = renderBytes.size();
            rsmci.pCode = reinterpret_cast<const uint32_t*>(renderBytes.data());
            if (vkCreateShaderModule(impl_->device, &rsmci, nullptr, &impl_->renderShader) == VK_SUCCESS) {
                VkComputePipelineCreateInfo rpci{};
                rpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
                rpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                rpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                rpci.stage.module = impl_->renderShader;
                rpci.stage.pName = "main";
                rpci.layout = impl_->pipelineLayout;
                if (vkCreateComputePipelines(impl_->device, VK_NULL_HANDLE, 1, &rpci, nullptr, &impl_->renderPipeline) == VK_SUCCESS) {
                    impl_->renderEnabled = true;
                } else {
                    vkDestroyShaderModule(impl_->device, impl_->renderShader, nullptr);
                    impl_->renderShader = VK_NULL_HANDLE;
                }
            }
        }
    }

    VkDescriptorPoolSize poolSize{};
    poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSize.descriptorCount = 8;
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &poolSize;
    if (vkCreateDescriptorPool(impl_->device, &dpci, nullptr, &impl_->descriptorPool) != VK_SUCCESS)
        return fail("vkCreateDescriptorPool failed");
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = impl_->descriptorPool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &impl_->descriptorLayout;
    if (vkAllocateDescriptorSets(impl_->device, &dsai, &impl_->descriptorSet) != VK_SUCCESS)
        return fail("vkAllocateDescriptorSets failed");

    if (!impl_->createHostBuffer(impl_->configBuf, 32, error) ||
        !impl_->createHostBuffer(impl_->layersBuf, kMaxLayers * 16, error) ||
        !impl_->createHostBuffer(impl_->weightsBuf, 64 * sizeof(float), error) ||
        !impl_->createHostBuffer(impl_->inputBuf, 256 * 16, error) ||
        !impl_->createHostBuffer(impl_->outputBuf, 256 * sizeof(float), error) ||
        !impl_->createHostBuffer(impl_->configBufB, 32, error) ||
        !impl_->createHostBuffer(impl_->layersBufB, kMaxLayers * 16, error) ||
        !impl_->createHostBuffer(impl_->weightsBufB, 64 * sizeof(float), error)) {
        return false;
    }
    impl_->maxPointsCapacity = 256;
    return true;
#endif
}

void VulkanInference::shutdown() {
#if defined(TSL_HAVE_VULKAN)
    if (impl_) impl_->destroyAll();
#endif
}

bool VulkanInference::initialized() const {
#if defined(TSL_HAVE_VULKAN)
    return impl_ && impl_->device != VK_NULL_HANDLE;
#else
    return false;
#endif
}

bool VulkanInference::supports(const Model& model, std::string* reason) const {
    if (model.isHierarchical()) {
        if (reason) *reason = "hierarchical_neural_mlp models are evaluated on the CPU runtime path (GPU multi-branch evaluation not implemented)";
        return false;
    }
    if (!model.hasNeural()) {
        if (reason) *reason = "model has no neural component";
        return false;
    }
    const NeuralSdf& n = model.neural();
    if (n.encoding() != "fourier" && n.encoding() != "none") {
        if (reason) *reason = "Vulkan path supports Fourier-encoded MLPs only (encoding=" + n.encoding() + ")";
        return false;
    }
    if (activationCode(n.activation()) < 0) {
        if (reason) *reason = "unsupported activation: " + n.activation();
        return false;
    }
    if (n.encodingDim() <= 0 || n.encodingDim() > static_cast<int>(kMaxEncodingDim)) {
        if (reason) *reason = "encoding dimension outside Vulkan shader limits";
        return false;
    }
    if (n.layers().size() > kMaxLayers) {
        if (reason) *reason = "too many MLP layers for the Vulkan shader";
        return false;
    }
    if (n.encoding() == "fourier" && !n.hashResolutions().empty()) {
        if (reason) *reason = "hash grid present";
        return false;
    }
    for (const auto& l : n.layers()) {
        if (l.out <= 0 || l.out > static_cast<int>(kMaxWidth)) {
            if (reason) *reason = "MLP width outside Vulkan shader limits";
            return false;
        }
    }
    return true;
}

bool VulkanInference::evaluate(const Model& model, const Vec3f* pointsLocal, size_t count,
                               std::vector<float>& out, std::string* error) {
    out.assign(count, 0.0f);
    if (!initialized()) {
        if (error) *error = "VulkanInference not initialized";
        return false;
    }
    if (!supports(model, error)) return false;
    if (count == 0) return true;
    if (pointsLocal == nullptr) {
        if (error) *error = "null point buffer with non-zero count";
        return false;
    }
#if !defined(TSL_HAVE_VULKAN)
    if (error) *error = "built without Vulkan";
    return false;
#else
    auto fail = [&](const std::string& msg) {
        if (error) *error = msg;
        return false;
    };
    const NeuralSdf& n = model.neural();
    // Pack config, layer table and weights.
    ShaderConfig cfg{};
    cfg.cfg[0] = static_cast<uint32_t>(n.encodingDim());
    cfg.cfg[1] = static_cast<uint32_t>(n.layers().size());
    cfg.cfg[2] = static_cast<uint32_t>(n.encoding() == "none" ? 0 : n.fourierNumFrequencies());
    cfg.cfg[3] = static_cast<uint32_t>(activationCode(n.activation()));
    cfg.extra[0] = n.residualEnabled() ? n.residualAmplitude() : 0.0f;
    uint32_t flags = 0;
    if (n.encoding() == "none" || n.fourierIncludeInput()) flags |= 1u;
    cfg.extra[1] = static_cast<float>(flags);

    std::vector<float> weights;
    const size_t m = 3u * static_cast<size_t>(n.encoding() == "none" ? 0 : n.fourierNumFrequencies());
    if (m > 0) weights.insert(weights.end(), n.fourierWeight().begin(), n.fourierWeight().end());
    std::vector<uint32_t> layerDesc;  // 4 uints per layer
    for (const auto& l : n.layers()) {
        const uint32_t wOff = static_cast<uint32_t>(weights.size());
        weights.insert(weights.end(), l.W->begin(), l.W->end());
        const uint32_t bOff = static_cast<uint32_t>(weights.size());
        weights.insert(weights.end(), l.b->begin(), l.b->end());
        layerDesc.push_back(static_cast<uint32_t>(l.in));
        layerDesc.push_back(static_cast<uint32_t>(l.out));
        layerDesc.push_back(wOff);
        layerDesc.push_back(bOff);
    }
    if (weights.size() * sizeof(float) > impl_->maxStorageRange ||
        count > impl_->maxStorageRange / 16 || count > impl_->maxStorageRange / sizeof(float) ||
        count > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return fail("model or batch exceeds maxStorageBufferRange on this device");
    }
    if (!impl_->createHostBuffer(impl_->weightsBuf, weights.size() * sizeof(float), error)) return false;
    if (!impl_->createHostBuffer(impl_->layersBuf, std::max<size_t>(kMaxLayers * 16, layerDesc.size() * 4), error)) return false;
    // Reallocate I/O buffers when the batch outgrows capacity (only grow).
    if (count > impl_->maxPointsCapacity) {
        const uint32_t cap = static_cast<uint32_t>(std::max<size_t>(count, impl_->maxPointsCapacity * 2));
        if (!impl_->createHostBuffer(impl_->inputBuf, static_cast<VkDeviceSize>(cap) * 16, error)) return false;
        if (!impl_->createHostBuffer(impl_->outputBuf, static_cast<VkDeviceSize>(cap) * sizeof(float), error)) return false;
        impl_->maxPointsCapacity = cap;
    }
    std::memcpy(impl_->configBuf.mapped, &cfg, sizeof(cfg));
    std::memcpy(impl_->layersBuf.mapped, layerDesc.data(), layerDesc.size() * 4);
    std::memcpy(impl_->weightsBuf.mapped, weights.data(), weights.size() * sizeof(float));
    // Normalize points on the host.
    const Vec3f c = model.center();
    const Vec3f h = model.halfExtent();
    float* inPtr = static_cast<float*>(impl_->inputBuf.mapped);
    for (size_t i = 0; i < count; ++i) {
        inPtr[i * 4 + 0] = (pointsLocal[i].x - c.x) / h.x;
        inPtr[i * 4 + 1] = (pointsLocal[i].y - c.y) / h.y;
        inPtr[i * 4 + 2] = (pointsLocal[i].z - c.z) / h.z;
        inPtr[i * 4 + 3] = 1.0f;
    }
    impl_->updateDescriptors(impl_->weightsBuf, impl_->layersBuf, impl_->weightsBufB, impl_->layersBufB);

    vkResetCommandBuffer(impl_->commandBuffer, 0);
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(impl_->commandBuffer, &cbbi) != VK_SUCCESS) return fail("vkBeginCommandBuffer failed");
    vkCmdBindPipeline(impl_->commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeline);
    vkCmdBindDescriptorSets(impl_->commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipelineLayout,
                            0, 1, &impl_->descriptorSet, 0, nullptr);
    const uint32_t pointCount = static_cast<uint32_t>(count);
    vkCmdPushConstants(impl_->commandBuffer, impl_->pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(pointCount), &pointCount);
    vkCmdDispatch(impl_->commandBuffer, (pointCount + kWorkgroupSize - 1) / kWorkgroupSize, 1, 1);
    // Make storage-buffer writes available to the host read (buffer is
    // host-visible coherent; the barrier still orders shader writes vs. reads).
    VkMemoryBarrier2 mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(impl_->commandBuffer, &dep);
    if (vkEndCommandBuffer(impl_->commandBuffer) != VK_SUCCESS) return fail("vkEndCommandBuffer failed");

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &impl_->commandBuffer;
    const auto t0 = std::chrono::steady_clock::now();
    vkResetFences(impl_->device, 1, &impl_->fence);
    if (vkQueueSubmit(impl_->queue, 1, &si, impl_->fence) != VK_SUCCESS) return fail("vkQueueSubmit failed");
    VkResult wr = vkWaitForFences(impl_->device, 1, &impl_->fence, VK_TRUE, 30ull * 1000ull * 1000ull * 1000ull);
    const auto t1 = std::chrono::steady_clock::now();
    if (wr != VK_SUCCESS) return fail("vkWaitForFences failed/timed out");
    lastDispatchMs_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const float* outPtr = static_cast<const float*>(impl_->outputBuf.mapped);
    std::memcpy(out.data(), outPtr, count * sizeof(float));
    return true;
#endif
}

bool VulkanInference::blendAvailable() const {
#if defined(TSL_HAVE_VULKAN)
    return impl_ && impl_->device != VK_NULL_HANDLE && impl_->blendEnabled;
#else
    return false;
#endif
}

bool VulkanInference::supportsBlended(const Model& fine, const Model& coarse, std::string* reason) const {
    if (!initialized()) {
        if (reason) *reason = "VulkanInference not initialized";
        return false;
    }
#if defined(TSL_HAVE_VULKAN)
    if (!impl_->blendEnabled) {
        if (reason) *reason = "fused LoD blend shader unavailable (run `make shaders`)";
        return false;
    }
#endif
    std::string r;
    if (!supports(fine, &r)) { if (reason) *reason = "fine model unsupported: " + r; return false; }
    if (!supports(coarse, &r)) { if (reason) *reason = "coarse model unsupported: " + r; return false; }
    const Vec3f c1 = fine.center(), c2 = coarse.center();
    const Vec3f h1 = fine.halfExtent(), h2 = coarse.halfExtent();
    for (int a = 0; a < 3; ++a) {
        const float tolC = 1e-5f * std::max(1.0f, std::fabs(c1[a]));
        const float tolH = 1e-5f * std::max(1.0f, std::fabs(h1[a]));
        if (std::fabs(c1[a] - c2[a]) > tolC || std::fabs(h1[a] - h2[a]) > tolH) {
            if (reason) *reason = "fused blend requires identical normalized model bounds/center";
            return false;
        }
    }
    return true;
}

bool VulkanInference::evaluateBlended(const Model& fine, const Model& coarse, const Vec3f* pointsLocal,
                                      const float* blendWeights, size_t count, std::vector<float>& out,
                                      std::string* error) {
    out.assign(count, 0.0f);
    if (!initialized()) {
        if (error) *error = "VulkanInference not initialized";
        return false;
    }
    if (count == 0) return true;
    if (pointsLocal == nullptr || blendWeights == nullptr) {
        if (error) *error = "null point or weight buffer with non-zero count";
        return false;
    }
    if (!supportsBlended(fine, coarse, error)) return false;
#if !defined(TSL_HAVE_VULKAN)
    if (error) *error = "built without Vulkan";
    return false;
#else
    auto fail = [&](const std::string& msg) {
        if (error) *error = msg;
        return false;
    };
    ShaderConfig cfgA{}, cfgB{};
    std::vector<float> weightsA, weightsB;
    std::vector<uint32_t> layersA, layersB;
    packNeuralModel(fine, cfgA, weightsA, layersA);
    packNeuralModel(coarse, cfgB, weightsB, layersB);
    if (weightsA.size() * sizeof(float) > impl_->maxStorageRange ||
        weightsB.size() * sizeof(float) > impl_->maxStorageRange ||
        count > impl_->maxStorageRange / 16 || count > impl_->maxStorageRange / sizeof(float) ||
        count > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return fail("blended model or batch exceeds maxStorageBufferRange on this device");
    }
    if (!impl_->createHostBuffer(impl_->configBuf, sizeof(cfgA), error) ||
        !impl_->createHostBuffer(impl_->layersBuf, std::max<size_t>(kMaxLayers * 16, layersA.size() * 4), error) ||
        !impl_->createHostBuffer(impl_->weightsBuf, weightsA.size() * sizeof(float), error) ||
        !impl_->createHostBuffer(impl_->configBufB, sizeof(cfgB), error) ||
        !impl_->createHostBuffer(impl_->layersBufB, std::max<size_t>(kMaxLayers * 16, layersB.size() * 4), error) ||
        !impl_->createHostBuffer(impl_->weightsBufB, weightsB.size() * sizeof(float), error)) {
        return false;
    }
    if (count > impl_->maxPointsCapacity) {
        const uint32_t cap = static_cast<uint32_t>(std::max<size_t>(count, impl_->maxPointsCapacity * 2));
        if (!impl_->createHostBuffer(impl_->inputBuf, static_cast<VkDeviceSize>(cap) * 16, error)) return false;
        if (!impl_->createHostBuffer(impl_->outputBuf, static_cast<VkDeviceSize>(cap) * sizeof(float), error)) return false;
        impl_->maxPointsCapacity = cap;
    }
    std::memcpy(impl_->configBuf.mapped, &cfgA, sizeof(cfgA));
    std::memcpy(impl_->configBufB.mapped, &cfgB, sizeof(cfgB));
    std::memcpy(impl_->weightsBuf.mapped, weightsA.data(), weightsA.size() * sizeof(float));
    std::memcpy(impl_->weightsBufB.mapped, weightsB.data(), weightsB.size() * sizeof(float));
    std::memcpy(impl_->layersBuf.mapped, layersA.data(), layersA.size() * sizeof(uint32_t));
    std::memcpy(impl_->layersBufB.mapped, layersB.data(), layersB.size() * sizeof(uint32_t));
    const Vec3f c = fine.center();
    const Vec3f h = fine.halfExtent();
    float* inPtr = static_cast<float*>(impl_->inputBuf.mapped);
    std::vector<float> clampedW(count);
    for (size_t i = 0; i < count; ++i) {
        inPtr[i * 4 + 0] = (pointsLocal[i].x - c.x) / h.x;
        inPtr[i * 4 + 1] = (pointsLocal[i].y - c.y) / h.y;
        inPtr[i * 4 + 2] = (pointsLocal[i].z - c.z) / h.z;
        const float w = std::clamp(blendWeights[i], 0.0f, 1.0f);
        clampedW[i] = w;
        inPtr[i * 4 + 3] = w;
    }
    impl_->updateDescriptors(impl_->weightsBuf, impl_->layersBuf, impl_->weightsBufB, impl_->layersBufB);
    vkResetCommandBuffer(impl_->commandBuffer, 0);
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(impl_->commandBuffer, &cbbi) != VK_SUCCESS) return fail("vkBeginCommandBuffer failed");
    vkCmdBindPipeline(impl_->commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->blendPipeline);
    vkCmdBindDescriptorSets(impl_->commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipelineLayout,
                            0, 1, &impl_->descriptorSet, 0, nullptr);
    const uint32_t pointCount = static_cast<uint32_t>(count);
    vkCmdPushConstants(impl_->commandBuffer, impl_->pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(pointCount), &pointCount);
    vkCmdDispatch(impl_->commandBuffer, (pointCount + kWorkgroupSize - 1) / kWorkgroupSize, 1, 1);
    VkMemoryBarrier2 mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(impl_->commandBuffer, &dep);
    if (vkEndCommandBuffer(impl_->commandBuffer) != VK_SUCCESS) return fail("vkEndCommandBuffer failed");
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &impl_->commandBuffer;
    const auto t0 = std::chrono::steady_clock::now();
    vkResetFences(impl_->device, 1, &impl_->fence);
    if (vkQueueSubmit(impl_->queue, 1, &si, impl_->fence) != VK_SUCCESS) return fail("vkQueueSubmit failed");
    VkResult wr = vkWaitForFences(impl_->device, 1, &impl_->fence, VK_TRUE, 30ull * 1000ull * 1000ull * 1000ull);
    const auto t1 = std::chrono::steady_clock::now();
    if (wr != VK_SUCCESS) return fail("vkWaitForFences failed/timed out");
    lastDispatchMs_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const float* outPtr = static_cast<const float*>(impl_->outputBuf.mapped);
    std::memcpy(out.data(), outPtr, count * sizeof(float));
    // Host adds blended symbolic graph bases for hybrid models.
    if (fine.hasGraph() || coarse.hasGraph()) {
        for (size_t i = 0; i < count; ++i) {
            const float w = clampedW[i];
            float base = 0.0f;
            if (fine.hasGraph()) base += (1.0f - w) * fine.graph().eval(pointsLocal[i]);
            if (coarse.hasGraph()) base += w * coarse.graph().eval(pointsLocal[i]);
            out[i] += base;
        }
    }
    return true;
#endif
}

size_t VulkanInference::allocatedRenderBytes() const {
#if defined(TSL_HAVE_VULKAN)
    if (!impl_ || impl_->device == VK_NULL_HANDLE) return 0;
    return static_cast<size_t>(impl_->configBuf.capacity + impl_->weightsBuf.capacity +
                               impl_->layersBuf.capacity + impl_->configBufB.capacity +
                               impl_->weightsBufB.capacity + impl_->layersBufB.capacity +
                               impl_->renderOutBuf.capacity + impl_->renderParamsBuf.capacity);
#else
    return 0;
#endif
}

bool VulkanInference::renderAvailable() const {
#if defined(TSL_HAVE_VULKAN)
    return impl_ && impl_->device != VK_NULL_HANDLE && impl_->renderEnabled;
#else
    return false;
#endif
}

bool VulkanInference::renderImage(const Model& model, const RenderOptions& options,
                                  std::vector<float>& rgba, std::string* error) {
    rgba.clear();
    if (!initialized()) {
        if (error) *error = "VulkanInference not initialized";
        return false;
    }
#if defined(TSL_HAVE_VULKAN)
    if (!impl_->renderEnabled) {
        if (error) *error = "GPU render pipeline unavailable (terrain_render.spv missing or failed to load)";
        return false;
    }
    std::string why;
    if (!supports(model, &why)) {
        if (error) *error = "GPU ray-marching unsupported for model: " + why;
        return false;
    }
    const Model* coarse = options.coarse;
    const bool useSpatialLod = !options.spatialLodWeights.empty();
    if (useSpatialLod) {
        if (options.lodGridX <= 0 || options.lodGridY <= 0 || options.lodGridZ <= 0 ||
            static_cast<size_t>(options.lodGridX) * options.lodGridY * options.lodGridZ !=
                options.spatialLodWeights.size()) {
            if (error) *error = "invalid spatial LoD grid dimensions/weights size";
            return false;
        }
        if (coarse == nullptr) {
            if (error) *error = "spatial LoD grid requires a coarse model";
            return false;
        }
        if (options.lodGridX > 128 || options.lodGridY > 128 || options.lodGridZ > 128) {
            if (error) *error = "spatial LoD grid dimensions exceed 128 limit";
            return false;
        }
    }
    if (coarse != nullptr) {
        if (!coarse->loaded()) { if (error) *error = "coarse model is not loaded"; return false; }
        if (!supports(*coarse, &why)) { if (error) *error = "GPU renderer coarse model unsupported: " + why; return false; }
        const Vec3f c1 = model.center(), c2 = coarse->center();
        const Vec3f h1 = model.halfExtent(), h2 = coarse->halfExtent();
        for (int a = 0; a < 3; ++a) {
            const float tolC = 1e-5f * std::max(1.0f, std::fabs(c1[a]));
            const float tolH = 1e-5f * std::max(1.0f, std::fabs(h1[a]));
            if (std::fabs(c1[a] - c2[a]) > tolC || std::fabs(h1[a] - h2[a]) > tolH) {
                if (error) *error = "GPU renderer requires fine and coarse models to share bounds/center";
                return false;
            }
        }
    }
    const int W = options.width;
    const int H = options.height;
    if (W <= 0 || H <= 0 || W > 16384 || H > 16384) {
        if (error) *error = "invalid render dimensions";
        return false;
    }
    const size_t count = static_cast<size_t>(W) * static_cast<size_t>(H);
    if (count > std::numeric_limits<uint32_t>::max() ||
        count * 16 > impl_->maxStorageRange) {
        if (error) *error = "render output exceeds device storage buffer limits";
        return false;
    }
    // Pack model A and (if present) model B weights/configs.
    ShaderConfig cfgA{}, cfgB{};
    std::vector<float> weightsA, weightsB;
    std::vector<uint32_t> layersA, layersB;
    packNeuralModel(model, cfgA, weightsA, layersA);
    if (coarse != nullptr) {
        packNeuralModel(*coarse, cfgB, weightsB, layersB);
    } else {
        // valid dummy model B; shader never evaluates it when hasCoarse == 0
        cfgB = cfgA; weightsB = weightsA; layersB = layersA;
    }
    if (!impl_->createHostBuffer(impl_->configBuf, sizeof(cfgA), error) ||
        !impl_->createHostBuffer(impl_->configBufB, sizeof(cfgB), error) ||
        !impl_->createHostBuffer(impl_->weightsBuf, std::max<size_t>(weightsA.size(), 1) * sizeof(float), error) ||
        !impl_->createHostBuffer(impl_->weightsBufB, std::max<size_t>(weightsB.size(), 1) * sizeof(float), error) ||
        !impl_->createHostBuffer(impl_->layersBuf, std::max<size_t>(layersA.size(), 4) * sizeof(uint32_t), error) ||
        !impl_->createHostBuffer(impl_->layersBufB, std::max<size_t>(layersB.size(), 4) * sizeof(uint32_t), error)) {
        return false;
    }
    if (count > impl_->renderCapacityPixels) {
        if (!impl_->createHostBuffer(impl_->renderOutBuf, count * 16, error)) return false;
        impl_->renderCapacityPixels = static_cast<uint32_t>(count);
        // descriptor ranges are updated below using the actual output buffer size
    }
    const VkDeviceSize paramsBytes = 224 + (useSpatialLod ? options.spatialLodWeights.size() * sizeof(float) : 0);
    if (!impl_->renderParamsBuf.mapped || impl_->renderParamsBuf.capacity < paramsBytes) {
        if (!impl_->createHostBuffer(impl_->renderParamsBuf, paramsBytes, error)) return false;
    }
    std::memcpy(impl_->configBuf.mapped, &cfgA, sizeof(cfgA));
    std::memcpy(impl_->configBufB.mapped, &cfgB, sizeof(cfgB));
    std::memcpy(impl_->weightsBuf.mapped, weightsA.data(), weightsA.size() * sizeof(float));
    std::memcpy(impl_->weightsBufB.mapped, weightsB.data(), weightsB.size() * sizeof(float));
    std::memcpy(impl_->layersBuf.mapped, layersA.data(), layersA.size() * sizeof(uint32_t));
    std::memcpy(impl_->layersBufB.mapped, layersB.data(), layersB.size() * sizeof(uint32_t));

    // Camera basis matching src/tools/tsl_render.cpp.
    Vec3f fwd = options.target - options.eye;
    float flen = std::sqrt(fwd.x * fwd.x + fwd.y * fwd.y + fwd.z * fwd.z);
    if (!(flen > 1e-9f) || !std::isfinite(flen)) {
        if (error) *error = "invalid camera eye/target";
        return false;
    }
    fwd = fwd * (1.0f / flen);
    Vec3f right = cross(fwd, Vec3f{0.0f, 1.0f, 0.0f});
    float rlen = std::sqrt(right.x * right.x + right.y * right.y + right.z * right.z);
    if (!(rlen > 1e-9f)) { if (error) *error = "camera forward is vertical"; return false; }
    right = right * (1.0f / rlen);
    Vec3f up = cross(right, fwd);
    const float tanHalf = std::tan(options.fovDeg * 3.14159265358979323846f / 360.0f);
    const float az = options.sunAzDeg * 3.14159265358979323846f / 180.0f;
    const float el = options.sunElDeg * 3.14159265358979323846f / 180.0f;
    Vec3f sun{std::cos(el) * std::sin(az), std::sin(el), -std::cos(el) * std::cos(az)};
    sun = normalize(sun);
    const Box3f b = model.bounds();
    const Vec3f center = model.center();
    float distToCenter = std::sqrt((center.x - options.eye.x) * (center.x - options.eye.x) +
                                   (center.y - options.eye.y) * (center.y - options.eye.y) +
                                   (center.z - options.eye.z) * (center.z - options.eye.z));
    float lodNear = options.lodNearDistance > 0.0f ? options.lodNearDistance : 0.55f * distToCenter;
    float lodFar = options.lodFarDistance > 0.0f ? options.lodFarDistance : 1.25f * distToCenter;
    if (lodFar <= lodNear) lodFar = lodNear + 1.0f;

    float params[52];
    std::memset(params, 0, sizeof(params));
    std::memset(impl_->renderParamsBuf.mapped, 0, static_cast<size_t>(paramsBytes));
    auto set4 = [&](int idx, float a, float b_, float c, float d) {
        params[idx * 4 + 0] = a; params[idx * 4 + 1] = b_;
        params[idx * 4 + 2] = c; params[idx * 4 + 3] = d;
    };
    set4(0, options.eye.x, options.eye.y, options.eye.z, static_cast<float>(W));
    set4(1, fwd.x, fwd.y, fwd.z, static_cast<float>(H));
    set4(2, right.x, right.y, right.z, static_cast<float>(W) / static_cast<float>(H));
    set4(3, up.x, up.y, up.z, tanHalf);
    set4(4, b.min.x, b.min.y, b.min.z, options.epsilon);
    set4(5, b.max.x, b.max.y, b.max.z, options.maxDistance);
    set4(6, options.normalEpsMin, options.normalEpsMax, options.footprintScale, options.stepScale);
    set4(7, options.minStep, static_cast<float>(options.maxSteps), options.fogDensity, options.exposure);
    set4(8, sun.x, sun.y, sun.z, options.cloudAmount);
    set4(9, options.sunIntensity, options.vignette, lodNear, lodFar);
    set4(10, coarse ? 1.0f : 0.0f, options.maxStep, 0.0f, 0.0f);
    std::memcpy(impl_->renderParamsBuf.mapped, params, sizeof(params));
    // spatial LoD grid header (4 uints) at byte offset 208, weights at 224
    {
        unsigned char* base = static_cast<unsigned char*>(impl_->renderParamsBuf.mapped);
        uint32_t dims[4] = {0, 0, 0, 0};
        if (useSpatialLod) {
            dims[0] = static_cast<uint32_t>(options.lodGridX);
            dims[1] = static_cast<uint32_t>(options.lodGridY);
            dims[2] = static_cast<uint32_t>(options.lodGridZ);
            dims[3] = 1u;
            std::memcpy(base + 208, dims, sizeof(dims));
            float* wdst = reinterpret_cast<float*>(base + 224);
            for (size_t i = 0; i < options.spatialLodWeights.size(); ++i) {
                float w = options.spatialLodWeights[i];
                wdst[i] = std::isfinite(w) ? std::min(std::max(w, 0.0f), 1.0f) : 1.0f;
            }
        } else {
            std::memcpy(base + 208, dims, sizeof(dims));
        }
    }
    // stats[4] at the end of the header start zeroed (already zeroed above)

    // Update render descriptor set (binding 3 output, 7 params).
    {
        VkDescriptorBufferInfo infos[8]{};
        VkBuffer bufs[8] = {impl_->configBuf.buffer, impl_->weightsBuf.buffer, impl_->layersBuf.buffer,
                            impl_->renderOutBuf.buffer, impl_->configBufB.buffer, impl_->weightsBufB.buffer,
                            impl_->layersBufB.buffer, impl_->renderParamsBuf.buffer};
        VkDeviceSize sizes[8] = {impl_->configBuf.capacity, impl_->weightsBuf.capacity, impl_->layersBuf.capacity,
                                 impl_->renderOutBuf.capacity, impl_->configBufB.capacity, impl_->weightsBufB.capacity,
                                 impl_->layersBufB.capacity, impl_->renderParamsBuf.capacity};
        VkWriteDescriptorSet writes[8]{};
        for (int i = 0; i < 8; ++i) {
            infos[i].buffer = bufs[i]; infos[i].offset = 0; infos[i].range = sizes[i];
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = impl_->descriptorSet;
            writes[i].dstBinding = static_cast<uint32_t>(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(impl_->device, 8, writes, 0, nullptr);
    }
    vkResetCommandBuffer(impl_->commandBuffer, 0);
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(impl_->commandBuffer, &cbbi) != VK_SUCCESS) {
        if (error) *error = "vkBeginCommandBuffer failed";
        return false;
    }
    vkCmdBindPipeline(impl_->commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->renderPipeline);
    vkCmdBindDescriptorSets(impl_->commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipelineLayout,
                            0, 1, &impl_->descriptorSet, 0, nullptr);
    const uint32_t pixelCount = static_cast<uint32_t>(count);
    vkCmdPushConstants(impl_->commandBuffer, impl_->pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(pixelCount), &pixelCount);
    vkCmdDispatch(impl_->commandBuffer, (pixelCount + kWorkgroupSize - 1) / kWorkgroupSize, 1, 1);
    VkMemoryBarrier2 mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1; dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(impl_->commandBuffer, &dep);
    if (vkEndCommandBuffer(impl_->commandBuffer) != VK_SUCCESS) {
        if (error) *error = "vkEndCommandBuffer failed";
        return false;
    }
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1; si.pCommandBuffers = &impl_->commandBuffer;
    const auto t0 = std::chrono::steady_clock::now();
    vkResetFences(impl_->device, 1, &impl_->fence);
    if (vkQueueSubmit(impl_->queue, 1, &si, impl_->fence) != VK_SUCCESS) {
        if (error) *error = "vkQueueSubmit failed";
        return false;
    }
    VkResult wr = vkWaitForFences(impl_->device, 1, &impl_->fence, VK_TRUE, 120ull * 1000ull * 1000ull * 1000ull);
    const auto t1 = std::chrono::steady_clock::now();
    if (wr != VK_SUCCESS) { if (error) *error = "vkWaitForFences failed/timed out"; return false; }
    lastDispatchMs_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rgba.resize(count * 4);
    const float* outPtr = static_cast<const float*>(impl_->renderOutBuf.mapped);
    std::memcpy(rgba.data(), outPtr, count * 4 * sizeof(float));
    lastRenderStats_ = RenderStats{};
    const uint32_t* statsPtr = reinterpret_cast<const uint32_t*>(
        static_cast<const unsigned char*>(impl_->renderParamsBuf.mapped) + 12 * 16);
    lastRenderStats_.pixels = statsPtr[0];
    lastRenderStats_.hits = statsPtr[1];
    lastRenderStats_.primarySteps = statsPtr[2];
    lastRenderStats_.fieldEvaluations = statsPtr[3];
    return true;
#else
    (void)model; (void)options; (void)rgba;
    if (error) *error = "built without Vulkan (TSL_HAVE_VULKAN undefined)";
    return false;
#endif
}

}  // namespace tsl
