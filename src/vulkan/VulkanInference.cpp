#include "src/vulkan/VulkanInference.hpp"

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
    uint32_t maxPointsCapacity = 0;
    uint64_t maxStorageRange = 0;

    void destroyBuffer(Buffer& b) {
        if (b.mapped && b.memory != VK_NULL_HANDLE) vkUnmapMemory(device, b.memory);
        if (b.buffer != VK_NULL_HANDLE) vkDestroyBuffer(device, b.buffer, nullptr);
        if (b.memory != VK_NULL_HANDLE) vkFreeMemory(device, b.memory, nullptr);
        b = Buffer{};
    }

    bool createHostBuffer(Buffer& b, VkDeviceSize size, std::string* error) {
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
            if (shader != VK_NULL_HANDLE) { vkDestroyShaderModule(device, shader, nullptr); shader = VK_NULL_HANDLE; }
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
            vkDestroyDevice(device, nullptr);
            device = VK_NULL_HANDLE;
        }
        if (instance != VK_NULL_HANDLE) {
            vkDestroyInstance(instance, nullptr);
            instance = VK_NULL_HANDLE;
        }
        physical = VK_NULL_HANDLE;
        queue = VK_NULL_HANDLE;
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
    app.pApplicationName = "terrain-sdf-learning";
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

    // Descriptor set layout: 5 storage buffers (config, weights, layers,
    // input, output).
    VkDescriptorSetLayoutBinding bindings[5]{};
    for (uint32_t i = 0; i < 5; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 5;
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

    VkDescriptorPoolSize poolSize{};
    poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSize.descriptorCount = 5;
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
        !impl_->createHostBuffer(impl_->outputBuf, 256 * sizeof(float), error)) {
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
    struct ShaderConfig {
        uint32_t cfg[4];
        float extra[4];
    };
    static_assert(sizeof(ShaderConfig) == 32, "config block must be 32 bytes");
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
    // Descriptor updates.
    VkDescriptorBufferInfo infos[5]{};
    VkBuffer bufs[5] = {impl_->configBuf.buffer, impl_->weightsBuf.buffer, impl_->layersBuf.buffer,
                        impl_->inputBuf.buffer, impl_->outputBuf.buffer};
    VkDeviceSize sizes[5] = {impl_->configBuf.capacity, impl_->weightsBuf.capacity, impl_->layersBuf.capacity,
                             impl_->inputBuf.capacity, impl_->outputBuf.capacity};
    VkWriteDescriptorSet writes[5]{};
    for (int i = 0; i < 5; ++i) {
        infos[i].buffer = bufs[i];
        infos[i].offset = 0;
        infos[i].range = sizes[i];
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = impl_->descriptorSet;
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(impl_->device, 5, writes, 0, nullptr);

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

}  // namespace tsl
