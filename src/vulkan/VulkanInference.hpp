#pragma once

// Headless Vulkan 1.3 compute inference for Fourier-encoded neural SDF models.
// Unsupported architectures (hash grids, symbolic graphs, oversized layers)
// are rejected explicitly and callers fall back to the CPU path.  The engine's
// existing Vulkan runtime is not required and is not modified.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/runtime/Model.hpp"

namespace tsl {

struct VulkanSelectOptions {
    int deviceIndex = -1;                 // explicit physical device index, -1 = automatic
    std::string nameContains;             // optional device name substring filter (e.g. "llvmpipe")
    bool allowCpuDevices = true;
};

struct VulkanDeviceDetails {
    std::string name;
    std::string driverName;
    std::string apiVersion;
    uint32_t vendorId = 0;
    uint32_t deviceId = 0;
    uint32_t deviceType = 0;
    uint64_t maxStorageBufferRange = 0;
};

class VulkanInference {
public:
    VulkanInference();
    ~VulkanInference();
    VulkanInference(const VulkanInference&) = delete;
    VulkanInference& operator=(const VulkanInference&) = delete;

    // Compile-time/availability probe (does not create a device).
    static bool available(std::string* reason = nullptr);
    static std::vector<VulkanDeviceDetails> listDevices(std::string* error = nullptr);

    bool initialize(const std::string& spvPath, std::string* error = nullptr,
                    const VulkanSelectOptions& options = VulkanSelectOptions{});
    void shutdown();
    bool initialized() const;

    // True when the model can be dispatched on the GPU path (neural component
    // with Fourier/none encoding, no hash grid, within size limits).
    bool supports(const Model& model, std::string* reason = nullptr) const;

    // Evaluates the neural component (for hybrid models the host adds the
    // symbolic base evaluated on the CPU).  Returns false on error.
    bool evaluate(const Model& model, const Vec3f* pointsLocal, size_t count,
                  std::vector<float>& out, std::string* error = nullptr);

    // Fused two-model LoD blend: evaluates both neural components in one
    // compute dispatch and returns (1-w_i)*D_fine(p_i) + w_i*D_coarse(p_i).
    // Hybrid symbolic bases (if any) are blended on the host after readback.
    bool blendAvailable() const;
    bool supportsBlended(const Model& fine, const Model& coarse, std::string* reason = nullptr) const;
    bool evaluateBlended(const Model& fine, const Model& coarse, const Vec3f* pointsLocal,
                         const float* blendWeights, size_t count, std::vector<float>& out,
                         std::string* error = nullptr);

    const VulkanDeviceDetails& device() const { return device_; }
    double lastDispatchMs() const { return lastDispatchMs_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    VulkanDeviceDetails device_;
    double lastDispatchMs_ = 0.0;
};

}  // namespace tsl
