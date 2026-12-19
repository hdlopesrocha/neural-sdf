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

    // Complete GPU ray-marching renderer (terrain_render.comp): camera rays,
    // bounds intersection, neural SDF marching with bisection, optional fused
    // fine/coarse view-distance LoD blend, geometric normals, shadows, AO,
    // materials, sky/clouds, fog and ACES tone mapping all on the GPU.  Writes
    // width*height*4 floats: display-ready RGB (0..1) in rgb and hit distance
    // in alpha (-1 for sky/miss).  Unsupported models fail explicitly so the
    // caller can use the CPU reference renderer.
    struct RenderOptions {
        int width = 320;
        int height = 180;
        Vec3f eye{0.0f, 0.0f, 0.0f};
        Vec3f target{0.0f, 0.0f, 0.0f};
        float fovDeg = 46.0f;
        float sunAzDeg = 240.0f;
        float sunElDeg = 19.0f;
        float fogDensity = 0.00007f;
        float exposure = 0.88f;
        float cloudAmount = 0.55f;
        float sunIntensity = 3.15f;
        float vignette = 0.14f;
        float epsilon = 0.05f;
        float stepScale = 0.85f;
        float minStep = 0.15f;
        float maxStep = 250.0f;
        float maxDistance = 20000.0f;
        int maxSteps = 1400;
        float normalEpsMin = 0.25f;
        float normalEpsMax = 25.0f;
        float footprintScale = 0.75f;
        // Optional coarse partner for view-distance LoD blending.  Both models
        // must share bounds/center (normalized coordinate space).
        const Model* coarse = nullptr;
        float lodNearDistance = 0.0f;  // <=0: derived from camera-to-center distance
        float lodFarDistance = 0.0f;
        // Optional spatial octree-derived LoD weights (0=fine, 1=coarse) on a
        // uniform 3D grid over model bounds; when non-empty they replace the
        // view-distance smoothstep with per-sample spatial blending.
        std::vector<float> spatialLodWeights;
        int lodGridX = 0;
        int lodGridY = 0;
        int lodGridZ = 0;
    };
    bool renderAvailable() const;
    size_t allocatedRenderBytes() const;  // host-visible renderer buffer allocation (bytes)
    bool renderImage(const Model& model, const RenderOptions& options,
                     std::vector<float>& rgba, std::string* error = nullptr);

    const VulkanDeviceDetails& device() const { return device_; }
    double lastDispatchMs() const { return lastDispatchMs_; }
    struct RenderStats {
        uint32_t pixels = 0;
        uint32_t hits = 0;
        uint32_t primarySteps = 0;
        uint32_t fieldEvaluations = 0;  // neural model evaluations (primary marching + shadows/AO/normals)
    };
    RenderStats lastRenderStats() const { return lastRenderStats_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    VulkanDeviceDetails device_;
    double lastDispatchMs_ = 0.0;
    RenderStats lastRenderStats_{};
};

}  // namespace tsl
