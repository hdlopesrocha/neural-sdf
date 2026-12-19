#pragma once

// Runtime spatial LoD transition blending and batched per-point LoD
// selection/evaluation.  The blender evaluates a smoothstep overlap band
// between a fine and a coarse TSLM model; the batched runtime selects a LoD
// level per point from importance-adjusted projected error and evaluates
// grouped points on CPU or Vulkan (with CPU fallback for unsupported models).

#include <cstddef>
#include <string>
#include <vector>

#include "src/core/Math.hpp"
#include "src/runtime/Model.hpp"

namespace tsl {

class VulkanInference;
class NeuralOctree;

struct LodBlendSettings {
    int axis = 0;          // 0=x, 1=y, 2=z
    float boundary = 0.0f; // coordinate of the transition band centre
    float band = 1.0f;     // half-width of the blend band (> 0)
};

float spatialBlendWeight(const Vec3f& p, const LodBlendSettings& settings);

class BlendedLodModel {
public:
    BlendedLodModel(const Model& fine, const Model& coarse, const LodBlendSettings& settings)
        : fine_(fine), coarse_(coarse), settings_(settings) {}
    float eval(const Vec3f& p) const;
    void evalBatch(const Vec3f* points, size_t count, float* out) const;
    // Evaluate both models (Vulkan compute where supported, CPU fallback
    // otherwise) and blend per point with the smoothstep band weights.
    bool evalBatchGpu(const Vec3f* points, size_t count, std::vector<float>& out,
                      VulkanInference* vk, std::string* error = nullptr) const;
    Vec3f normal(const Vec3f& p, float eps = 0.05f) const;
    const LodBlendSettings& settings() const { return settings_; }
    bool domainsMatch() const;

private:
    const Model& fine_;
    const Model& coarse_;
    LodBlendSettings settings_;
};

// Uniform 3D spatial LoD grid derived from octree leaf cell sizes/flags
// (0 = fine/detailed leaf, 1 = coarse/large or certified-empty leaf).  The
// GPU renderer uses it to blend fine/coarse SDF models per spatial cell/sample
// instead of only by view distance.
struct SpatialLodGrid {
    int nx = 0;
    int ny = 0;
    int nz = 0;
    std::vector<float> weights;  // x-fastest: ((iz*ny)+iy)*nx + ix
    int leavesConsidered = 0;
    float meanWeight = 0.0f;
    float minWeight = 0.0f;
    float maxWeight = 0.0f;
    bool empty() const { return nx <= 0 || ny <= 0 || nz <= 0 || weights.empty(); }
};

SpatialLodGrid buildSpatialLodGridFromOctree(const NeuralOctree& octree, int nx = 16,
                                             int ny = 16, int nz = 16);

// Pure level selection: surfaceErrorsM ordered finest -> coarsest; importance
// values > 1 tighten the effective target error (finer levels near important
// features), values < 1 relax it.
int selectLodLevel(const std::vector<float>& surfaceErrorsM, float distance,
                   float pixelAngleRadians, float targetPixelError = 1.0f,
                   float featureImportance = 1.0f, float topologyImportance = 1.0f);

class BatchedLodRuntime {
public:
    void addLevel(const Model* model) { models_.push_back(model); }
    size_t levelCount() const { return models_.size(); }
    const std::vector<const Model*>& levels() const { return models_; }
    void setLevelSurfaceErrors(const std::vector<float>& errors) { levelErrorsM_ = errors; }
    const std::vector<float>& levelSurfaceErrors() const;

    int selectLevel(float distance, float pixelAngleRadians, float targetPixelError = 1.0f,
                    float featureImportance = 1.0f, float topologyImportance = 1.0f) const;

    // Evaluate each point with an explicitly provided LoD level index.
    bool evaluateWithLevels(const Vec3f* points, const int* levels, size_t count,
                            std::vector<float>& out, VulkanInference* vk = nullptr,
                            std::string* error = nullptr) const;

    // Select per-point levels from distances/pixel angles/importance arrays
    // (each may be null -> distance 1000, angle 0.001, importance 1) and evaluate.
    bool evaluate(const Vec3f* points, const float* distances, const float* pixelAngles,
                  size_t count, std::vector<float>& out,
                  std::vector<int>* selectedLevels = nullptr,
                  VulkanInference* vk = nullptr, std::string* error = nullptr,
                  float targetPixelError = 1.0f,
                  const float* featureImportance = nullptr,
                  const float* topologyImportance = nullptr) const;

private:
    std::vector<const Model*> models_;
    std::vector<float> levelErrorsM_;
};

}  // namespace tsl
