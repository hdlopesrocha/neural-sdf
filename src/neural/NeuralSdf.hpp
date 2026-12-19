#pragma once

// Native neural SDF inference: Fourier and/or hash-grid encoding + MLP with
// optional bounded residual output, evaluated in float32 in normalized
// coordinates q = (p - center) / half_extent.  Mirrors
// python/terrain_learning/models/neural_sdf.py and
// export/tslm.py::eval_neural_from_manifest.

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "src/core/Json.hpp"
#include "src/core/Math.hpp"

namespace tsl {

struct TensorBlock {
    std::vector<int> shape;
    std::vector<float> data;
};

struct NeuralLayer {
    int in = 0;
    int out = 0;
    std::string weightBlock;
    std::string biasBlock;
    const std::vector<float>* W = nullptr;  // (in, out) row-major
    const std::vector<float>* b = nullptr;  // (out)
};

class NeuralSdf {
public:
    // Loads the specification from the manifest "neural" object and resolves
    // weight blocks from `blocks` (name -> float tensor).
    bool load(const Json& neural, const std::map<std::string, TensorBlock>& blocks,
              const Vec3f& center, const Vec3f& halfExtent, std::string* error = nullptr);

    float evalNormalized(float qx, float qy, float qz) const;
    float eval(const Vec3f& p) const;
    void evalBatch(const Vec3f* points, size_t count, float* out) const;
    // Evaluate at explicit normalized coordinates (used by Vulkan parity tests).
    void evalNormalizedBatch(const float* q3, size_t count, float* out) const;

    const std::string& encoding() const { return encoding_; }
    const std::string& activation() const { return activation_; }
    bool residualEnabled() const { return residualEnabled_; }
    float residualAmplitude() const { return residualAmplitude_; }
    const std::vector<NeuralLayer>& layers() const { return layers_; }
    int encodingDim() const { return encodingDim_; }

    // Raw layout accessors for the Vulkan backend (weights already point into
    // the block storage owned by the caller; see vulkan inference which copies
    // blocks into its own buffers).
    int fourierNumFrequencies() const { return fourierNumFrequencies_; }
    bool fourierIncludeInput() const { return fourierIncludeInput_; }
    const std::vector<float>& fourierWeight() const { return fourierWeight_; }
    int hashNumLevels() const { return hashNumLevels_; }
    int hashFeaturesPerLevel() const { return hashFeaturesPerLevel_; }
    int hashTableSize() const { return hashTableSize_; }
    const std::vector<float>& hashResolutions() const { return hashResolutions_; }
    const std::vector<float>& hashTable() const { return hashTable_; }

private:
    std::string encoding_ = "fourier";
    int encodingDim_ = 0;
    std::string activation_ = "silu";
    // Fourier
    int fourierNumFrequencies_ = 0;
    bool fourierIncludeInput_ = true;
    std::vector<float> fourierWeight_;  // (3L, 3)
    // Hash grid
    int hashNumLevels_ = 0;
    int hashFeaturesPerLevel_ = 0;
    int hashTableSize_ = 0;
    std::vector<float> hashResolutions_;
    std::vector<float> hashTable_;  // (table_size, features_per_level)
    // MLP
    std::vector<NeuralLayer> layers_;
    bool residualEnabled_ = false;
    float residualAmplitude_ = 0.0f;
    Vec3f center_{};
    Vec3f halfExtent_{1, 1, 1};
    bool loaded_ = false;
};

}  // namespace tsl
