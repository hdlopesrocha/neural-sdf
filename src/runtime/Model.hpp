#pragma once

// Model facade over a validated TSLM file: neural SDF, symbolic SDF graph or
// hybrid (graph base + bounded neural residual).  All evaluation is in local
// metric coordinates; CPU inference is the correctness reference for the
// Vulkan backend.

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "src/core/Json.hpp"
#include "src/core/Math.hpp"
#include "src/grammar/SdfGraph.hpp"
#include "src/neural/NeuralSdf.hpp"
#include "src/runtime/ModelFormat.hpp"

namespace tsl {

class Model {
public:
    bool load(const std::string& path, std::string* error = nullptr);
    bool loaded() const { return loaded_; }

    const Json& manifest() const { return file_.manifest; }
    const std::string& path() const { return path_; }
    const std::string& kind() const { return kind_; }
    const std::string& modelId() const { return modelId_; }
    const TslmFile& file() const { return file_; }
    const std::map<std::string, TensorBlock>& tensorBlocks() const { return blocks_; }

    Box3f bounds() const { return bounds_; }
    Vec3f center() const { return center_; }
    Vec3f halfExtent() const { return halfExtent_; }

    float eval(const Vec3f& p) const;
    void evalBatch(const Vec3f* points, size_t count, float* out) const;
    Vec3f normal(const Vec3f& p, float eps = 0.05f) const;

    bool hasNeural() const { return hasNeural_; }
    bool hasGraph() const { return hasGraph_; }
    bool isHierarchical() const { return hierarchical_; }
    const std::vector<std::string>& activeHierarchicalBranches() const { return hierarchicalActive_; }
    size_t hierarchicalBranchCount() const { return hierarchicalBranches_.size(); }
    const NeuralSdf& neural() const { return neural_; }
    const SdfGraph& graph() const { return graph_; }

    // Lipschitz metadata: validated bound (analytic) vs absent/empirical.
    bool hasLipschitzMetadata() const { return hasLipschitz_; }
    bool validatedLipschitz() const { return lipschitzGuaranteed_; }
    float lipschitzBound() const { return lipschitzValue_; }
    float empiricalUncertainty() const { return uncertaintyValue_; }
    struct LocalLipschitzInfo {
        bool supported = false;
        float bound = 0.0f;
        float intervalBound = 0.0f;
        float globalBound = 0.0f;
        float gradAbsMax[3] = {0.0f, 0.0f, 0.0f};
        std::string reason;
    };
    // Certified local interval-arithmetic Lipschitz bound over a physical box
    // (Fourier/plain single neural models; hash/hierarchical/graph unsupported).
    LocalLipschitzInfo localIntervalLipschitz(const Box3f& box) const;
    const Json& uncertaintyMetadata() const { return file_.manifest["uncertainty"]; }

    // Explicit mathematical field classification and distance-validity metadata.
    // Separate from the Lipschitz upper bound: a Lipschitz bound does not prove
    // that a field is an exact Euclidean SDF.
    const std::string& fieldClass() const { return fieldClass_; }
    bool isExactSdf() const { return isExactSdf_; }
    const Json& distanceValidity() const { return distanceValidity_; }

    // Returns the LoD level index to use at a camera distance with the given
    // pixel angular size (radians) and target projected error (pixels).
    // Falls back to level 0 when no LoD metadata is present.
    int selectLoD(float distance, float pixelAngleRadians, float targetPixelError = 1.0f) const;

    struct LodSelectionContext {
        float distance = 1000.0f;
        float pixelAngleRadians = 0.001f;
        float targetPixelError = 1.0f;
        float featureImportance = 1.0f;     // >1 demands finer detail near important features
        float topologyImportance = 1.0f;    // >1 demands finer detail for topology preservation
        float geometricImportance = 1.0f;   // >1 tightens geometric error target
        bool viewDependent = true;          // false: select spatially by error in metres
    };
    int selectLoD(const LodSelectionContext& context) const;

private:
    TslmFile file_;
    std::map<std::string, TensorBlock> blocks_;
    std::string path_;
    std::string kind_;
    std::string modelId_;
    NeuralSdf neural_;
    SdfGraph graph_;
    struct HierarchicalBranch {
        std::string name;
        std::map<std::string, TensorBlock> blocks;
        NeuralSdf neural;
        bool active = true;
    };
    std::vector<HierarchicalBranch> hierarchicalBranches_;
    std::vector<std::string> hierarchicalActive_;
    bool hierarchical_ = false;
    bool hasNeural_ = false;
    bool hasGraph_ = false;
    bool loaded_ = false;
    Box3f bounds_{};
    Vec3f center_{};
    Vec3f halfExtent_{1, 1, 1};
    bool hasLipschitz_ = false;
    bool lipschitzGuaranteed_ = false;
    float lipschitzValue_ = 1.0f;
    float uncertaintyValue_ = 0.0f;  // NaN when absent
    std::string fieldClass_ = "UNKNOWN_DISTANCE_FIELD";
    bool isExactSdf_ = false;
    Json distanceValidity_{};
};

}  // namespace tsl
