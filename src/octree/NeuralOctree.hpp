#pragma once

// Neural octree: spatially adaptive node pool whose leaves reference a learned
// SDF representation and store evaluated eight-corner samples for compatibility
// with the existing 8-corner octree lattice.  Layout-compatible with the
// Python .tslo writer (python/terrain_learning/lod/octree.py).

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "src/core/Math.hpp"

namespace tsl {

enum class RepresentationKind : int32_t {
    CornerSdf = 0,
    NeuralRef = 1,
    GraphRef = 2,
    LocalResidual = 3,
    Hybrid = 4,
};

struct NeuralOctreeNode {
    Box3f cube{};
    float corners[8] = {0, 0, 0, 0, 0, 0, 0, 0};  // corner index = x*4 + y*2 + z
    int32_t parent = -1;
    int32_t children[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    int32_t repKind = 0;
    int32_t repRef = 0;
    uint8_t loD = 0;
    uint8_t semantic = 0;
    uint8_t flags = 0;  // bit0 subdivided, bit1 shared representation
    float error = 0.0f;
    float uncertainty = 0.0f;
    float sampleCount = 0.0f;
    float lipschitz = 0.0f;

    bool leaf() const { return children[0] < 0; }
    void computeCorners(const std::function<float(const Vec3f&)>& field);
};

struct OctreeBuildSettings {
    int maxDepth = 5;
    int nodeBudget = 4096;
    float errorThreshold = 2.0f;      // max trilinear deviation at probe points (metres)
    float minLeafSize = 1.0f;
    int loD = 0;
    bool adaptive = true;
    int probeOrder = 2;               // probes per axis inside a node (2 -> 2x2x2 interior)
};

struct DedupStats {
    int candidates = 0;
    int merged = 0;
    int rejectedInteriorMismatch = 0;
    int uniqueRepresentations = 0;
    double maxMergedInteriorDifference = 0.0;
};

class NeuralOctree {
public:
    // Adaptive build from any evaluator.  Leaves are split while the local
    // trilinear error exceeds the threshold, depth < maxDepth, and the node
    // budget allows.
    void buildAdaptive(const std::function<float(const Vec3f&)>& field, const Box3f& domain,
                       const OctreeBuildSettings& settings);

    // Load a .tslo binary produced by the Python builder or save().
    bool load(const std::string& path, std::string* error = nullptr);
    bool save(const std::string& path, std::string* error = nullptr) const;

    // Deduplicate leaf representations using corner agreement + an interior
    // verification signature (interior stencil values, occupancy bits and a
    // simple local topological signature).  Equal corner samples alone never
    // justify sharing.  `field` supplies the interior probe values.
    DedupStats deduplicateRepresentations(const std::function<float(const Vec3f&)>& field,
                                          float cornerTolerance = 1e-4f,
                                          float interiorTolerance = 1e-3f);

    // Space type of a node from its eight corner samples (0 Empty, 1 Surface, 2 Solid).
    static int spaceType(const float corners[8]);

    int nodeCount() const { return static_cast<int>(nodes_.size()); }
    const std::vector<NeuralOctreeNode>& nodes() const { return nodes_; }
    std::vector<NeuralOctreeNode>& nodes() { return nodes_; }
    int root() const { return 0; }
    const Box3f& domain() const { return domain_; }
    const std::string& representation() const { return representation_; }
    void setRepresentation(const std::string& r) { representation_ = r; }
    float lipschitz() const { return lipschitz_; }
    void setLipschitz(float v) { lipschitz_ = v; }

    int leafCount() const;
    int maxDepthReached() const;

private:
    std::vector<NeuralOctreeNode> nodes_;
    Box3f domain_{};
    std::string representation_ = "neural_ref";
    float lipschitz_ = 1.0f;
    // representation blocks (float payloads referenced by repRef)
    std::vector<std::vector<float>> blocks_;
};

}  // namespace tsl
