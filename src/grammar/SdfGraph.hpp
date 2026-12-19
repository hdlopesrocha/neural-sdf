#pragma once

// Native symbolic SDF graph evaluator.  Parses the JSON graph stored in a
// TSLM manifest and evaluates it point by point; the formulas mirror
// python/terrain_learning/grammar/operators.py.  Macro nodes must already be
// expanded (the Python exporter expands macros before writing a model).

#include <string>
#include <vector>

#include "src/core/Json.hpp"
#include "src/core/Math.hpp"

namespace tsl {

class SdfGraph {
public:
    bool load(const Json& graphJson, std::string* error = nullptr);
    bool valid(std::string* error = nullptr) const;

    float eval(const Vec3f& p) const;
    void evalBatch(const Vec3f* points, size_t count, float* out) const;

    int nodeCount() const { return static_cast<int>(nodes_.size()); }
    int root() const { return root_; }
    const Json& json() const { return json_; }

private:
    struct Node {
        int id = 0;
        std::string kind;
        std::string op;
        std::vector<int> inputs;
        Json params;
        std::string feature;
    };

    float evalNode(int id, float x, float y, float z) const;
    float evalPrimitive(const Node& n, float x, float y, float z) const;
    float evalOperator(const Node& n, float x, float y, float z) const;

    std::vector<Node> nodes_;
    int root_ = -1;
    Json json_;
};

}  // namespace tsl
