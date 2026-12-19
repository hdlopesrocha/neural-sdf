// tsl-inspect: validate a TSLM model file and print its manifest summary.

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

#include "src/core/Json.hpp"
#include "src/core/Version.hpp"
#include "src/runtime/Model.hpp"
#include "src/runtime/ModelFormat.hpp"

using namespace tsl;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: tsl-inspect <model.tslm> [--json] [--raw]\n");
        return 1;
    }
    const std::string path = argv[1];
    bool jsonOut = false, raw = false;
    for (int i = 2; i < argc; ++i) {
        if (std::string(argv[i]) == "--json") jsonOut = true;
        if (std::string(argv[i]) == "--raw") raw = true;
    }
    std::string err;
    if (raw) {
        TslmFile file;
        if (!loadTslmFile(path, file, &err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
        std::printf("%s", file.manifest.dump(2).c_str());
        return 0;
    }
    Model model;
    if (!model.load(path, &err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    const Json& m = model.manifest();
    if (jsonOut) {
        Json j = Json::object();
        j["file"] = path;
        j["valid"] = true;
        j["model_id"] = model.modelId();
        j["kind"] = model.kind();
        j["bounds_min"] = m["bounds_min"];
        j["bounds_max"] = m["bounds_max"];
        j["has_neural"] = model.hasNeural();
        j["has_graph"] = model.hasGraph();
        j["is_hierarchical"] = model.isHierarchical();
        if (model.isHierarchical()) {
            Json act = Json::array();
            for (const auto& a : model.activeHierarchicalBranches()) act.push(a);
            j["active_branches"] = act;
            j["hierarchical_branches"] = static_cast<int>(model.hierarchicalBranchCount());
        }
        j["lipschitz"] = m["lipschitz"];
        j["uncertainty"] = m["uncertainty"];
        j["blocks"] = static_cast<int>(model.file().blocks.size());
        j["lod_levels"] = m["lod_levels"];
        j["validation_metrics"] = m["validation_metrics"];
        std::printf("%s", j.dump(2).c_str());
        return 0;
    }
    std::printf("TSLM model: %s\n", path.c_str());
    std::printf("  model_id : %s\n", model.modelId().c_str());
    std::printf("  kind     : %s\n", model.kind().c_str());
    const Box3f b = model.bounds();
    std::printf("  bounds   : [%.1f, %.1f, %.1f] .. [%.1f, %.1f, %.1f] m\n", b.min.x, b.min.y, b.min.z, b.max.x, b.max.y, b.max.z);
    std::printf("  blocks   : %zu float/tensor blocks\n", model.file().blocks.size());
    if (model.isHierarchical()) {
        std::printf("  branches : %zu (active:", model.hierarchicalBranchCount());
        for (const auto& a : model.activeHierarchicalBranches()) std::printf(" %s", a.c_str());
        std::printf(")\n");
    }
    std::printf("  neural   : %s", model.hasNeural() ? "yes" : "no");
    if (model.hasNeural()) {
        std::printf(" (encoding=%s, dim=%d, layers=%zu, activation=%s, residual=%s%s)",
                    model.neural().encoding().c_str(), model.neural().encodingDim(),
                    model.neural().layers().size(), model.neural().activation().c_str(),
                    model.neural().residualEnabled() ? "on" : "off",
                    model.neural().residualEnabled() ? (", A=" + std::to_string(model.neural().residualAmplitude()) + " m").c_str() : "");
    }
    std::printf("\n");
    std::printf("  graph    : %s", model.hasGraph() ? "yes" : "no");
    if (model.hasGraph()) std::printf(" (%d nodes)", model.graph().nodeCount());
    std::printf("\n");
    std::printf("  lipschitz: %.4f (%s%s)\n", model.lipschitzBound(),
                model.validatedLipschitz() ? "validated analytic bound" : "not validated",
                model.hasLipschitzMetadata() ? ", runtime safety factor 1.001" : "");
    std::printf("  uncertainty: %s (empirical estimates are not guaranteed error bounds)\n",
                m["uncertainty"]["type"].asString("none").c_str());
    const Json& lods = m["lod_levels"];
    std::printf("  lod_levels: %zu\n", lods.isArray() ? lods.size() : 0);
    for (size_t i = 0; i < (lods.isArray() ? lods.size() : 0); ++i) {
        const Json& lj = lods.at(i);
        std::printf("    level %d: %s (file=%s, surface_error_m=%.3f, params=%d)\n",
                    lj["level"].asInt(static_cast<int>(i)), lj["name"].asString().c_str(),
                    lj["file"].asString("").c_str(), lj["surface_error_m"].asFloat(-1.0f),
                    lj["parameter_count"].asInt(0));
    }
    const Json& vm = m["validation_metrics"];
    if (vm.isObject()) {
        std::printf("  validation metrics:\n");
        for (const auto& kv : vm.members()) {
            if (kv.second.isNumber()) std::printf("    %s = %.6g\n", kv.first.c_str(), kv.second.asNumber());
        }
    }
    return 0;
}
