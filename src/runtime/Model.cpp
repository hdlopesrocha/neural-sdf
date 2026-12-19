#include "src/runtime/Model.hpp"

#include <cmath>
#include <cstring>
#include <limits>

#include "src/neural/IntervalLipschitz.hpp"

namespace tsl {

bool Model::load(const std::string& path, std::string* error) {
    loaded_ = false;
    hasNeural_ = hasGraph_ = false;
    hierarchical_ = false;
    hierarchicalBranches_.clear();
    hierarchicalActive_.clear();
    path_ = path;
    if (!loadTslmFile(path, file_, error)) return false;
    const Json& m = file_.manifest;
    kind_ = m["kind"].asString();
    modelId_ = m["model_id"].asString();
    if (kind_.empty()) {
        if (error) *error = "manifest.kind missing";
        return false;
    }
    if (kind_ != "neural_mlp" && kind_ != "symbolic_graph" && kind_ != "hybrid" &&
        kind_ != "hierarchical_neural_mlp" && kind_ != "heteroscedastic_neural_mlp") {
        if (error) *error = "unsupported model kind in native runtime: " + kind_;
        return false;
    }
    for (int i = 0; i < 3; ++i) {
        bounds_.min[i] = m["bounds_min"].at(i).asFloat();
        bounds_.max[i] = m["bounds_max"].at(i).asFloat();
        if (!(bounds_.max[i] > bounds_.min[i]) || !std::isfinite(bounds_.min[i]) || !std::isfinite(bounds_.max[i])) {
            if (error) *error = "invalid model bounds";
            return false;
        }
    }
    center_ = m["center"].isArray() ? Vec3f(m["center"].at(0).asFloat(), m["center"].at(1).asFloat(), m["center"].at(2).asFloat())
                                    : bounds_.center();
    halfExtent_ = m["half_extent"].isArray()
                      ? Vec3f(m["half_extent"].at(0).asFloat(), m["half_extent"].at(1).asFloat(), m["half_extent"].at(2).asFloat())
                      : bounds_.size() * 0.5f;

    // Decode every float32 block once; NeuralSdf keeps pointers into these.
    blocks_.clear();
    for (const auto& kv : file_.blocks) {
        if (kv.second.dtype != "float32") continue;
        TensorBlock tb;
        tb.shape = kv.second.shape;
        tb.data.resize(kv.second.bytes.size() / sizeof(float));
        if (!tb.data.empty()) std::memcpy(tb.data.data(), kv.second.bytes.data(), kv.second.bytes.size());
        blocks_[kv.first] = std::move(tb);
    }
    if (kind_ == "neural_mlp" || kind_ == "hybrid" || kind_ == "heteroscedastic_neural_mlp") {
        // heteroscedastic models share the same mean-field neural manifest; the
        // auxiliary variance head blocks are ignored by the SDF runtime.
        if (!neural_.load(m["neural"], blocks_, center_, halfExtent_, error)) return false;
        hasNeural_ = true;
    }
    if (kind_ == "hierarchical_neural_mlp") {
        hierarchical_ = true;
        const Json& branches = m["branches"];
        if (!branches.isObject()) {
            if (error) *error = "hierarchical model manifest missing branches object";
            return false;
        }
        std::vector<std::string> active;
        const Json& act = m["active_branches"];
        if (act.isArray()) {
            for (size_t i = 0; i < act.size(); ++i) active.push_back(act.at(i).asString());
        }
        hierarchicalBranches_.reserve(3);
        for (const char* nm : {"global", "medium", "fine"}) {
            const std::string name(nm);
            const Json& bj = branches[name];
            if (!bj.isObject()) continue;
            const Json& nspec = bj["neural"];
            if (!nspec.isObject()) {
                if (error) *error = "hierarchical branch '" + name + "' missing neural spec";
                return false;
            }
            HierarchicalBranch hb;
            hb.name = name;
            const std::string prefix = name + ".";
            for (const auto& kv : blocks_) {
                if (kv.first.rfind(prefix, 0) == 0) {
                    hb.blocks.emplace(kv.first.substr(prefix.size()), kv.second);
                }
            }
            hierarchicalBranches_.push_back(std::move(hb));
            HierarchicalBranch& cur = hierarchicalBranches_.back();
            // Load after the branch is in its stable reserved slot so
            // NeuralSdf's pointers into cur.blocks remain valid.
            if (!cur.neural.load(nspec, cur.blocks, center_, halfExtent_, error)) {
                if (error) *error = "hierarchical branch '" + name + "': " + *error;
                return false;
            }
            // Determine active status (defaults to active when list absent)
            cur.active = active.empty();
            if (!active.empty()) {
                for (const auto& a : active) if (a == name) { cur.active = true; break; }
            }
            if (cur.active) hierarchicalActive_.push_back(name);
        }
        if (hierarchicalBranches_.empty() || hierarchicalActive_.empty()) {
            if (error) *error = "hierarchical model has no active branches";
            return false;
        }
    }
    if (kind_ == "symbolic_graph" || kind_ == "hybrid") {
        if (!graph_.load(m["graph"], error)) return false;
        hasGraph_ = true;
    }
    const Json& lip = m["lipschitz"];
    hasLipschitz_ = false;
    lipschitzGuaranteed_ = false;
    lipschitzValue_ = 1.0f;
    if (lip.isObject()) {
        lipschitzValue_ = lip["value"].asFloat(1.0f);
        const std::string type = lip["type"].asString();
        lipschitzGuaranteed_ = lip["guaranteed"].asBool(false);
        if (lipschitzGuaranteed_ && lipschitzValue_ > 0.0f && std::isfinite(lipschitzValue_)) {
            hasLipschitz_ = true;
            // float32 rounding safety factor applied by the runtime
            lipschitzValue_ *= 1.001f;
        }
    }
    uncertaintyValue_ = std::numeric_limits<float>::quiet_NaN();
    const Json& unc = m["uncertainty"];
    if (unc.isObject() && unc["value"].isNumber()) {
        uncertaintyValue_ = unc["value"].asFloat();
    }
    fieldClass_ = "UNKNOWN_DISTANCE_FIELD";
    isExactSdf_ = false;
    distanceValidity_ = Json::object();
    const Json& fcls = m["field_classification"];
    if (fcls.isObject()) {
        const std::string fc = fcls["dominant_field_class"].asString("");
        if (!fc.empty()) fieldClass_ = fc;
        if (fcls["is_exact_sdf"].isBool()) isExactSdf_ = fcls["is_exact_sdf"].asBool(false);
    }
    const Json& dv = m["distance_validity"];
    if (dv.isObject()) {
        distanceValidity_ = dv;
        if (!fcls.isObject()) {
            const std::string fc = dv["field_class"].asString("");
            if (!fc.empty()) fieldClass_ = fc;
            if (dv["is_exact_sdf"].isBool()) isExactSdf_ = dv["is_exact_sdf"].asBool(false);
        }
    }
    loaded_ = true;
    return true;
}

Model::LocalLipschitzInfo Model::localIntervalLipschitz(const Box3f& box) const {
    LocalLipschitzInfo info;
    if (!loaded_) { info.reason = "model not loaded"; return info; }
    if (hierarchical_) { info.reason = "hierarchical multi-branch interval bound not implemented"; return info; }
    if (kind_ != "neural_mlp" && kind_ != "heteroscedastic_neural_mlp") {
        info.reason = "interval local Lipschitz supports single neural models only";
        return info;
    }
    if (!hasNeural_) { info.reason = "model has no neural mean field"; return info; }
    IntervalLipschitzResult r = localIntervalLipschitzBound(neural_, center_, halfExtent_, box);
    info.supported = r.supported;
    info.reason = r.reason;
    info.intervalBound = static_cast<float>(r.bound);
    info.globalBound = validatedLipschitz() ? lipschitzBound() : 0.0f;
    for (int a = 0; a < 3; ++a) info.gradAbsMax[a] = static_cast<float>(r.gradAbsMax[a]);
    if (r.supported) {
        float b = static_cast<float>(r.bound);
        if (info.globalBound > 0.0f) b = std::min(b, info.globalBound);
        info.bound = b;
    }
    return info;
}

float Model::eval(const Vec3f& p) const {
    float v = 0.0f;
    if (hasGraph_) v += graph_.eval(p);
    if (hasNeural_) v += neural_.eval(p);
    if (hierarchical_) {
        for (const auto& br : hierarchicalBranches_) {
            if (br.active) v += br.neural.eval(p);
        }
    }
    return v;
}

void Model::evalBatch(const Vec3f* points, size_t count, float* out) const {
    for (size_t i = 0; i < count; ++i) out[i] = eval(points[i]);
}

Vec3f Model::normal(const Vec3f& p, float eps) const {
    const float dx = eval(Vec3f{p.x + eps, p.y, p.z}) - eval(Vec3f{p.x - eps, p.y, p.z});
    const float dy = eval(Vec3f{p.x, p.y + eps, p.z}) - eval(Vec3f{p.x, p.y - eps, p.z});
    const float dz = eval(Vec3f{p.x, p.y, p.z + eps}) - eval(Vec3f{p.x, p.y, p.z - eps});
    return normalize(Vec3f{dx, dy, dz});
}

int Model::selectLoD(float distance, float pixelAngleRadians, float targetPixelError) const {
    LodSelectionContext ctx;
    ctx.distance = distance;
    ctx.pixelAngleRadians = pixelAngleRadians;
    ctx.targetPixelError = targetPixelError;
    return selectLoD(ctx);
}

int Model::selectLoD(const LodSelectionContext& context) const {
    const Json& levels = file_.manifest["lod_levels"];
    if (!levels.isArray() || levels.size() == 0) return 0;
    const float fi = std::max(context.featureImportance, 1e-6f);
    const float ti = std::max(context.topologyImportance, 1e-6f);
    const float gi = std::max(context.geometricImportance, 1e-6f);
    const float target = std::max(context.targetPixelError, 1e-9f) / (fi * ti * gi);
    const float denom = context.viewDependent
                            ? std::max(context.distance * std::max(context.pixelAngleRadians, 1e-9f), 1e-9f)
                            : 1.0f;
    int chosen = 0;
    for (size_t i = 0; i < levels.size(); ++i) {
        const Json& lj = levels.at(i);
        const float err = lj["surface_error_m"].asFloat(-1.0f);
        if (err < 0.0f) continue;
        const float projected = err / denom;
        const int level = lj["level"].asInt(static_cast<int>(i));
        if (projected <= target) chosen = std::max(chosen, level);
    }
    return chosen;
}

}  // namespace tsl
