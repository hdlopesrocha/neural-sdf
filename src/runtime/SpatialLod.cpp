#include "src/runtime/SpatialLod.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "src/vulkan/VulkanInference.hpp"
#include "src/octree/NeuralOctree.hpp"

namespace tsl {


SpatialLodGrid buildSpatialLodGridFromOctree(const NeuralOctree& octree, int nx, int ny, int nz) {
    SpatialLodGrid grid;
    grid.nx = std::min(std::max(nx, 1), 128);
    grid.ny = std::min(std::max(ny, 1), 128);
    grid.nz = std::min(std::max(nz, 1), 128);
    const Box3f domain = octree.domain();
    const Vec3f ext = domain.size();
    if (!(ext.x > 0.0f && ext.y > 0.0f && ext.z > 0.0f)) return grid;
    const float rootSide = std::max(ext.x, std::max(ext.y, ext.z));
    const int maxDepth = std::max(1, octree.maxDepthReached());
    std::vector<const NeuralOctreeNode*> leaves;
    for (const auto& node : octree.nodes()) {
        if (node.leaf()) leaves.push_back(&node);
    }
    grid.leavesConsidered = static_cast<int>(leaves.size());
    grid.weights.assign(static_cast<size_t>(grid.nx) * grid.ny * grid.nz, 1.0f);
    float sum = 0.0f, mn = 1.0f, mx = 0.0f;
    for (int iz = 0; iz < grid.nz; ++iz) {
        for (int iy = 0; iy < grid.ny; ++iy) {
            for (int ix = 0; ix < grid.nx; ++ix) {
                const Vec3f p{domain.min.x + (ix + 0.5f) / grid.nx * ext.x,
                              domain.min.y + (iy + 0.5f) / grid.ny * ext.y,
                              domain.min.z + (iz + 0.5f) / grid.nz * ext.z};
                const NeuralOctreeNode* best = nullptr;
                float bestSide = 1e30f;
                for (const NeuralOctreeNode* nd : leaves) {
                    const Vec3f nmin = nd->cube.min;
                    const Vec3f nmax = nd->cube.max;
                    const float tol = 1e-4f * std::max(1.0f, rootSide);
                    if (p.x >= nmin.x - tol && p.x <= nmax.x + tol &&
                        p.y >= nmin.y - tol && p.y <= nmax.y + tol &&
                        p.z >= nmin.z - tol && p.z <= nmax.z + tol) {
                        const float side = std::max(nd->cube.size().x,
                                                    std::max(nd->cube.size().y, nd->cube.size().z));
                        if (side < bestSide) { bestSide = side; best = nd; }
                    }
                }
                float coarseW = 1.0f;
                if (best != nullptr) {
                    // Finer leaves (smaller cells) map to lower coarse weight.
                    const float ratio = std::min(std::max(bestSide / std::max(rootSide, 1e-6f), 1e-6f), 1.0f);
                    const float level = std::log2(1.0f / ratio);
                    coarseW = 1.0f - std::min(std::max(level / static_cast<float>(maxDepth), 0.0f), 1.0f);
                    if (best->flags & (kOctFlagUncertain | kOctFlagFeature | kOctFlagSurfaceContaining)) {
                        coarseW *= 0.35f;  // preserve detail near uncertain/feature/surface cells
                    }
                    if (best->flags & kOctFlagCertifiedEmpty) coarseW = 1.0f;
                    if (best->uncertainty > 0.5f) coarseW *= 0.5f;
                }
                coarseW = std::min(std::max(coarseW, 0.0f), 1.0f);
                grid.weights[static_cast<size_t>((iz * grid.ny + iy) * grid.nx + ix)] = coarseW;
                sum += coarseW;
                mn = std::min(mn, coarseW);
                mx = std::max(mx, coarseW);
            }
        }
    }
    const float n = static_cast<float>(grid.weights.size());
    grid.meanWeight = n > 0 ? sum / n : 0.0f;
    grid.minWeight = mn;
    grid.maxWeight = mx;
    return grid;
}

float spatialBlendWeight(const Vec3f& p, const LodBlendSettings& s) {
    const int axis = std::min(std::max(s.axis, 0), 2);
    const float band = std::max(s.band, 1e-9f);
    const float coord = (axis == 0) ? p.x : ((axis == 1) ? p.y : p.z);
    float t = (coord - (s.boundary - band)) / (2.0f * band);
    t = std::min(std::max(t, 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

bool BlendedLodModel::domainsMatch() const {
    const Box3f a = fine_.bounds();
    const Box3f b = coarse_.bounds();
    const float scale = std::max(1.0f, std::max(a.size().x, std::max(a.size().y, a.size().z)));
    const float eps = 1e-5f * scale;
    for (int i = 0; i < 3; ++i) {
        if (std::fabs(a.min[i] - b.min[i]) > eps || std::fabs(a.max[i] - b.max[i]) > eps) return false;
    }
    return true;
}

float BlendedLodModel::eval(const Vec3f& p) const {
    const float w = spatialBlendWeight(p, settings_);
    if (w <= 0.0f) return fine_.eval(p);
    if (w >= 1.0f) return coarse_.eval(p);
    return (1.0f - w) * fine_.eval(p) + w * coarse_.eval(p);
}

void BlendedLodModel::evalBatch(const Vec3f* points, size_t count, float* out) const {
    for (size_t i = 0; i < count; ++i) out[i] = eval(points[i]);
}

bool BlendedLodModel::evalBatchGpu(const Vec3f* points, size_t count, std::vector<float>& out,
                                   VulkanInference* vk, std::string* error) const {
    out.assign(count, 0.0f);
    if (count == 0) return true;
    if (!domainsMatch()) {
        if (error) *error = "blended LoD models have different domain bounds";
        return false;
    }
    std::vector<float> blendW(count);
    for (size_t i = 0; i < count; ++i) blendW[i] = spatialBlendWeight(points[i], settings_);
    if (vk != nullptr && vk->initialized() && vk->supportsBlended(fine_, coarse_, nullptr)) {
        if (vk->evaluateBlended(fine_, coarse_, points, blendW.data(), count, out, error)) return true;
        if (error && !error->empty()) return false;
    }
    auto evalModel = [&](const Model& model, std::vector<float>& vals) -> bool {
        vals.resize(count);
        if (vk != nullptr && vk->initialized() && vk->supports(model)) {
            std::vector<float> gvals;
            std::string verr;
            if (!vk->evaluate(model, points, count, gvals, &verr)) return false;
            for (size_t i = 0; i < count; ++i) {
                float v = gvals[i];
                if (model.hasGraph()) v += model.graph().eval(points[i]);
                vals[i] = v;
            }
            return true;
        }
        for (size_t i = 0; i < count; ++i) vals[i] = model.eval(points[i]);
        return true;
    };
    std::vector<float> fv, cv;
    if (!evalModel(fine_, fv) || !evalModel(coarse_, cv)) {
        if (error) *error = "blended LoD model evaluation failed";
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        const float w = spatialBlendWeight(points[i], settings_);
        out[i] = (1.0f - w) * fv[i] + w * cv[i];
    }
    return true;
}

Vec3f BlendedLodModel::normal(const Vec3f& p, float eps) const {
    const float dx = eval(Vec3f{p.x + eps, p.y, p.z}) - eval(Vec3f{p.x - eps, p.y, p.z});
    const float dy = eval(Vec3f{p.x, p.y + eps, p.z}) - eval(Vec3f{p.x, p.y - eps, p.z});
    const float dz = eval(Vec3f{p.x, p.y, p.z + eps}) - eval(Vec3f{p.x, p.y, p.z - eps});
    return normalize(Vec3f{dx, dy, dz});
}

int selectLodLevel(const std::vector<float>& surfaceErrorsM, float distance,
                   float pixelAngleRadians, float targetPixelError, float featureImportance,
                   float topologyImportance) {
    if (surfaceErrorsM.empty()) return 0;
    const float feature = std::max(featureImportance, 1e-6f);
    const float topology = std::max(topologyImportance, 1e-6f);
    const float effectiveTarget = targetPixelError / (feature * topology);
    const float denom = std::max(distance * pixelAngleRadians, 1e-9f);
    int chosen = 0;
    for (size_t i = 0; i < surfaceErrorsM.size(); ++i) {
        const float err = surfaceErrorsM[i];
        if (!std::isfinite(err) || err < 0.0f) continue;
        const float projected = err / denom;
        if (projected <= effectiveTarget) chosen = static_cast<int>(i);
    }
    return chosen;
}

const std::vector<float>& BatchedLodRuntime::levelSurfaceErrors() const {
    if (!levelErrorsM_.empty()) return levelErrorsM_;
    // derive from the first model's manifest lod_levels when available
    static thread_local std::vector<float> cache;
    cache.clear();
    if (!models_.empty() && models_[0] != nullptr) {
        const Json& lv = models_[0]->manifest()["lod_levels"];
        if (lv.isArray()) {
            for (size_t i = 0; i < lv.size(); ++i) {
                float err = lv.at(i)["surface_error_m"].asFloat(-1.0f);
                if (err < 0.0f) err = lv.at(i)["height_rmse_m"].asFloat(-1.0f);
                cache.push_back(err);
            }
        }
        if (cache.empty()) {
            const Json& vm = models_[0]->manifest()["validation_metrics"];
            if (vm.isObject()) {
                float err = vm["height_rmse_m"].asFloat(-1.0f);
                if (err < 0.0f) err = vm["val_weighted_mae_m"].asFloat(-1.0f);
                if (err > 0.0f) cache.push_back(err);
            }
        }
    }
    return cache;
}

int BatchedLodRuntime::selectLevel(float distance, float pixelAngleRadians, float targetPixelError,
                                   float featureImportance, float topologyImportance) const {
    if (models_.empty()) return 0;
    const std::vector<float>& errors = levelSurfaceErrors();
    if (!errors.empty()) {
        const int chosen = selectLodLevel(errors, distance, pixelAngleRadians, targetPixelError,
                                          featureImportance, topologyImportance);
        return std::min(chosen, static_cast<int>(models_.size()) - 1);
    }
    // fall back to first model's selectLoD (manifest-driven) when no errors known
    const int idx = models_[0]->selectLoD(distance, pixelAngleRadians,
                                          targetPixelError / std::max(featureImportance * topologyImportance, 1e-6f));
    return std::min(std::max(idx, 0), static_cast<int>(models_.size()) - 1);
}

bool BatchedLodRuntime::evaluateWithLevels(const Vec3f* points, const int* levels, size_t count,
                                           std::vector<float>& out, VulkanInference* vk,
                                           std::string* error) const {
    out.assign(count, 0.0f);
    if (models_.empty()) {
        if (error) *error = "BatchedLodRuntime has no models";
        return false;
    }
    std::vector<std::vector<size_t>> groups(models_.size());
    for (size_t i = 0; i < count; ++i) {
        const int lv = levels ? levels[i] : 0;
        if (lv < 0 || lv >= static_cast<int>(models_.size())) {
            if (error) *error = "LoD level index out of range";
            return false;
        }
        groups[static_cast<size_t>(lv)].push_back(i);
    }
    for (size_t lv = 0; lv < groups.size(); ++lv) {
        const auto& idxs = groups[lv];
        if (idxs.empty()) continue;
        const Model& model = *models_[lv];
        if (vk != nullptr && vk->initialized() && vk->supports(model)) {
            std::vector<Vec3f> grp(idxs.size());
            for (size_t k = 0; k < idxs.size(); ++k) grp[k] = points[idxs[k]];
            std::vector<float> gvals;
            std::string verr;
            if (!vk->evaluate(model, grp.data(), grp.size(), gvals, &verr)) {
                if (error) *error = "Vulkan LoD evaluation failed: " + verr;
                return false;
            }
            for (size_t k = 0; k < idxs.size(); ++k) {
                float v = gvals[k];
                if (model.hasGraph()) v += model.graph().eval(grp[k]);
                out[idxs[k]] = v;
            }
        } else {
            for (size_t k = 0; k < idxs.size(); ++k) out[idxs[k]] = model.eval(points[idxs[k]]);
        }
    }
    return true;
}

bool BatchedLodRuntime::evaluate(const Vec3f* points, const float* distances,
                                 const float* pixelAngles, size_t count,
                                 std::vector<float>& out, std::vector<int>* selectedLevels,
                                 VulkanInference* vk, std::string* error,
                                 float targetPixelError, const float* featureImportance,
                                 const float* topologyImportance) const {
    if (models_.empty()) {
        if (error) *error = "BatchedLodRuntime has no models";
        return false;
    }
    std::vector<int> levels(count, 0);
    for (size_t i = 0; i < count; ++i) {
        const float d = distances ? distances[i] : 1000.0f;
        const float a = pixelAngles ? pixelAngles[i] : 0.001f;
        const float fi = featureImportance ? featureImportance[i] : 1.0f;
        const float ti = topologyImportance ? topologyImportance[i] : 1.0f;
        levels[i] = selectLevel(d, a, targetPixelError, fi, ti);
    }
    if (selectedLevels) *selectedLevels = levels;
    return evaluateWithLevels(points, levels.data(), count, out, vk, error);
}

}  // namespace tsl
