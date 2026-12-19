#include "src/runtime/ConservativeMarch.hpp"

#include <algorithm>
#include <cmath>

namespace tsl {

MarchResult marchRay(const Model& model, const Vec3f& originIn, const Vec3f& directionIn,
                     const MarchSettings& s) {
    MarchResult result;
    const Vec3f dir = normalize(directionIn);
    const Vec3f origin = originIn;
    const bool modelValidated = model.validatedLipschitz();
    const bool useLocalCallback = static_cast<bool>(s.localLipschitz) &&
                                  (modelValidated || s.localLipschitzCertified);
    const bool useCertCell = s.useCertifiedLocalLipschitz && modelValidated && s.cellSize > 0.0f;
    const bool validated = modelValidated || (useLocalCallback && s.localLipschitzCertified && !modelValidated);
    float L = modelValidated ? model.lipschitzBound() : std::max(s.fallbackLipschitz, 1e-3f);
    if (!(L > 0.0f) || !std::isfinite(L)) L = std::max(s.fallbackLipschitz, 1e-3f);
    float stepScale = validated ? std::clamp(s.stepScale, 0.05f, 1.0f)
                                : std::clamp(s.fallbackStepScale, 0.01f, 0.5f);
    if (!validated) result.flags |= kMarchUncertainLipschitz | kMarchEmpiricalOnlyMetadata;
    bool haveCachedCell = false;
    int cachedCell[3] = {0, 0, 0};
    float cachedCellBound = 0.0f;
    const Box3f modelBounds = model.bounds();
    auto certifiedCellBound = [&](const Vec3f& q) -> float {
        if (!useCertCell) return L;
        const float cs = s.cellSize;
        int ci[3];
        for (int a = 0; a < 3; ++a) {
            const double rel = (static_cast<double>(q[a]) - modelBounds.min[a]) / cs;
            ci[a] = static_cast<int>(std::floor(rel));
        }
        if (haveCachedCell && ci[0] == cachedCell[0] && ci[1] == cachedCell[1] && ci[2] == cachedCell[2]) {
            return cachedCellBound > 0.0f ? cachedCellBound : L;
        }
        Box3f cell;
        for (int a = 0; a < 3; ++a) {
            cell.min[a] = static_cast<float>(modelBounds.min[a] + ci[a] * cs);
            cell.max[a] = cell.min[a] + cs;
        }
        const auto info = model.localIntervalLipschitz(cell);
        float b = L;
        if (info.supported && info.bound > 0.0f && std::isfinite(info.bound)) b = std::max(info.bound, 1e-3f);
        for (int a = 0; a < 3; ++a) cachedCell[a] = ci[a];
        haveCachedCell = true;
        cachedCellBound = b;
        return b;
    };
    auto localL = [&](const Vec3f& q) -> float {
        if (useLocalCallback) {
            float lp = s.localLipschitz(q);
            if (std::isfinite(lp) && lp > 0.0f) return std::max(lp, 1e-3f);
            return L;
        }
        if (useCertCell) return certifiedCellBound(q);
        return L;
    };
    auto cellClamp = [&](const Vec3f& q, float step) -> float {
        if (s.cellSize <= 0.0f) return step;
        const Box3f b = model.bounds();
        float best = step;
        const float cs = s.cellSize;
        for (int a = 0; a < 3; ++a) {
            const float dd = dir[a];
            if (std::fabs(dd) < 1e-9f) continue;
            const float rel = (q[a] - b.min[a]) / cs;
            float bound;
            if (dd > 0.0f) bound = (std::floor(rel) + 1.0f) * cs + b.min[a];
            else bound = std::floor(rel) * cs + b.min[a];
            float dt = (bound - q[a]) / dd;
            if (!(dt > 1e-6f)) {
                // on/near boundary moving outward: advance to next boundary
                if (dd > 0.0f) dt = ((std::floor(rel) + 1.0f) * cs + b.min[a] - q[a]) / dd;
                else dt = ((std::floor(rel) - 1.0f) * cs + b.min[a] - q[a]) / dd;
            }
            if (dt > 1e-5f) best = std::min(best, dt);
        }
        return std::max(best, 0.0f);
    };

    // Intersect the ray with the model bounds to get a valid [t0, t1] interval.
    const Box3f b = model.bounds();
    float t0 = 0.0f;
    float t1 = s.maxDistance;
    for (int a = 0; a < 3; ++a) {
        const float o = origin[a];
        const float d = dir[a];
        const float lo = b.min[a];
        const float hi = b.max[a];
        if (std::fabs(d) < 1e-9f) {
            if (o < lo || o > hi) {
                result.flags |= kMarchRayExitedBounds;
                return result;
            }
        } else {
            float ta = (lo - o) / d;
            float tb = (hi - o) / d;
            if (ta > tb) std::swap(ta, tb);
            t0 = std::max(t0, ta);
            t1 = std::min(t1, tb);
        }
    }
    if (t0 > t1) {
        result.flags |= kMarchRayExitedBounds;
        return result;
    }
    float t = t0;
    Vec3f p = origin + dir * t;
    float d = model.eval(p);
    const float eps = std::max(s.epsilon, 1e-4f);
    if (!std::isfinite(d)) {
        result.flags = kMarchInvalidField;
        result.fieldValue = d;
        return result;
    }
    auto verifyAt = [&](float tt, float fval) -> bool {
        if (!s.verifySurface) return false;
        // bracket width covers the surface tolerance for unit-gradient fields
        // (and steeper fields) without claiming verification on a failed check
        const float h = std::max(eps * 1.5f, 1e-3f);
        const float before = model.eval(origin + dir * std::max(tt - h, 0.0f));
        const float after = model.eval(origin + dir * (tt + h));
        if (!std::isfinite(before) || !std::isfinite(after)) return false;
        return (before * after <= 0.0f) || (std::fabs(fval) <= eps * 0.25f);
    };
    if (std::fabs(d) <= eps) {
        result.hit = true;
        result.flags = kMarchHit;
        result.position = p;
        result.t = t;
        result.fieldValue = d;
        if (verifyAt(t, d)) result.flags |= kMarchVerified;
        return result;
    }

    int steps = 0;
    float prevT = t;
    float prevD = d;
    bool switchedFallback = false;
    for (; steps < s.maxSteps && t < t1; ++steps) {
        if (!switchedFallback && validated && s.fallbackAfterSteps >= 0 && steps >= s.fallbackAfterSteps) {
            switchedFallback = true;
            L = std::max(s.fallbackLipschitz, 1e-3f);
            stepScale = std::clamp(s.fallbackStepScale, 0.01f, 0.5f);
            result.flags |= kMarchUncertainLipschitz | kMarchEmpiricalOnlyMetadata | kMarchEmpiricalFallback;
        }
        const float Lnow = switchedFallback ? L : localL(p);
        float step = stepScale * std::fabs(d) / Lnow;
        step = std::min(step, s.maxStep);
        step = std::min(step, t1 - t);
        if (!switchedFallback) step = cellClamp(p, step);
        if (step < 1e-6f) step = std::min(1e-6f, std::max(t1 - t, 0.0f));
        const float nextT = t + step;
        const Vec3f nextP = origin + dir * nextT;
        float nextD = model.eval(nextP);
        if (!std::isfinite(nextD)) {
            result.steps = steps + 1;
            result.flags |= kMarchInvalidField;
            result.fieldValue = nextD;
            return result;
        }
        // crossing detected: recover with bisection
        if ((d > 0.0f && nextD < 0.0f) || (d < 0.0f && nextD > 0.0f)) {
            if (s.bisectOnSignChange) {
                float lo = t, hi = nextT;
                float dlo = d;
                for (int it = 0; it < s.bisectionIterations; ++it) {
                    const float mid = 0.5f * (lo + hi);
                    const float dm = model.eval(origin + dir * mid);
                    if (!std::isfinite(dm)) {
                        result.steps = steps + 1;
                        result.flags |= kMarchInvalidField;
                        return result;
                    }
                    if ((dlo > 0.0f) == (dm > 0.0f)) {
                        lo = mid;
                        dlo = dm;
                    } else {
                        hi = mid;
                    }
                    if (hi - lo <= 1e-5f) break;
                }
                const float th = 0.5f * (lo + hi);
                result.hit = true;
                result.t = th;
                result.position = origin + dir * th;
                result.steps = steps + 1;
                result.fieldValue = model.eval(result.position);
                result.flags |= kMarchHit | kMarchSignChangeRecovered;
                if (s.verifySurface) result.flags |= kMarchVerified;
                return result;
            }
            // else: accept the nearer sample if it is within epsilon
            if (std::fabs(nextD) <= eps) {
                result.hit = true;
                result.t = nextT;
                result.position = nextP;
                result.steps = steps + 1;
                result.fieldValue = nextD;
                result.flags |= kMarchHit;
                if (verifyAt(nextT, nextD)) result.flags |= kMarchVerified;
                return result;
            }
        }
        if (std::fabs(nextD) <= eps) {
            result.hit = true;
            result.t = nextT;
            result.position = nextP;
            result.steps = steps + 1;
            result.fieldValue = nextD;
            result.flags |= kMarchHit;
            if (verifyAt(nextT, nextD)) result.flags |= kMarchVerified;
            return result;
        }
        prevT = t;
        prevD = d;
        t = nextT;
        d = nextD;
        if (nextT >= t1 - 1e-7f) break;
    }
    (void)prevT;
    (void)prevD;
    result.steps = steps;
    if (steps >= s.maxSteps) result.flags |= kMarchBudgetExhausted;
    else result.flags |= kMarchRayExitedBounds;
    return result;
}

Vec3f estimateNormal(const Model& model, const Vec3f& p, const MarchSettings& settings,
                     float pixelFootprintMeters, float* usedEps) {
    const Box3f b = model.bounds();
    const Vec3f ext = b.max - b.min;
    const float scale = std::max({ext.x, ext.y, ext.z, 1e-3f});
    float eps = pixelFootprintMeters > 0.0f
                    ? std::max(0.5f * pixelFootprintMeters, 1e-4f * scale)
                    : 1e-3f * scale;
    eps = std::clamp(eps, std::max(settings.normalEpsilonMin, 1e-5f),
                     std::max(settings.normalEpsilonMax, settings.normalEpsilonMin + 1e-5f));
    if (usedEps) *usedEps = eps;
    const float dx = model.eval(Vec3f{p.x + eps, p.y, p.z}) - model.eval(Vec3f{p.x - eps, p.y, p.z});
    const float dy = model.eval(Vec3f{p.x, p.y + eps, p.z}) - model.eval(Vec3f{p.x, p.y - eps, p.z});
    const float dz = model.eval(Vec3f{p.x, p.y, p.z + eps}) - model.eval(Vec3f{p.x, p.y, p.z - eps});
    Vec3f n{dx, dy, dz};
    const float len = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
    if (!(len > 1e-12f) || !std::isfinite(len)) return Vec3f{0.0f, 1.0f, 0.0f};
    return n * (1.0f / len);
}

}  // namespace tsl
