#include "src/runtime/ConservativeMarch.hpp"

#include <algorithm>
#include <cmath>

namespace tsl {

MarchResult marchRay(const Model& model, const Vec3f& originIn, const Vec3f& directionIn,
                     const MarchSettings& s) {
    MarchResult result;
    const Vec3f dir = normalize(directionIn);
    const Vec3f origin = originIn;
    const bool validated = model.validatedLipschitz();
    float L = validated ? model.lipschitzBound() : std::max(s.fallbackLipschitz, 1e-3f);
    if (!(L > 0.0f) || !std::isfinite(L)) L = std::max(s.fallbackLipschitz, 1e-3f);
    float stepScale = validated ? std::clamp(s.stepScale, 0.05f, 1.0f)
                                : std::clamp(s.fallbackStepScale, 0.01f, 0.5f);
    if (!validated) result.flags |= kMarchUncertainLipschitz | kMarchEmpiricalOnlyMetadata;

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
        float step = stepScale * std::fabs(d) / L;
        step = std::min(step, s.maxStep);
        step = std::min(step, t1 - t);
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

}  // namespace tsl
