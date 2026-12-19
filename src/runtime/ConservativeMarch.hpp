#pragma once

// Error-aware conservative ray marching over a learned SDF model.
//
// Step rule: t += min(maxStep, stepScale * |D(p)| / L), where L is the
// validated Lipschitz bound from the model manifest (`lipschitz.value` with
// `guaranteed == true`).  When no validated bound exists the marcher uses a
// conservative fallback Lipschitz value and a reduced step scale; empirical
// uncertainty metadata never justifies a larger step.  Every march tracks
// sign changes of the field and, on a crossing, bisects the interval to
// recover the surface (flag SIGN_CHANGE_RECOVERED), so a violated bound does
// not silently miss the intersection.  A hit is accepted only when
// |D(p)| <= epsilon.  kMarchVerified is set only when a hit was actually
// verified by a local sign-bracket check (or recovered by bisection of a
// bracketed sign change); it is never set when verifySurface == false unless
// bisection recovery itself supplies the bracket.  Non-finite field values set
// kMarchInvalidField and never produce a hit.

#include <cstdint>
#include <functional>

#include "src/core/Math.hpp"
#include "src/runtime/Model.hpp"

namespace tsl {

enum MarchFlags : uint32_t {
    kMarchHit = 1u << 0,
    kMarchVerified = 1u << 1,
    kMarchSignChangeRecovered = 1u << 2,
    kMarchBudgetExhausted = 1u << 3,
    kMarchUncertainLipschitz = 1u << 4,
    kMarchEmpiricalOnlyMetadata = 1u << 5,
    kMarchRayExitedBounds = 1u << 6,
    kMarchInvalidField = 1u << 7,   // NaN/Inf field value; no geometric claim
    kMarchEmpiricalFallback = 1u << 8, // validated stepping switched to empirical fallback (uncertain)
};

struct MarchSettings {
    int maxSteps = 512;
    float epsilon = 0.05f;          // surface tolerance in metres
    float maxDistance = 20000.0f;
    float stepScale = 0.8f;         // <= 1 for the validated bound
    float maxStep = 250.0f;         // absolute step cap (metres)
    float fallbackLipschitz = 8.0f; // used only when no validated bound exists
    float fallbackStepScale = 0.25f;
    float signChangeTolerance = 1e-4f;
    int bisectionIterations = 28;
    bool verifySurface = true;
    bool bisectOnSignChange = true;
    // Optional practical fallback: after this many steps without a hit, switch
    // from the validated (possibly very loose) Lipschitz step to the empirical
    // fallback Lipschitz/step scale and mark the result uncertain.  Disabled by
    // default so conservative results stay certified unless explicitly opted in.
    int fallbackAfterSteps = -1;
    // Optional certified local/per-cell Lipschitz bound L_local(p).  Used only
    // when the model has a validated bound or localLipschitzCertified is true;
    // it is still an upper bound over the spatial interval of the step.
    std::function<float(const Vec3f&)> localLipschitz;
    bool localLipschitzCertified = false;
    // If > 0, the step is clamped to the boundary of the uniform grid cell
    // containing p (cell traversal; avoids crossing into an uncertified cell).
    float cellSize = 0.0f;
    // When true (with cellSize > 0 on a validated neural model), each cell's
    // Lipschitz bound is computed automatically with the certified interval
    // arithmetic local bound (Model::localIntervalLipschitz), falling back to
    // the global validated bound if unsupported.  Step is clamped to the cell.
    bool useCertifiedLocalLipschitz = false;
    float normalEpsilonMin = 0.01f;
    float normalEpsilonMax = 25.0f;
};

struct MarchResult {
    bool hit = false;
    Vec3f position{};
    float t = 0.0f;
    int steps = 0;
    uint32_t flags = 0;
    float fieldValue = 0.0f;
};

MarchResult marchRay(const Model& model, const Vec3f& origin, const Vec3f& direction,
                     const MarchSettings& settings = MarchSettings{});

// Adaptive central-difference geometric normal.  The finite-difference step
// accounts for pixel footprint and model scale (clamped to configured bounds),
// avoiding a single fixed epsilon across all geographical scales.  Returns a
// unit vector; usedEps reports the chosen epsilon.  Not for material bump.
Vec3f estimateNormal(const Model& model, const Vec3f& p, const MarchSettings& settings,
                     float pixelFootprintMeters = 0.0f, float* usedEps = nullptr);

}  // namespace tsl
