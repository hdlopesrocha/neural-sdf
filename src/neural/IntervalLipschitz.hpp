#pragma once

// Certified local Lipschitz upper bounds for Fourier/plain MLP neural SDFs
// using interval arithmetic over an axis-aligned physical box.  Mirrors the
// Python implementation in training/interval_lipschitz.py.

#include <string>

#include "src/core/Math.hpp"
#include "src/neural/NeuralSdf.hpp"

namespace tsl {

struct IntervalLipschitzResult {
    bool supported = false;
    double bound = 0.0;          // interval-derived certified upper bound on ||grad_p D||
    double globalBound = 0.0;    // optional global analytic bound supplied by caller (0 = unknown)
    double gradAbsMax[3] = {0.0, 0.0, 0.0};
    std::string reason;
};

// Supports NeuralSdf encodings "fourier" and "none" (hash grids unsupported).
IntervalLipschitzResult localIntervalLipschitzBound(const NeuralSdf& neural, const Vec3f& center,
                                                    const Vec3f& halfExtent, const Box3f& box);

}  // namespace tsl
