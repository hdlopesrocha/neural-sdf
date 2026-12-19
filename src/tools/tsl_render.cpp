// tsl-render: software landscape renderer that ray-marches a learned TSLM SDF.
//
// Every pixel ray is marched directly through the model's signed distance
// field (Model::eval) using step size proportional to |D| (sphere tracing)
// with sign-change bisection recovery.  Surface normals are SDF gradients,
// sun shadows are SDF sphere-traced toward the sun, ambient occlusion samples
// the SDF along the normal, and the landscape is shaded with procedural sky,
// clouds, materials, aerial perspective and filmic tone mapping.
//
// No dataset or height grid is read: geometry comes exclusively from the
// learned SDF stored in the .tslm file.  Output is binary PPM (P6).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "src/core/Math.hpp"
#include "src/runtime/Model.hpp"
#include "src/runtime/SpatialLod.hpp"
#include "src/octree/NeuralOctree.hpp"
#include "src/vulkan/VulkanInference.hpp"

using namespace tsl;

namespace {

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

struct Options {
    std::string model;
    std::string coarseModel;  // optional coarse LoD partner for GPU view-distance blend
    std::string out = "landscape.ppm";
    std::string backend = "cpu";  // cpu | vulkan | auto (auto tries Vulkan, explicit CPU fallback)
    bool requireGpu = false;
    int benchFrames = 0;
    std::string benchJson;
    float lodNear = 0.0f;
    float lodFar = 0.0f;
    std::string lodOctree;
    int lodGridSize = 16;
    int width = 1280;
    int height = 720;
    int ss = 1;             // supersampling factor per axis
    int threads = 0;        // 0 = hardware concurrency
    int maxSteps = 420;     // max sphere-tracing steps per primary ray
    float stepScale = 0.85f;
    float minStep = 0.15f;
    float fov = 46.0f;
    bool hasEye = false;
    bool hasTarget = false;
    Vec3f eye{0, 0, 0};
    Vec3f target{0, 0, 0};
    float eyeX = 0, eyeZ = 0, eyeClearance = 180;
    bool hasEyeXZ = false;
    float sunAz = 240.0f;   // compass degrees clockwise from north (-z)
    float sunEl = 19.0f;
    float fogDensity = 0.00007f;
    float exposure = 0.88f;
    float cloudAmount = 0.55f;
    float vignette = 0.14f;
    float normalEps = 2.5f;  // legacy fallback / fixed mode
    float normalEpsMin = 0.25f;
    float normalEpsMax = 25.0f;
    float footprintScale = 0.75f;
    float bumpStrength = 0.12f;  // subtle material micro-shading only; geometry uses SDF normals
    bool adaptiveNormal = true;
    bool verbose = true;
};

std::string argValue(int argc, char** argv, const std::string& name, const std::string& fallback = "") {
    for (int i = 1; i + 1 < argc; ++i)
        if (argv[i] == name) return argv[i + 1];
    return fallback;
}

bool hasFlag(int argc, char** argv, const std::string& name) {
    for (int i = 1; i < argc; ++i)
        if (argv[i] == name) return true;
    return false;
}

bool parseVec3(const std::string& s, Vec3f& out) {
    float v[3] = {0, 0, 0};
    if (std::sscanf(s.c_str(), "%f,%f,%f", &v[0], &v[1], &v[2]) != 3) return false;
    out = Vec3f{v[0], v[1], v[2]};
    return true;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

inline float clamp01(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }
inline float smoothstep(float e0, float e1, float x) {
    float t = clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}
inline Vec3f mix3(const Vec3f& a, const Vec3f& b, float t) { return a + (b - a) * t; }
inline Vec3f mul3(const Vec3f& a, const Vec3f& b) { return Vec3f{a.x * b.x, a.y * b.y, a.z * b.z}; }

inline float hash2(int x, int z) {
    uint32_t h = static_cast<uint32_t>(x) * 374761393u + static_cast<uint32_t>(z) * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= h >> 16;
    return static_cast<float>(h & 0xffffffu) / 16777216.0f;
}

float valueNoise(float x, float z) {
    const int ix = static_cast<int>(std::floor(x));
    const int iz = static_cast<int>(std::floor(z));
    const float fx = x - ix, fz = z - iz;
    const float ux = fx * fx * (3.0f - 2.0f * fx);
    const float uz = fz * fz * (3.0f - 2.0f * fz);
    const float a = hash2(ix, iz), b = hash2(ix + 1, iz);
    const float c = hash2(ix, iz + 1), d = hash2(ix + 1, iz + 1);
    return (a * (1 - ux) + b * ux) * (1 - uz) + (c * (1 - ux) + d * ux) * uz;
}

float fbm(float x, float z, int octaves) {
    float sum = 0.0f, amp = 0.5f, norm = 0.0f;
    for (int i = 0; i < octaves; ++i) {
        sum += amp * valueNoise(x, z);
        norm += amp;
        const float nx = 0.8f * x + 0.6f * z;
        const float nz = -0.6f * x + 0.8f * z;
        x = nx * 2.03f + 13.7f;
        z = nz * 2.03f + 7.3f;
        amp *= 0.5f;
    }
    return sum / norm;
}

// ---------------------------------------------------------------------------
// Sky and clouds
// ---------------------------------------------------------------------------

struct Sky {
    Vec3f sunDir;
    float cloudAmount = 0.55f;

    Vec3f base(const Vec3f& dir) const {
        const float h = clamp01(dir.y);
        const float mu = std::max(dot(dir, sunDir), 0.0f);
        const Vec3f zenith{0.032f, 0.115f, 0.39f};
        const Vec3f horizon{0.40f, 0.55f, 0.78f};
        const float k = std::pow(1.0f - h, 4.2f);
        Vec3f col = mix3(zenith, horizon, k);
        col += Vec3f{1.0f, 0.55f, 0.22f} * (std::pow(mu, 6.0f) * 0.26f + std::pow(mu, 48.0f) * 0.55f);
        const float disc = smoothstep(0.99955f, 0.99992f, dot(dir, sunDir));
        col += Vec3f{1.0f, 0.86f, 0.62f} * (disc * 16.0f);
        return col;
    }

    Vec3f full(const Vec3f& dir, bool clouds) const {
        Vec3f col = base(dir);
        if (!clouds || cloudAmount <= 0.001f || dir.y <= 0.005f) return col;
        const float cy = std::max(dir.y, 0.045f);
        const float u = dir.x / cy * 0.62f + 4.1f;
        const float v = dir.z / cy * 0.62f - 2.3f;
        const float wx = fbm(u * 0.45f + 1.3f, v * 0.45f - 0.7f, 3);
        const float wz = fbm(u * 0.45f - 4.2f, v * 0.45f + 2.9f, 3);
        const float uu = u + (wx - 0.5f) * 1.4f;
        const float vv = v + (wz - 0.5f) * 1.4f;
        const float dens = fbm(uu * 0.95f, vv * 0.95f, 5);
        const float thresh = 0.67f - 0.29f * cloudAmount;
        float cov = smoothstep(thresh, thresh + 0.14f, dens);
        cov *= smoothstep(0.015f, 0.16f, dir.y);
        cov *= 1.0f - 0.50f * smoothstep(0.55f, 0.98f, dir.y);
        cov *= cloudAmount;
        if (cov <= 0.001f) return col;
        const float densSun = fbm((uu + sunDir.x * 0.22f) * 0.95f, (vv - sunDir.z * 0.22f) * 0.95f, 5);
        const float lit = clamp01(0.50f + (dens - densSun) * 6.5f + 0.35f * (1.0f - dir.y));
        const Vec3f shadowCol{0.24f, 0.30f, 0.44f};
        const Vec3f litCol{1.28f, 1.14f, 0.97f};
        const Vec3f cloudCol = mix3(shadowCol, litCol, lit);
        const Vec3f horizon{0.40f, 0.55f, 0.78f};
        const float haze = std::pow(1.0f - clamp01(dir.y), 4.0f) * 0.60f;
        col = mix3(col, mix3(cloudCol, horizon, haze), cov * 0.92f);
        return col;
    }
};

// ---------------------------------------------------------------------------
// SDF ray-marching renderer
// ---------------------------------------------------------------------------

struct Renderer {
    const Model& model;
    Options opt;
    Sky sky;
    Box3f bounds;
    float yLo = 0.0f, yHi = 0.0f;  // surface elevation range estimated by sparse SDF probe
    mutable std::atomic<long long> evals{0};
    mutable std::atomic<long long> primarySteps{0};
    mutable std::atomic<long long> primaryHits{0};

    Renderer(const Model& m, const Options& o) : model(m), opt(o), bounds(m.bounds()) {
        const float az = opt.sunAz * 3.14159265358979323846f / 180.0f;
        const float el = opt.sunEl * 3.14159265358979323846f / 180.0f;
        sky.sunDir = normalize(Vec3f{std::cos(el) * std::sin(az), std::sin(el), -std::cos(el) * std::cos(az)});
        sky.cloudAmount = opt.cloudAmount;
        estimateElevationRange();
    }

    inline float sdf(const Vec3f& p) const {
        evals.fetch_add(1, std::memory_order_relaxed);
        return model.eval(p);
    }
    inline bool insideDomain(const Vec3f& p) const {
        return p.x >= bounds.min.x && p.x <= bounds.max.x &&
               p.z >= bounds.min.z && p.z <= bounds.max.z &&
               p.y >= bounds.min.y - 20.0f && p.y <= bounds.max.y + 20.0f;
    }

    // Sparse vertical SDF probes, only to calibrate material elevation and
    // fog/ambient heuristics (never used for geometry).
    void estimateElevationRange() {
        const int n = 20;
        float mn = 1e30f, mx = -1e30f;
        for (int iz = 0; iz < n; ++iz) {
            for (int ix = 0; ix < n; ++ix) {
                const float x = bounds.min.x + (bounds.max.x - bounds.min.x) * (ix + 0.5f) / n;
                const float z = bounds.min.z + (bounds.max.z - bounds.min.z) * (iz + 0.5f) / n;
                float y = bounds.max.y;
                for (int it = 0; it < 120; ++it) {
                    const float d = model.eval(Vec3f{x, y, z});
                    if (!std::isfinite(d)) break;
                    if (d <= 0.0f) { mn = std::min(mn, y); mx = std::max(mx, y); break; }
                    y -= std::max(0.85f * d, 1.0f);
                    if (y < bounds.min.y) break;
                }
            }
        }
        if (mn < mx) { yLo = mn; yHi = mx; }
        else { yLo = bounds.min.y; yHi = bounds.max.y; }
    }

    // Sphere-trace the learned SDF from an above-surface origin.  The step is
    // proportional to |D|; if |D| is not a strict lower bound (neural SDFs are
    // approximate) a sign change is recovered by bisection between the last
    // positive sample and the current negative sample.
    bool march(const Vec3f& origin, const Vec3f& dir, float tStart, float tMax,
               float& tHit, Vec3f& hitP, int maxSteps, int& stepsTaken) const {
        float t = tStart;
        float prevT = tStart;
        float prevD = 0.0f;
        stepsTaken = 0;
        for (int i = 0; i < maxSteps; ++i) {
            stepsTaken = i + 1;
            const Vec3f p = origin + dir * t;
            if (!insideDomain(p)) return false;
            const float d = sdf(p);
            if (!std::isfinite(d)) return false;
            if (d <= 0.0f) {
                if (i == 0 || prevD <= 0.0f) {
                    tHit = t; hitP = p; return true;
                }
                float lo = prevT, hi = t;
                for (int b = 0; b < 16 && (hi - lo) > 0.02f; ++b) {
                    const float mid = 0.5f * (lo + hi);
                    const float dm = sdf(origin + dir * mid);
                    if (dm <= 0.0f) hi = mid; else lo = mid;
                }
                tHit = 0.5f * (lo + hi);
                hitP = origin + dir * tHit;
                return true;
            }
            prevT = t; prevD = d;
            float step = d * opt.stepScale;
            step = std::min(std::max(step, opt.minStep), 250.0f);
            t += step;
            if (t > tMax) return false;
            // early sky exit: nothing of the learned landscape rises above yHi
            const Vec3f np = origin + dir * t;
            if (dir.y > 0.0f && np.y > yHi + 140.0f) return false;
        }
        return false;
    }

    Vec3f normalAt(const Vec3f& p, float eps) const {
        const float dx = sdf(Vec3f{p.x + eps, p.y, p.z}) - sdf(Vec3f{p.x - eps, p.y, p.z});
        const float dy = sdf(Vec3f{p.x, p.y + eps, p.z}) - sdf(Vec3f{p.x, p.y - eps, p.z});
        const float dz = sdf(Vec3f{p.x, p.y + eps, p.z}) - sdf(Vec3f{p.x, p.y, p.z - eps});
        return normalize(Vec3f{dx, dy, dz});
    }

    // Soft shadow by sphere-tracing the SDF toward the sun.
    float sunShadow(const Vec3f& p, const Vec3f& n) const {
        const Vec3f L = sky.sunDir;
        const Vec3f start = p + n * 2.0f + L * 3.0f;
        float res = 1.0f;
        float t = 0.0f;
        for (int i = 0; i < 72; ++i) {
            const Vec3f q = start + L * t;
            if (!insideDomain(q)) break;
            if (q.y > bounds.max.y) break;
            const float d = sdf(q);
            if (!std::isfinite(d)) break;
            if (d < 0.03f) return 0.0f;
            res = std::min(res, 9.0f * d / std::max(t, 2.0f));
            t += std::clamp(d * 0.9f, 1.0f, 180.0f);
            if (t > 4200.0f) break;
        }
        return clamp01(res);
    }

    // SDF ambient occlusion: compare the actual SDF distance above the surface
    // with the empty-space distance along the normal.
    float sdfAmbientOcclusion(const Vec3f& p, const Vec3f& n) const {
        float occ = 0.0f, weight = 1.0f, total = 0.0f;
        const float hs[4] = {5.0f, 16.0f, 42.0f, 105.0f};
        for (int i = 0; i < 4; ++i) {
            const float h = hs[i];
            const Vec3f q = p + n * h;
            const float d = sdf(q);
            const float cavity = clamp01((h - d) / h);
            occ += cavity * weight;
            total += weight;
            weight *= 0.55f;
        }
        const float o = clamp01(occ / total);
        return clamp01(1.0f - 1.15f * o);
    }

    struct Material {
        Vec3f albedo;
        float spec = 0.02f;
        float rockMask = 0.0f;
    };

    Material material(const Vec3f& p, float slope) const {
        const float x = p.x, z = p.z;
        const float relH = clamp01((p.y - yLo) / std::max(yHi - yLo, 1.0f));
        const float nBroad = fbm(x * 0.00065f + 3.1f, z * 0.00065f - 1.7f, 4);
        const float nMid = fbm(x * 0.0032f + 11.3f, z * 0.0032f + 5.9f, 4);
        const float nFine = fbm(x * 0.022f - 7.1f, z * 0.022f + 2.3f, 4);
        const float nMicro = fbm(x * 0.075f + 1.9f, z * 0.075f - 4.4f, 3);
        // --- vegetation ---
        const Vec3f greenDark{0.010f, 0.038f, 0.009f};
        const Vec3f greenMid{0.030f, 0.085f, 0.018f};
        const Vec3f olive{0.100f, 0.125f, 0.032f};
        const Vec3f dryGrass{0.200f, 0.165f, 0.060f};
        Vec3f veg = mix3(greenDark, greenMid, clamp01(0.25f + 0.85f * nBroad - 0.25f * relH));
        veg = mix3(veg, olive, smoothstep(0.42f, 0.72f, nMid) * 0.55f);
        veg = mix3(veg, dryGrass, smoothstep(0.55f, 0.86f, nFine + 0.18f * relH) * (0.22f + 0.35f * relH));
        veg = mix3(veg, greenDark, smoothstep(0.45f, 0.75f, nMicro) * 0.42f);
        // --- rock ---
        const Vec3f rockDark{0.032f, 0.029f, 0.026f};
        const Vec3f rockBrown{0.105f, 0.068f, 0.043f};
        const Vec3f rockGrey{0.170f, 0.155f, 0.135f};
        const Vec3f rockWarm{0.190f, 0.105f, 0.055f};
        Vec3f rock = mix3(rockDark, rockBrown, clamp01(0.25f + 0.9f * nMid));
        rock = mix3(rock, rockGrey, smoothstep(0.48f, 0.82f, nBroad) * 0.60f);
        rock = mix3(rock, rockWarm, smoothstep(0.52f, 0.88f, nFine) * 0.45f);
        rock = rock * (0.86f + 0.14f * std::sin(p.y * 0.085f + nBroad * 7.0f + nMid * 3.5f));
        rock = rock * (0.80f + 0.40f * nMicro);
        // --- masks ---
        float rockMask = smoothstep(0.17f, 0.39f, slope + (nFine - 0.5f) * 0.18f + (nMid - 0.5f) * 0.12f);
        const float highRock = smoothstep(0.56f, 0.90f, relH + (nBroad - 0.5f) * 0.28f);
        rockMask = std::max(rockMask, highRock * 0.85f);
        rockMask *= 1.0f - 0.20f * (1.0f - smoothstep(0.05f, 0.35f, relH)) * smoothstep(0.2f, 0.6f, nBroad);
        rockMask = clamp01(rockMask);
        Vec3f albedo = mix3(veg, rock, rockMask);
        albedo = albedo * (0.78f + 0.44f * nFine);
        const float crest = smoothstep(0.6f, 0.95f, relH) * smoothstep(0.0f, 0.25f, slope);
        albedo = mix3(albedo, Vec3f{0.24f, 0.195f, 0.145f}, crest * 0.45f);
        Material m;
        m.albedo = albedo;
        m.spec = 0.012f + (0.055f - 0.012f) * rockMask;
        m.rockMask = rockMask;
        return m;
    }

    // Albedo + procedurally perturbed shading normal at a surface point.
    void surfaceDetail(const Vec3f& p, const Vec3f& baseN, Vec3f& outN, Material& mat, float& slopeOut) const {
        const float baseSlope = 1.0f - clamp01(baseN.y);
        mat = material(p, baseSlope);
        // multi-scale bump from fbm gradients (shading detail only)
        const float e = 3.0f;
        const float s1 = 0.030f, s2 = 0.085f;
        const float g1x = fbm((p.x + e) * s1 + 5.2f, p.z * s1 - 2.1f, 3) - fbm((p.x - e) * s1 + 5.2f, p.z * s1 - 2.1f, 3);
        const float g1z = fbm(p.x * s1 + 5.2f, (p.z + e) * s1 - 2.1f, 3) - fbm(p.x * s1 + 5.2f, (p.z - e) * s1 - 2.1f, 3);
        const float g2x = fbm((p.x + e) * s2 - 1.7f, p.z * s2 + 4.4f, 2) - fbm((p.x - e) * s2 - 1.7f, p.z * s2 + 4.4f, 2);
        const float g2z = fbm(p.x * s2 - 1.7f, (p.z + e) * s2 + 4.4f, 2) - fbm(p.x * s2 - 1.7f, (p.z - e) * s2 + 4.4f, 2);
        const float k1 = 20.0f + 26.0f * mat.rockMask;
        const float k2 = 5.0f + 8.0f * mat.rockMask;
        Vec3f n = baseN;
        const float bs = opt.bumpStrength;
        if (bs > 0.0f) {
            // secondary material micro-shading; never substitutes for missing
            // geometric detail and kept separate from the geometric normal.
            n.x -= (g1x * k1 + g2x * k2) / (2.0f * e) * bs;
            n.z -= (g1z * k1 + g2z * k2) / (2.0f * e) * bs;
        }
        outN = normalize(n);
        slopeOut = 1.0f - clamp01(outN.y);
    }

    float adaptiveNormalEpsilon(float dist) const {
        if (!opt.adaptiveNormal) return opt.normalEps;
        const float tanHalf = std::tan(opt.fov * 3.14159265358979323846f / 360.0f);
        const float footprint = 2.0f * std::max(dist, 1e-3f) * tanHalf / std::max(opt.height, 1);
        float eps = opt.footprintScale * footprint;
        return std::clamp(eps, opt.normalEpsMin, std::max(opt.normalEpsMax, opt.normalEpsMin + 1e-4f));
    }

    Vec3f shadeHit(const Vec3f& p, const Vec3f& viewDir, float dist, int& depth) const {
        depth = 0;
        const float normalEps = adaptiveNormalEpsilon(dist);
        const Vec3f baseN = normalAt(p, normalEps);
        Vec3f n = baseN;
        Material mat;
        float slope = 0.0f;
        surfaceDetail(p, baseN, n, mat, slope);
        const Vec3f albedo = mat.albedo;
        const Vec3f L = sky.sunDir;
        const float ndl = std::max(dot(n, L), 0.0f);
        const float shadow = (ndl > 0.0f && dot(baseN, L) > -0.05f) ? sunShadow(p, baseN) : 0.0f;
        const float ao = sdfAmbientOcclusion(p, baseN);
        const Vec3f sunCol{1.0f, 0.80f, 0.56f};
        const Vec3f skyAmb{0.20f, 0.31f, 0.52f};
        const Vec3f groundAmb{0.030f, 0.028f, 0.022f};
        const float sunIntensity = 3.15f;
        Vec3f col = mul3(albedo, sunCol) * (ndl * shadow * sunIntensity);
        const float hemi = 0.5f + 0.5f * n.y;
        Vec3f amb = mix3(groundAmb, skyAmb, hemi) * (0.46f * ao);
        col += mul3(albedo, amb);
        if (mat.spec > 0.001f) {
            const Vec3f H = normalize(L - viewDir);
            const float ndh = std::max(dot(n, H), 0.0f);
            col += sunCol * (std::pow(ndh, 42.0f) * mat.spec * shadow * 0.55f);
        }
        // aerial perspective
        const float heightFactor = std::exp(-std::max(p.y - yLo, 0.0f) / 3200.0f);
        float fog = 1.0f - std::exp(-dist * opt.fogDensity * (0.45f + 0.55f * heightFactor));
        fog = clamp01(fog * 1.05f);
        const Vec3f horizonDir = normalize(Vec3f{viewDir.x, 0.020f, viewDir.z});
        const Vec3f fogCol = mul3(sky.base(horizonDir), Vec3f{0.92f, 0.97f, 1.06f});
        col = mix3(col, fogCol, fog);
        return col;
    }

    Vec3f rayColor(const Vec3f& origin, const Vec3f& dir) const {
        // sky fast path: above all terrain and traveling upward
        if (dir.y > 0.0f && origin.y > yHi + 140.0f) return sky.full(dir, true);
        // clip the ray to the model bounding box
        float t0 = 0.0f, t1 = 1e9f;
        {
            const float ox[3] = {origin.x, origin.y, origin.z};
            const float dxs[3] = {dir.x, dir.y, dir.z};
            const float lo[3] = {bounds.min.x, bounds.min.y - 20.0f, bounds.min.z};
            const float hi[3] = {bounds.max.x, bounds.max.y + 20.0f, bounds.max.z};
            for (int a = 0; a < 3; ++a) {
                const float d = std::fabs(dxs[a]) < 1e-9f ? 1e-9f : dxs[a];
                float ta = (lo[a] - ox[a]) / d;
                float tb = (hi[a] - ox[a]) / d;
                if (ta > tb) std::swap(ta, tb);
                t0 = std::max(t0, ta);
                t1 = std::min(t1, tb);
            }
        }
        if (t1 <= t0) return sky.full(dir, true);
        float tHit = 0.0f;
        Vec3f hitP;
        int steps = 0;
        const bool hit = march(origin, dir, t0, t1, tHit, hitP, opt.maxSteps, steps);
        primarySteps.fetch_add(steps, std::memory_order_relaxed);
        if (!hit) return sky.full(dir, true);
        primaryHits.fetch_add(1, std::memory_order_relaxed);
        int depth = 0;
        return shadeHit(hitP, dir, tHit, depth);
    }
};

inline Vec3f toneMap(Vec3f c, float exposure) {
    c = c * exposure;
    auto f = [](float x) {
        const float a = 2.51f, b = 0.03f, cc = 2.43f, d = 0.59f, e = 0.14f;
        return clamp01((x * (a * x + b)) / (x * (cc * x + d) + e));
    };
    return Vec3f{f(c.x), f(c.y), f(c.z)};
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || hasFlag(argc, argv, "--help") || hasFlag(argc, argv, "-h")) {
        std::printf(
            "tsl-render: ray-march a learned TSLM SDF into a landscape image\n"
            "Usage: tsl-render <model.tslm> --out landscape.ppm [options]\n"
            "  --width W --height H --ss S       output resolution / supersampling (default 1280x720 ss=1)\n"
            "  --fov deg                         vertical field of view (default 46)\n"
            "  --eye x,y,z                       absolute camera position (local metres)\n"
            "  --eye-xz X,Z --clearance M        camera at (X, terrainSDF(X,Z)+M, Z), metres\n"
            "  --target x,y,z                    look-at target\n"
            "  --sun-az deg --sun-el deg         sun compass azimuth / elevation (default 240 / 19)\n"
            "  --fog D --exposure E --clouds C   atmosphere / exposure / cloud amount\n"
            "  --max-steps N --step-scale S      sphere-tracing budget / step multiplier\n"
            "  --threads N                       worker threads (default all cores)\n"
            "  --normal-eps-min M --normal-eps-max M --footprint-scale S  adaptive normal epsilon (m)\n"
            "  --fixed-normal-eps M              disable adaptive normal epsilon\n"
            "  --bump-strength B                 subtle material micro-shading strength (0 = off)\n"
            "  --backend cpu|vulkan|auto         CPU reference (default) or full Vulkan GPU renderer\n"
            "  --coarse model.tslm               optional coarse LoD partner (Vulkan view-distance blend)\n"
            "  --require-gpu                     fail instead of falling back to CPU\n"
            "  --bench-frames N --bench-json F   extra timed frames (warmup excluded) and JSON stats\n"
            "  --lod-near M --lod-far M          view-distance LoD blend thresholds for --coarse\n"
            "  --lod-octree file.tslo --lod-grid N  spatial octree-derived LoD grid for --coarse (Vulkan)\n");
        return argc < 2 ? 1 : 0;
    }
    Options opt;
    opt.model = argv[1];
    opt.out = argValue(argc, argv, "--out", opt.out);
    opt.backend = argValue(argc, argv, "--backend", opt.backend);
    opt.coarseModel = argValue(argc, argv, "--coarse", opt.coarseModel);
    opt.requireGpu = hasFlag(argc, argv, "--require-gpu");
    opt.benchFrames = std::atoi(argValue(argc, argv, "--bench-frames", "0").c_str());
    opt.benchJson = argValue(argc, argv, "--bench-json", "");
    opt.lodNear = std::strtof(argValue(argc, argv, "--lod-near", "0").c_str(), nullptr);
    opt.lodFar = std::strtof(argValue(argc, argv, "--lod-far", "0").c_str(), nullptr);
    opt.lodOctree = argValue(argc, argv, "--lod-octree", "");
    opt.lodGridSize = std::atoi(argValue(argc, argv, "--lod-grid", "16").c_str());
    opt.width = std::atoi(argValue(argc, argv, "--width", "1280").c_str());
    opt.height = std::atoi(argValue(argc, argv, "--height", "720").c_str());
    opt.ss = std::atoi(argValue(argc, argv, "--ss", "1").c_str());
    opt.threads = std::atoi(argValue(argc, argv, "--threads", "0").c_str());
    opt.maxSteps = std::atoi(argValue(argc, argv, "--max-steps", "1800").c_str());
    opt.stepScale = std::strtof(argValue(argc, argv, "--step-scale", "0.75").c_str(), nullptr);
    opt.fov = std::strtof(argValue(argc, argv, "--fov", "46").c_str(), nullptr);
    opt.sunAz = std::strtof(argValue(argc, argv, "--sun-az", "240").c_str(), nullptr);
    opt.sunEl = std::strtof(argValue(argc, argv, "--sun-el", "19").c_str(), nullptr);
    opt.fogDensity = std::strtof(argValue(argc, argv, "--fog", "0.00007").c_str(), nullptr);
    opt.exposure = std::strtof(argValue(argc, argv, "--exposure", "0.88").c_str(), nullptr);
    opt.cloudAmount = std::strtof(argValue(argc, argv, "--clouds", "0.55").c_str(), nullptr);
    opt.vignette = std::strtof(argValue(argc, argv, "--vignette", "0.14").c_str(), nullptr);
    opt.normalEpsMin = std::strtof(argValue(argc, argv, "--normal-eps-min", "0.25").c_str(), nullptr);
    opt.normalEpsMax = std::strtof(argValue(argc, argv, "--normal-eps-max", "25").c_str(), nullptr);
    opt.footprintScale = std::strtof(argValue(argc, argv, "--footprint-scale", "0.75").c_str(), nullptr);
    opt.bumpStrength = std::strtof(argValue(argc, argv, "--bump-strength", "0.12").c_str(), nullptr);
    if (hasFlag(argc, argv, "--fixed-normal-eps")) {
        opt.normalEps = std::strtof(argValue(argc, argv, "--fixed-normal-eps", "2.5").c_str(), nullptr);
        opt.adaptiveNormal = false;
    }
    opt.verbose = !hasFlag(argc, argv, "--quiet");
    if (hasFlag(argc, argv, "--eye")) {
        if (!parseVec3(argValue(argc, argv, "--eye"), opt.eye)) {
            std::fprintf(stderr, "invalid --eye (want x,y,z)\n"); return 2;
        }
        opt.hasEye = true;
    }
    if (hasFlag(argc, argv, "--target")) {
        if (!parseVec3(argValue(argc, argv, "--target"), opt.target)) {
            std::fprintf(stderr, "invalid --target (want x,y,z)\n"); return 2;
        }
        opt.hasTarget = true;
    }
    if (hasFlag(argc, argv, "--eye-xz")) {
        const std::string s = argValue(argc, argv, "--eye-xz");
        if (std::sscanf(s.c_str(), "%f,%f", &opt.eyeX, &opt.eyeZ) != 2) {
            std::fprintf(stderr, "invalid --eye-xz (want x,z)\n"); return 2;
        }
        opt.hasEyeXZ = true;
        opt.eyeClearance = std::strtof(argValue(argc, argv, "--clearance", "180").c_str(), nullptr);
    }
    int threadCount = opt.threads > 0 ? opt.threads : static_cast<int>(std::thread::hardware_concurrency());
    threadCount = std::max(1, std::min(threadCount, 64));

    Model model;
    std::string err;
    if (!model.load(opt.model, &err)) {
        std::fprintf(stderr, "failed to load model %s: %s\n", opt.model.c_str(), err.c_str());
        return 1;
    }
    const auto tStart = std::chrono::steady_clock::now();
    Renderer renderer(model, opt);
    if (opt.hasEyeXZ) {
        const float cx = std::min(std::max(opt.eyeX, model.bounds().min.x), model.bounds().max.x);
        const float cz = std::min(std::max(opt.eyeZ, model.bounds().min.z), model.bounds().max.z);
        // locate the surface height at (cx, cz) directly from the SDF
        float y = model.bounds().max.y;
        for (int it = 0; it < 200; ++it) {
            const float d = model.eval(Vec3f{cx, y, cz});
            if (!std::isfinite(d)) break;
            if (d <= 0.0f) break;
            y -= std::max(0.85f * d, 0.5f);
            if (y < model.bounds().min.y) break;
        }
        opt.eye = Vec3f{cx, y + opt.eyeClearance, cz};
        opt.hasEye = true;
    }
    if (!opt.hasEye) {
        const Box3f &b = model.bounds();
        const float cx = b.min.x + 0.16f * (b.max.x - b.min.x);
        const float cz = b.min.z + 0.72f * (b.max.z - b.min.z);
        float y = b.max.y;
        for (int it = 0; it < 200; ++it) {
            const float d = model.eval(Vec3f{cx, y, cz});
            if (!std::isfinite(d) || d <= 0.0f) break;
            y -= std::max(0.85f * d, 0.5f);
            if (y < b.min.y) break;
        }
        opt.eye = Vec3f{cx, y + 420.0f, cz};
    }
    if (!opt.hasTarget) {
        const Box3f &b = model.bounds();
        opt.target = Vec3f{0.5f * (b.min.x + b.max.x), renderer.yLo + 0.55f * (renderer.yHi - renderer.yLo),
                           0.5f * (b.min.z + b.max.z)};
    }
    // nudge the eye upward if it ended up inside the learned solid
    {
        float dEye = model.eval(opt.eye);
        int guard = 0;
        while (dEye <= 0.0f && guard++ < 500) {
            opt.eye.y += 10.0f;
            dEye = model.eval(opt.eye);
        }
    }
    // update renderer with resolved camera parameters
    renderer.opt = opt;
    // Optional complete GPU ray-marching backend.  Unsupported model types
    // (hash grids, symbolic graphs, hybrid residual encodings that the shader
    // cannot evaluate) produce an explicit diagnostic and fall back to the
    // CPU reference renderer unless --require-gpu was requested.
    if (opt.backend == "vulkan" || opt.backend == "auto") {
        VulkanInference vk;
        std::string verr;
        bool ok = vk.initialize("", &verr);
        if (!ok) {
            std::fprintf(stderr, "[render] Vulkan GPU renderer unavailable: %s\n", verr.c_str());
        } else if (!vk.supports(model, &verr)) {
            std::fprintf(stderr, "[render] model type unsupported by GPU renderer (%s)\n", verr.c_str());
            ok = false;
        }
        Model coarseModel;
        bool haveCoarse = false;
        if (ok && !opt.coarseModel.empty()) {
            std::string cerr;
            if (coarseModel.load(opt.coarseModel, &cerr)) haveCoarse = true;
            else std::fprintf(stderr, "[render] warning: coarse LoD model failed to load (%s); using fine only\n", cerr.c_str());
        }
        SpatialLodGrid spatialGrid;
        if (ok && !opt.lodOctree.empty()) {
            if (!haveCoarse) {
                std::fprintf(stderr, "[render] warning: --lod-octree requires --coarse for spatial fine/coarse blending; ignored\n");
            } else {
                NeuralOctree tree;
                std::string terr;
                if (!tree.load(opt.lodOctree, &terr)) {
                    std::fprintf(stderr, "[render] warning: failed to load LoD octree %s (%s); using view-distance LoD\n",
                                 opt.lodOctree.c_str(), terr.c_str());
                } else {
                    const int g = std::max(2, std::min(opt.lodGridSize, 64));
                    spatialGrid = buildSpatialLodGridFromOctree(tree, g, g, g);
                    if (spatialGrid.empty()) {
                        std::fprintf(stderr, "[render] warning: spatial LoD grid empty; using view-distance LoD\n");
                    } else if (opt.verbose) {
                        std::fprintf(stderr, "[render] spatial LoD grid %dx%dx%d from %s: leaves=%d weights min/mean/max %.2f/%.2f/%.2f\n",
                                     spatialGrid.nx, spatialGrid.ny, spatialGrid.nz, opt.lodOctree.c_str(),
                                     spatialGrid.leavesConsidered, spatialGrid.minWeight, spatialGrid.meanWeight, spatialGrid.maxWeight);
                    }
                }
            }
        }
        if (ok) {
            const int gpuW = opt.width * opt.ss;
            const int gpuH = opt.height * opt.ss;
            VulkanInference::RenderOptions ro;
            ro.width = gpuW;
            ro.height = gpuH;
            ro.eye = opt.eye;
            ro.target = opt.target;
            ro.fovDeg = opt.fov;
            ro.sunAzDeg = opt.sunAz;
            ro.sunElDeg = opt.sunEl;
            ro.fogDensity = opt.fogDensity;
            ro.exposure = opt.exposure;
            ro.cloudAmount = opt.cloudAmount;
            ro.vignette = opt.vignette;
            ro.maxSteps = opt.maxSteps;
            ro.stepScale = opt.stepScale;
            ro.minStep = opt.minStep;
            ro.epsilon = std::max(0.01f, opt.minStep * 0.3f);
            ro.normalEpsMin = opt.normalEpsMin;
            ro.normalEpsMax = opt.normalEpsMax;
            ro.footprintScale = opt.footprintScale;
            ro.coarse = haveCoarse ? &coarseModel : nullptr;
            if (opt.lodNear > 0.0f) ro.lodNearDistance = opt.lodNear;
            if (opt.lodFar > 0.0f) ro.lodFarDistance = opt.lodFar;
            if (!spatialGrid.empty() && haveCoarse) {
                ro.spatialLodWeights = spatialGrid.weights;
                ro.lodGridX = spatialGrid.nx;
                ro.lodGridY = spatialGrid.ny;
                ro.lodGridZ = spatialGrid.nz;
            }
            std::vector<float> rgba;
            std::vector<double> frameTimes;
            double lastDispatchMs = 0.0;
            VulkanInference::RenderStats lastStats{};
            bool firstRenderOk = vk.renderImage(model, ro, rgba, &verr);
            if (firstRenderOk) {
                frameTimes.push_back(vk.lastDispatchMs());
                lastDispatchMs = vk.lastDispatchMs();
                lastStats = vk.lastRenderStats();
                for (int fi = 0; fi < opt.benchFrames; ++fi) {
                    std::vector<float> tmp;
                    if (!vk.renderImage(model, ro, tmp, &verr)) break;
                    frameTimes.push_back(vk.lastDispatchMs());
                    lastDispatchMs = vk.lastDispatchMs();
                    lastStats = vk.lastRenderStats();
                    rgba.swap(tmp);
                }
                if (!opt.benchJson.empty()) {
                    std::vector<double> measured = frameTimes.size() > 1 ? std::vector<double>(frameTimes.begin() + 1, frameTimes.end()) : frameTimes;
                    std::vector<double> sorted = measured;
                    std::sort(sorted.begin(), sorted.end());
                    double sum = 0.0; for (double v : measured) sum += v;
                    double mean = measured.empty() ? 0.0 : sum / measured.size();
                    double med = sorted.empty() ? 0.0 : (sorted.size() % 2 ? sorted[sorted.size()/2] : 0.5*(sorted[sorted.size()/2 - 1] + sorted[sorted.size()/2]));
                    double p95 = sorted.empty() ? 0.0 : sorted[std::min(sorted.size() - 1, static_cast<size_t>(std::ceil(0.95 * sorted.size()) - 1))];
                    double raysPerSec = mean > 0.0 ? (static_cast<double>(ro.width) * ro.height) / (mean / 1000.0) : 0.0;
                    double avgSteps = lastStats.pixels > 0 ? static_cast<double>(lastStats.primarySteps) / lastStats.pixels : 0.0;
                    double avgEvals = lastStats.pixels > 0 ? static_cast<double>(lastStats.fieldEvaluations) / lastStats.pixels : 0.0;
                    std::ofstream jf(opt.benchJson);
                    jf << "{\n"
                       << "  \"backend\": \"vulkan_gpu\",\n"
                       << "  \"device\": \"" << vk.device().name << "\",\n"
                       << "  \"width\": " << ro.width << ", \"height\": " << ro.height << ",\n"
                       << "  \"coarse_model\": " << (haveCoarse ? "true" : "false") << ",\n"
                       << "  \"warmup_ms\": " << frameTimes.front() << ",\n"
                       << "  \"frames_ms\": [";
                    for (size_t i = 0; i < measured.size(); ++i) jf << (i ? ", " : "") << measured[i];
                    jf << "],\n"
                       << "  \"avg_ms\": " << mean << ", \"median_ms\": " << med << ", \"p95_ms\": " << p95 << ",\n"
                       << "  \"fps\": " << (mean > 0 ? 1000.0 / mean : 0.0) << ",\n"
                       << "  \"rays_per_second\": " << raysPerSec << ",\n"
                       << "  \"hit_fraction\": " << (lastStats.pixels ? static_cast<double>(lastStats.hits) / lastStats.pixels : 0.0) << ",\n"
                       << "  \"avg_primary_steps_per_ray\": " << avgSteps << ",\n"
                       << "  \"avg_neural_evals_per_ray\": " << avgEvals << ",\n"
                       << "  \"renderer_buffers_bytes\": " << vk.allocatedRenderBytes() << ",\n"
                       << "  \"neural_evals_total_last_frame\": " << lastStats.fieldEvaluations << "\n"
                       << "}\n";
                }
                const int W = opt.width, H = opt.height;
                std::vector<uint8_t> rgb(static_cast<size_t>(W) * H * 3, 0);
                long long hits = 0;
                for (int y = 0; y < H; ++y) {
                    for (int x = 0; x < W; ++x) {
                        float acc[3] = {0.0f, 0.0f, 0.0f};
                        for (int dy = 0; dy < opt.ss; ++dy)
                            for (int dxs = 0; dxs < opt.ss; ++dxs) {
                                const size_t si = (static_cast<size_t>((y * opt.ss + dy) * gpuW + (x * opt.ss + dxs))) * 4;
                                if (opt.ss == 1 && rgba[si + 3] > 0.0f) hits++;
                                acc[0] += rgba[si + 0]; acc[1] += rgba[si + 1]; acc[2] += rgba[si + 2];
                            }
                        const float inv = 1.0f / static_cast<float>(opt.ss * opt.ss);
                        const size_t o = (static_cast<size_t>(y) * W + x) * 3;
                        for (int c = 0; c < 3; ++c) {
                            float v = std::clamp(acc[c] * inv, 0.0f, 1.0f);
                            rgb[o + c] = static_cast<uint8_t>(v * 255.0f + 0.5f);
                        }
                    }
                }
                std::ofstream f(opt.out, std::ios::binary);
                if (!f) {
                    std::fprintf(stderr, "cannot write %s\n", opt.out.c_str());
                    return 1;
                }
                f << "P6\n" << W << " " << H << "\n255\n";
                f.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
                f.close();
                if (opt.verbose) {
                    const double rays = static_cast<double>(W) * H;
                    std::fprintf(stderr, "[render] backend=Vulkan GPU (%s) wrote %s (%dx%d, ss=%d, %s) dispatch %.2f ms; hits~%.1f%%\n",
                                 vk.device().name.c_str(), opt.out.c_str(), W, H, opt.ss,
                                 (haveCoarse ? (spatialGrid.empty() ? "fused view-distance fine+coarse LoD" : "fused spatial-octree fine+coarse LoD") : "single model"),
                                 lastDispatchMs, 100.0 * hits / std::max(rays, 1.0));
                }
                return 0;
            }
            std::fprintf(stderr, "[render] Vulkan render failed: %s\n", verr.c_str());
        }
        if (opt.requireGpu) return 3;
        std::fprintf(stderr, "[render] explicit fallback to CPU reference renderer\n");
    }
    if (opt.verbose) {
        std::fprintf(stderr, "[render] model %s (%s) bounds (%.0f,%.0f,%.0f)-(%.0f,%.0f,%.0f) surface y ~ %.0f..%.0f m\n",
                     opt.model.c_str(), model.kind().c_str(),
                     model.bounds().min.x, model.bounds().min.y, model.bounds().min.z,
                     model.bounds().max.x, model.bounds().max.y, model.bounds().max.z, renderer.yLo, renderer.yHi);
        std::fprintf(stderr, "[render] camera eye (%.1f, %.1f, %.1f) target (%.1f, %.1f, %.1f) fov %.1f deg; sun az %.0f el %.0f\n",
                     opt.eye.x, opt.eye.y, opt.eye.z, opt.target.x, opt.target.y, opt.target.z, opt.fov, opt.sunAz, opt.sunEl);
    }

    const int outW = opt.width * opt.ss;
    const int outH = opt.height * opt.ss;
    const Vec3f eye = opt.eye;
    const Vec3f fwd = normalize(opt.target - opt.eye);
    const Vec3f right = normalize(cross(fwd, Vec3f{0, 1, 0}));
    const Vec3f up = cross(right, fwd);
    const float aspect = static_cast<float>(outW) / static_cast<float>(outH);
    const float tanHalf = std::tan(opt.fov * 3.14159265358979323846f / 360.0f);

    std::vector<float> samples(static_cast<size_t>(outW) * outH * 3, 0.0f);
    std::atomic<int> nextRow{0};
    auto worker = [&]() {
        for (;;) {
            const int y = nextRow.fetch_add(1);
            if (y >= outH) break;
            const float sy = 1.0f - (static_cast<float>(y) + 0.5f) / static_cast<float>(outH) * 2.0f;
            float* row = &samples[static_cast<size_t>(y) * outW * 3];
            for (int x = 0; x < outW; ++x) {
                const float sx = (static_cast<float>(x) + 0.5f) / static_cast<float>(outW) * 2.0f - 1.0f;
                const Vec3f dir = normalize(fwd + right * (sx * aspect * tanHalf) + up * (sy * tanHalf));
                const Vec3f col = renderer.rayColor(eye, dir);
                row[x * 3 + 0] = col.x;
                row[x * 3 + 1] = col.y;
                row[x * 3 + 2] = col.z;
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i = 0; i < threadCount; ++i) pool.emplace_back(worker);
    for (auto& t : pool) t.join();
    const double totalSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();

    const int W = opt.width, H = opt.height;
    std::vector<uint8_t> rgb(static_cast<size_t>(W) * H * 3, 0);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            Vec3f acc{0, 0, 0};
            for (int dy = 0; dy < opt.ss; ++dy)
                for (int dxs = 0; dxs < opt.ss; ++dxs) {
                    const size_t idx = (static_cast<size_t>(y * opt.ss + dy) * outW + (x * opt.ss + dxs)) * 3;
                    acc.x += samples[idx + 0]; acc.y += samples[idx + 1]; acc.z += samples[idx + 2];
                }
            acc = acc * (1.0f / static_cast<float>(opt.ss * opt.ss));
            Vec3f mapped = toneMap(acc, opt.exposure);
            // gentle saturation + contrast grade
            const float luma = 0.2126f * mapped.x + 0.7152f * mapped.y + 0.0722f * mapped.z;
            mapped = Vec3f{luma + (mapped.x - luma) * 1.12f, luma + (mapped.y - luma) * 1.12f, luma + (mapped.z - luma) * 1.12f};
            const float u = (static_cast<float>(x) + 0.5f) / W * 2.0f - 1.0f;
            const float v = (static_cast<float>(y) + 0.5f) / H * 2.0f - 1.0f;
            const float vig = 1.0f - opt.vignette * clamp01((u * u + v * v) * 0.55f);
            mapped = mapped * vig;
            auto toByte = [](float c) {
                c = clamp01(c);
                c = c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
                c = clamp01((c - 0.5f) * 1.10f + 0.5f);
                return static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, c * 255.0f + 0.5f)));
            };
            const size_t o = (static_cast<size_t>(y) * W + x) * 3;
            rgb[o + 0] = toByte(mapped.x);
            rgb[o + 1] = toByte(mapped.y);
            rgb[o + 2] = toByte(mapped.z);
        }
    }
    std::ofstream f(opt.out, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "cannot write %s\n", opt.out.c_str());
        return 1;
    }
    f << "P6\n" << W << " " << H << "\n255\n";
    f.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    f.close();
    if (opt.verbose) {
        const double hits = static_cast<double>(renderer.primaryHits.load());
        const double rays = static_cast<double>(outW) * outH;
        std::fprintf(stderr, "[render] wrote %s (%dx%d, ss=%d) in %.2fs; rays=%lld hits=%.1f%% primary evals=%lld "
                             "avg primary steps/ray=%.1f total model evals=%lld\n",
                     opt.out.c_str(), W, H, opt.ss, totalSeconds, static_cast<long long>(rays),
                     100.0 * hits / std::max(rays, 1.0), renderer.primarySteps.load(),
                     static_cast<double>(renderer.primarySteps.load()) / std::max(rays, 1.0),
                     renderer.evals.load());
    }
    return 0;
}
