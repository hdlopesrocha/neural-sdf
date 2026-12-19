// tsl-run: native inference, conservative raymarching, benchmarks, adaptive
// neural-octree construction and engine raymarch-table export.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/core/Config.hpp"
#include "src/core/Version.hpp"
#include "src/octree/NeuralOctree.hpp"
#include "src/runtime/ConservativeMarch.hpp"
#include "src/runtime/Model.hpp"
#include "src/runtime/OctreeBridge.hpp"
#include "src/vulkan/VulkanInference.hpp"

using namespace tsl;

namespace {

std::string argValue(int argc, char** argv, const std::string& name, const std::string& fallback = "") {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == name) return argv[i + 1];
    }
    return fallback;
}

bool hasFlag(int argc, char** argv, const std::string& name) {
    for (int i = 1; i < argc; ++i) if (argv[i] == name) return true;
    return false;
}

std::vector<float> parseFloats(const std::string& s) {
    std::vector<float> out;
    std::string cur;
    for (size_t i = 0; i <= s.size(); ++i) {
        const char c = (i < s.size()) ? s[i] : ',';
        if (c == ',' || c == ' ' || c == ';') {
            if (!cur.empty()) {
                out.push_back(std::strtof(cur.c_str(), nullptr));
                cur.clear();
            }
        } else {
            cur.push_back(c);
        }
    }
    return out;
}

Vec3f parseVec3(const std::string& s, Vec3f fallback) {
    auto v = parseFloats(s);
    if (v.size() != 3) return fallback;
    return Vec3f{v[0], v[1], v[2]};
}

const char* flagName(uint32_t f) {
    static thread_local std::string buf;
    buf.clear();
    auto add = [&](uint32_t bit, const char* name) {
        if (f & bit) {
            if (!buf.empty()) buf += "|";
            buf += name;
        }
    };
    add(kMarchHit, "hit");
    add(kMarchVerified, "verified");
    add(kMarchSignChangeRecovered, "sign_change_recovered");
    add(kMarchBudgetExhausted, "budget_exhausted");
    add(kMarchUncertainLipschitz, "uncertain_lipschitz");
    add(kMarchEmpiricalOnlyMetadata, "empirical_only_metadata");
    add(kMarchRayExitedBounds, "ray_exited_bounds");
    add(kMarchInvalidField, "invalid_field");
    add(kMarchEmpiricalFallback, "empirical_fallback");
    if (buf.empty()) buf = "none";
    return buf.c_str();
}

int cmdVulkanInfo() {
    std::string reason;
    Json j = Json::object();
    j["vulkan_compiled"] = VulkanInference::available(&reason);
    if (!reason.empty()) j["reason"] = reason;
    auto devices = VulkanInference::listDevices(&reason);
    Json arr = Json::array();
    for (const auto& d : devices) {
        Json dj = Json::object();
        dj["name"] = d.name;
        dj["driver"] = d.driverName;
        dj["api_version"] = d.apiVersion;
        dj["vendor_id"] = static_cast<int>(d.vendorId);
        dj["device_id"] = static_cast<int>(d.deviceId);
        dj["device_type"] = static_cast<int>(d.deviceType);
        dj["max_storage_buffer_range"] = static_cast<int64_t>(d.maxStorageBufferRange);
        arr.push(dj);
    }
    j["devices"] = arr;
    std::printf("%s", j.dump(2).c_str());
    return 0;
}

int cmdEval(int argc, char** argv) {
    if (argc < 3) return 1;
    Model model;
    std::string err;
    if (!model.load(argv[2], &err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    const std::string pointsFile = argValue(argc, argv, "--points");
    const std::string outFile = argValue(argc, argv, "--out");
    std::vector<Vec3f> pts;
    if (!pointsFile.empty()) {
        std::ifstream in(pointsFile);
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            for (char& c : line) if (c == ',') c = ' ';
            std::istringstream ss(line);
            Vec3f p;
            if (ss >> p.x >> p.y >> p.z) pts.push_back(p);
        }
    } else {
        const int n = std::atoi(argValue(argc, argv, "--random", "256").c_str());
        const unsigned seed = static_cast<unsigned>(std::atoi(argValue(argc, argv, "--seed", "0").c_str()));
        std::mt19937 rng(seed);
        const Box3f b = model.bounds();
        std::uniform_real_distribution<float> ux(b.min.x, b.max.x), uy(b.min.y, b.max.y), uz(b.min.z, b.max.z);
        for (int i = 0; i < n; ++i) pts.push_back(Vec3f{ux(rng), uy(rng), uz(rng)});
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> vals(pts.size());
    model.evalBatch(pts.data(), pts.size(), vals.data());
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (!outFile.empty()) {
        std::ofstream out(outFile);
        out.precision(9);
        for (size_t i = 0; i < pts.size(); ++i) {
            out << pts[i].x << " " << pts[i].y << " " << pts[i].z << " " << vals[i] << "\n";
        }
    }
    Json j = Json::object();
    j["points"] = static_cast<int>(pts.size());
    j["eval_ms"] = ms;
    j["us_per_point"] = pts.empty() ? 0.0 : ms * 1000.0 / static_cast<double>(pts.size());
    if (!vals.empty()) {
        float mn = vals[0], mx = vals[0], sum = 0.0f, absum = 0.0f;
        for (float v : vals) { mn = std::min(mn, v); mx = std::max(mx, v); sum += v; absum += std::fabs(v); }
        j["min"] = mn; j["max"] = mx; j["mean"] = sum / vals.size(); j["mean_abs"] = absum / vals.size();
        const int show = std::min<int>(static_cast<int>(vals.size()), 5);
        Json samples = Json::array();
        for (int i = 0; i < show; ++i) {
            Json s = Json::object();
            s["x"] = pts[i].x; s["y"] = pts[i].y; s["z"] = pts[i].z; s["d"] = vals[i];
            samples.push(s);
        }
        j["first"] = samples;
    }
    std::printf("%s", j.dump(2).c_str());
    return 0;
}

// Naive sphere tracing that ASSUMES the field is 1-Lipschitz (step = |D|) and
// performs no sign-change recovery.  Used only to demonstrate why conservative
// stepping matters for learned fields.
MarchResult naiveMarch(const Model& model, const Vec3f& origin, const Vec3f& dirIn, int maxSteps,
                       float epsilon, float maxDistance) {
    MarchResult r;
    const Vec3f dir = normalize(dirIn);
    float t = 0.0f;
    int steps = 0;
    for (; steps < maxSteps && t < maxDistance; ++steps) {
        const Vec3f p = origin + dir * t;
        const float d = model.eval(p);
        if (std::fabs(d) <= epsilon) {
            r.hit = true; r.position = p; r.t = t; r.steps = steps + 1; r.fieldValue = d;
            r.flags = kMarchHit | kMarchVerified;
            return r;
        }
        t += std::max(std::fabs(d), epsilon * 0.1f);
    }
    r.steps = steps;
    r.flags = kMarchBudgetExhausted;
    return r;
}

int cmdMarch(int argc, char** argv) {
    if (argc < 3) return 1;
    Model model;
    std::string err;
    if (!model.load(argv[2], &err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    const Vec3f origin = parseVec3(argValue(argc, argv, "--origin", "3000,3000,3000"), Vec3f{0, 0, 0});
    const Vec3f dir = parseVec3(argValue(argc, argv, "--dir", "0,-1,0"), Vec3f{0, -1, 0});
    MarchSettings s;
    s.maxSteps = std::atoi(argValue(argc, argv, "--max-steps", "512").c_str());
    s.epsilon = std::strtof(argValue(argc, argv, "--epsilon", "0.05").c_str(), nullptr);
    s.maxDistance = std::strtof(argValue(argc, argv, "--max-distance", "20000").c_str(), nullptr);
    s.stepScale = std::strtof(argValue(argc, argv, "--step-scale", "0.8").c_str(), nullptr);
    s.maxStep = std::strtof(argValue(argc, argv, "--max-step", "250").c_str(), nullptr);
    s.cellSize = std::strtof(argValue(argc, argv, "--cell-size", "0").c_str(), nullptr);
    s.useCertifiedLocalLipschitz = hasFlag(argc, argv, "--certified-local");
    if (s.useCertifiedLocalLipschitz && s.cellSize <= 0.0f) {
        std::fprintf(stderr, "error: --certified-local requires --cell-size M > 0\n");
        return 2;
    }
    const auto t0 = std::chrono::steady_clock::now();
    MarchResult res = marchRay(model, origin, dir, s);
    const auto t1 = std::chrono::steady_clock::now();
    Json j = Json::object();
    j["mode"] = "conservative";
    j["hit"] = res.hit;
    j["t"] = res.t;
    j["steps"] = res.steps;
    j["field_value"] = res.fieldValue;
    j["flags"] = flagName(res.flags);
    Json pos = Json::array();
    pos.push(res.position.x); pos.push(res.position.y); pos.push(res.position.z);
    j["position"] = pos;
    j["march_ms"] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    j["validated_lipschitz"] = model.validatedLipschitz();
    j["lipschitz_used"] = model.validatedLipschitz() ? model.lipschitzBound() : s.fallbackLipschitz;
    j["certified_local_lipschitz"] = s.useCertifiedLocalLipschitz;
    j["cell_size_m"] = s.cellSize;
    if (hasFlag(argc, argv, "--naive")) {
        MarchResult nr = naiveMarch(model, origin, dir, s.maxSteps, s.epsilon, s.maxDistance);
        Json nj = Json::object();
        nj["hit"] = nr.hit;
        nj["t"] = nr.t;
        nj["steps"] = nr.steps;
        nj["flags"] = flagName(nr.flags);
        j["naive"] = nj;
    }
    std::printf("%s", j.dump(2).c_str());
    return 0;
}

int cmdBench(int argc, char** argv) {
    if (argc < 3) return 1;
    Model model;
    std::string err;
    if (!model.load(argv[2], &err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    const int n = std::atoi(argValue(argc, argv, "--points", "4096").c_str());
    const int repeats = std::max(1, std::atoi(argValue(argc, argv, "--repeats", "5").c_str()));
    const unsigned seed = static_cast<unsigned>(std::atoi(argValue(argc, argv, "--seed", "0").c_str()));
    const Box3f b = model.bounds();
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ux(b.min.x, b.max.x), uy(b.min.y, b.max.y), uz(b.min.z, b.max.z);
    std::vector<Vec3f> pts(n);
    for (int i = 0; i < n; ++i) pts[i] = Vec3f{ux(rng), uy(rng), uz(rng)};
    std::vector<float> cpu(n);
    // warm-up
    model.evalBatch(pts.data(), pts.size(), cpu.data());
    double bestCpu = 1e30;
    for (int r = 0; r < repeats; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        model.evalBatch(pts.data(), pts.size(), cpu.data());
        const auto t1 = std::chrono::steady_clock::now();
        bestCpu = std::min(bestCpu, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    // For hybrid models the Vulkan shader evaluates the neural residual only
    // (the host adds the symbolic base on the CPU), so also time the CPU
    // neural component for a fair GPU-vs-CPU comparison.
    double bestCpuNeural = bestCpu;
    if (model.hasGraph() && model.hasNeural()) {
        std::vector<float> tmp(n);
        model.neural().evalBatch(pts.data(), pts.size(), tmp.data());
        bestCpuNeural = 1e30;
        for (int r = 0; r < repeats; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            model.neural().evalBatch(pts.data(), pts.size(), tmp.data());
            const auto t1 = std::chrono::steady_clock::now();
            bestCpuNeural = std::min(bestCpuNeural, std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
    }
    Json j = Json::object();
    j["model"] = argv[2];
    j["kind"] = model.kind();
    j["points"] = n;
    j["repeats"] = repeats;
    j["cpu_best_ms"] = bestCpu;
    j["cpu_us_per_point"] = bestCpu * 1000.0 / std::max(n, 1);
    j["cpu_neural_best_ms"] = bestCpuNeural;
    j["cpu_neural_us_per_point"] = bestCpuNeural * 1000.0 / std::max(n, 1);
    j["lipschitz_bound"] = model.lipschitzBound();
    j["validated_lipschitz"] = model.validatedLipschitz();
    if (hasFlag(argc, argv, "--vulkan")) {
        VulkanInference vk;
        VulkanSelectOptions sel;
        sel.deviceIndex = std::atoi(argValue(argc, argv, "--device-index", "-1").c_str());
        sel.nameContains = argValue(argc, argv, "--device-name", "");
        const std::string spv = argValue(argc, argv, "--spv", "");
        Json vj = Json::object();
        std::string verr;
        if (!vk.supports(model, &verr)) {
            vj["supported"] = false;
            vj["reason"] = verr;
        } else if (!vk.initialize(spv, &verr, sel)) {
            vj["supported"] = true;
            vj["initialized"] = false;
            vj["error"] = verr;
        } else {
            vj["supported"] = true;
            vj["initialized"] = true;
            vj["device"] = vk.device().name;
            vj["driver"] = vk.device().driverName;
            vj["api_version"] = vk.device().apiVersion;
            vj["device_type"] = static_cast<int>(vk.device().deviceType);
            std::vector<float> gpu(n);
            // Vulkan evaluates the neural component only; for hybrid models the
            // parity reference is the CPU neural component (the host adds the
            // symbolic base on the CPU in production).
            std::vector<float> cpuNeural;
            const std::vector<float>* cpuCmp = &cpu;
            if (model.hasGraph() && model.hasNeural()) {
                cpuNeural.resize(n);
                model.neural().evalBatch(pts.data(), pts.size(), cpuNeural.data());
                cpuCmp = &cpuNeural;
            }
            std::string eerr;
            bool ok = true;
            for (int w = 0; w < 2 && ok; ++w) ok = vk.evaluate(model, pts.data(), pts.size(), gpu, &eerr);
            double bestGpu = 1e30;
            for (int r = 0; r < repeats && ok; ++r) {
                ok = vk.evaluate(model, pts.data(), pts.size(), gpu, &eerr);
                bestGpu = std::min(bestGpu, vk.lastDispatchMs());
            }
            if (!ok) {
                vj["error"] = eerr;
            } else {
                float maxAbs = 0.0f;
                double sumAbs = 0.0, sumSq = 0.0;
                for (int i = 0; i < n; ++i) {
                    const float diff = std::fabs(gpu[i] - (*cpuCmp)[i]);
                    maxAbs = std::max(maxAbs, diff);
                    sumAbs += diff;
                    sumSq += static_cast<double>(diff) * diff;
                }
                vj["gpu_best_ms"] = bestGpu;
                vj["gpu_us_per_point"] = bestGpu * 1000.0 / std::max(n, 1);
                vj["speedup_cpu_over_gpu"] = bestCpuNeural / std::max(bestGpu, 1e-9);
                vj["speedup_full_cpu_over_gpu"] = bestCpu / std::max(bestGpu, 1e-9);
                vj["max_abs_diff_vs_cpu"] = maxAbs;
                vj["mean_abs_diff_vs_cpu"] = sumAbs / std::max(n, 1);
                vj["rmse_vs_cpu"] = std::sqrt(sumSq / std::max(n, 1));
            }
            vk.shutdown();
        }
        j["vulkan"] = vj;
    }
    // Conservative ray-marching timing on a fixed ray set (32 vertical rays).
    {
        const int nRays = std::max(1, std::atoi(argValue(argc, argv, "--march-rays", "32").c_str()));
        std::mt19937 mrng(seed + 99);
        std::uniform_real_distribution<float> mrx(b.min.x, b.max.x), mrz(b.min.z, b.max.z);
        std::vector<Vec3f> origins(nRays);
        std::vector<Vec3f> dirs(nRays, Vec3f{0.0f, -1.0f, 0.0f});
        for (int i = 0; i < nRays; ++i) origins[i] = Vec3f{mrx(mrng), b.max.y + 5.0f, mrz(mrng)};
        MarchSettings ms;
        ms.epsilon = 0.05f;
        ms.maxSteps = std::atoi(argValue(argc, argv, "--march-steps", "1200").c_str());
        ms.maxDistance = (b.max.y - b.min.y) * 1.1f;
        if (hasFlag(argc, argv, "--march-fallback")) {
            ms.fallbackAfterSteps = std::atoi(argValue(argc, argv, "--march-fallback-after", "16").c_str());
        }
        std::vector<double> timesMs;
        int hits = 0;
        const auto tw0 = std::chrono::steady_clock::now();
        for (int i = 0; i < nRays; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            MarchResult r = marchRay(model, origins[i], dirs[i], ms);
            const auto t1 = std::chrono::steady_clock::now();
            timesMs.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            if (r.hit) ++hits;
        }
        const double totalMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        std::vector<double> sorted = timesMs;
        std::sort(sorted.begin(), sorted.end());
        auto pct = [&](double p) {
            if (sorted.empty()) return 0.0;
            const size_t idx = std::min(sorted.size() - 1, static_cast<size_t>(p * (sorted.size() - 1)));
            return sorted[idx];
        };
        Json rj = Json::object();
        rj["rays"] = nRays;
        rj["hits"] = hits;
        rj["mean_ms_per_ray"] = totalMs / std::max(nRays, 1);
        rj["median_ms_per_ray"] = pct(0.5);
        rj["p95_ms_per_ray"] = pct(0.95);
        rj["max_ms_per_ray"] = sorted.empty() ? 0.0 : sorted.back();
        rj["throughput_rays_per_s"] = nRays * 1000.0 / std::max(totalMs, 1e-9);
        j["ray_march"] = rj;
    }
    std::printf("%s", j.dump(2).c_str());
    return 0;
}

int cmdOctreeBuild(int argc, char** argv) {
    if (argc < 3) return 1;
    Model model;
    std::string err;
    if (!model.load(argv[2], &err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    const std::string out = argValue(argc, argv, "--out");
    if (out.empty()) {
        std::fprintf(stderr, "error: --out required\n");
        return 1;
    }
    OctreeBuildSettings s;
    s.maxDepth = std::atoi(argValue(argc, argv, "--max-depth", "4").c_str());
    s.nodeBudget = std::atoi(argValue(argc, argv, "--budget", "1500").c_str());
    s.errorThreshold = std::strtof(argValue(argc, argv, "--threshold", "2.0").c_str(), nullptr);
    s.minLeafSize = std::strtof(argValue(argc, argv, "--min-leaf", "20").c_str(), nullptr);
    s.probeOrder = std::atoi(argValue(argc, argv, "--probes", "2").c_str());
    const auto field = [&model](const Vec3f& p) { return model.eval(p); };
    NeuralOctree oct;
    oct.setRepresentation(model.hasGraph() && model.hasNeural() ? "hybrid" : (model.hasGraph() ? "graph_ref" : "neural_ref"));
    oct.setLipschitz(model.lipschitzBound());
    const auto t0 = std::chrono::steady_clock::now();
    oct.buildAdaptive(field, model.bounds(), s);
    DedupStats ds = oct.deduplicateRepresentations(field);
    const auto t1 = std::chrono::steady_clock::now();
    std::string serr;
    const bool compactOut = hasFlag(argc, argv, "--compact");
    if (compactOut ? !oct.saveCompact(out, &serr) : !oct.save(out, &serr)) {
        std::fprintf(stderr, "error: %s\n", serr.c_str());
        return 1;
    }
    Json j = Json::object();
    j["model"] = argv[2];
    j["out"] = out;
    j["nodes"] = oct.nodeCount();
    j["leaves"] = oct.leafCount();
    j["max_depth"] = oct.maxDepthReached();
    j["build_ms"] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    j["compact"] = compactOut;
    j["dedup"] = Json::object();
    j["dedup"]["candidates"] = ds.candidates;
    j["dedup"]["merged"] = ds.merged;
    j["dedup"]["rejected_interior_mismatch"] = ds.rejectedInteriorMismatch;
    j["dedup"]["unique_representations"] = ds.uniqueRepresentations;
    j["dedup"]["max_merged_interior_difference"] = ds.maxMergedInteriorDifference;
    std::printf("%s", j.dump(2).c_str());
    return 0;
}

int cmdExportTable(int argc, char** argv) {
    if (argc < 3) return 1;
    const std::string out = argValue(argc, argv, "--out");
    if (out.empty()) {
        std::fprintf(stderr, "error: --out required\n");
        return 1;
    }
    NeuralOctree oct;
    std::string err;
    if (!oct.load(argv[2], &err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    float lip = std::strtof(argValue(argc, argv, "--lipschitz", std::to_string(oct.lipschitz()).c_str()).c_str(), nullptr);
    EngineTable table = buildEngineTable(oct, lip);
    if (!writeEngineTable(out, table, &err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    EngineTable check;
    if (!readEngineTable(out, check, &err)) {
        std::fprintf(stderr, "error: verification failed: %s\n", err.c_str());
        return 1;
    }
    Json j = Json::object();
    j["octree"] = argv[2];
    j["out"] = out;
    j["octree_nodes"] = oct.nodeCount();
    j["table_nodes"] = static_cast<int>(table.nodes.size());
    j["roots"] = static_cast<int>(table.roots.size());
    j["node_record_bytes"] = static_cast<int>(sizeof(RaymarchNodeRecord));
    j["root_record_bytes"] = static_cast<int>(sizeof(RaymarchRootRecord));
    j["verified"] = true;
    std::printf("%s", j.dump(2).c_str());
    return 0;
}

int cmdEvalOctree(int argc, char** argv) {
    if (argc < 3) return 1;
    NeuralOctree oct;
    std::string err;
    if (!oct.load(argv[2], &err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    const std::string pointsFile = argValue(argc, argv, "--points");
    const std::string outFile = argValue(argc, argv, "--out");
    std::vector<Vec3f> pts;
    if (!pointsFile.empty()) {
        std::ifstream in(pointsFile);
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            for (char& c : line) if (c == ',') c = ' ';
            std::istringstream ss(line);
            Vec3f p;
            if (ss >> p.x >> p.y >> p.z) pts.push_back(p);
        }
    } else {
        const int n = std::atoi(argValue(argc, argv, "--random", "256").c_str());
        const unsigned seed = static_cast<unsigned>(std::atoi(argValue(argc, argv, "--seed", "0").c_str()));
        std::mt19937 rng(seed);
        const Box3f b = oct.domain();
        std::uniform_real_distribution<float> ux(b.min.x, b.max.x), uy(b.min.y, b.max.y), uz(b.min.z, b.max.z);
        for (int i = 0; i < n; ++i) pts.push_back(Vec3f{ux(rng), uy(rng), uz(rng)});
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> vals(pts.size());
    oct.evalTrilinearBatch(pts.data(), pts.size(), vals.data());
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!outFile.empty()) {
        std::ofstream out(outFile);
        out.precision(9);
        for (size_t i = 0; i < pts.size(); ++i)
            out << pts[i].x << " " << pts[i].y << " " << pts[i].z << " " << vals[i] << "\n";
    }
    Json j = Json::object();
    j["octree"] = argv[2];
    j["nodes"] = oct.nodeCount();
    j["leaves"] = oct.leafCount();
    j["points"] = static_cast<int>(pts.size());
    j["eval_ms"] = ms;
    j["us_per_point"] = pts.empty() ? 0.0 : ms * 1000.0 / static_cast<double>(pts.size());
    if (!vals.empty()) {
        int finite = 0;
        for (float v : vals) if (std::isfinite(v)) ++finite;
        j["finite_values"] = finite;
        j["first"] = vals[0];
    }
    std::printf("%s", j.dump(2).c_str());
    return 0;
}

void usage() {
    std::printf(
        "tsl-run %s - neural-sdf native runtime\n"
        "Usage:\n"
        "  tsl-run eval <model.tslm> (--points file | --random N [--seed S]) [--out file]\n"
        "  tsl-run march <model.tslm> --origin x,y,z --dir dx,dy,dz [--epsilon 0.05] [--cell-size M --certified-local] [--naive]\n"
        "  tsl-run bench <model.tslm> [--points N] [--repeats R] [--vulkan] [--device-name NAME]\n"
        "  tsl-run octree-build <model.tslm> --out file.tslo [--max-depth D] [--threshold T] [--budget B] [--compact]\n"
        "  tsl-run export-table file.tslo --out file.tslt [--lipschitz L]\n"
        "  tsl-run eval-octree file.tslo (--points file | --random N [--seed S]) [--out file]\n"
        "  tsl-run vulkan-info\n",
        kProjectVersion);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        usage();
        return 1;
    }
    const std::string cmd = argv[1];
    if (cmd == "eval") return cmdEval(argc, argv);
    if (cmd == "march") return cmdMarch(argc, argv);
    if (cmd == "bench") return cmdBench(argc, argv);
    if (cmd == "octree-build") return cmdOctreeBuild(argc, argv);
    if (cmd == "export-table") return cmdExportTable(argc, argv);
    if (cmd == "eval-octree") return cmdEvalOctree(argc, argv);
    if (cmd == "vulkan-info") return cmdVulkanInfo();
    if (cmd == "--version" || cmd == "version") {
        std::printf("tsl-run %s\n", kProjectVersion);
        return 0;
    }
    usage();
    return 1;
}
