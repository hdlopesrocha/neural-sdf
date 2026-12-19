#include "src/octree/NeuralOctree.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <map>
#include <queue>
#include <set>
#include <unordered_map>

#include "src/core/Json.hpp"
#include "src/core/Sha256.hpp"
#include "src/core/Version.hpp"

namespace tsl {

namespace {

constexpr uint32_t kTsloVersion = 1;
constexpr uint32_t kTsloVersionCompact = 2;

inline int cornerIndex(int ix, int iy, int iz) { return (ix << 2) | (iy << 1) | iz; }

inline float trilinearCorners(const float c[8], float lx, float ly, float lz) {
    auto at = [&](int x, int y, int z) { return c[cornerIndex(x, y, z)]; };
    const float x00 = at(0, 0, 0) * (1 - lx) + at(1, 0, 0) * lx;
    const float x10 = at(0, 1, 0) * (1 - lx) + at(1, 1, 0) * lx;
    const float x01 = at(0, 0, 1) * (1 - lx) + at(1, 0, 1) * lx;
    const float x11 = at(0, 1, 1) * (1 - lx) + at(1, 1, 1) * lx;
    const float y0 = x00 * (1 - ly) + x10 * ly;
    const float y1 = x01 * (1 - ly) + x11 * ly;
    return y0 * (1 - lz) + y1 * lz;
}

template <typename T>
void appendPod(std::vector<uint8_t>& out, const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(T));
}

struct NodeRecord {
    float mn[3];
    float size;
    float corners[8];
    int32_t parent;
    int32_t firstChild;
    int32_t repKind;
    int32_t repRef;
    uint8_t childMask;
    uint8_t loD;
    uint8_t flags;
    uint8_t semantic;
    float error;
    float uncertainty;
    float sampleCount;
    float lipschitz;
    float centerValue;
    float reserved[2];
};
static_assert(sizeof(NodeRecord) == 96, "NeuralOctreeNodeRecord must stay 96 bytes");

struct CompactNodeRecord {
    float mn[3];
    float size;
    int32_t parent;
    int32_t firstChild;
    int32_t repKind;
    int32_t repRef;
    uint8_t childMask;
    uint8_t loD;
    uint8_t flags;
    uint8_t semantic;
    float error;
    float uncertainty;
    float sampleCount;
    float lipschitz;
    float centerValue;
    float reserved[2];
};
static_assert(sizeof(CompactNodeRecord) == 64, "compact TSLO node record must stay 64 bytes");

uint32_t readU32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

}  // namespace

void NeuralOctreeNode::computeCorners(const std::function<float(const Vec3f&)>& field) {
    for (int c = 0; c < 8; ++c) {
        const Vec3f p{cube.min.x + ((c >> 2) & 1) * cube.size().x,
                      cube.min.y + ((c >> 1) & 1) * cube.size().y,
                      cube.min.z + (c & 1) * cube.size().z};
        corners[c] = field(p);
    }
}

int NeuralOctree::spaceType(const float corners[8]) {
    bool hasPos = false, hasNeg = false;
    for (int i = 0; i < 8; ++i) {
        if (std::isnan(corners[i]) || std::isinf(corners[i])) continue;
        if (corners[i] >= 0.0f) hasPos = true;
        else hasNeg = true;
    }
    if (!hasPos && !hasNeg) return 0;
    if (hasPos && hasNeg) return 1;
    return hasPos ? 0 : 2;
}

void NeuralOctree::buildAdaptive(const std::function<float(const Vec3f&)>& field, const Box3f& domain,
                                 const OctreeBuildSettings& settings) {
    nodes_.clear();
    blocks_.clear();
    // The .tslo node record stores a single scalar size, so the octree domain
    // is the cubic box centred on the requested domain with the largest extent
    // (same convention as python/terrain_learning/lod/octree.py).
    {
        const Vec3f size = domain.size();
        const float side = std::max(size.x, std::max(size.y, size.z));
        const Vec3f center = domain.center();
        domain_.min = center - Vec3f{side * 0.5f, side * 0.5f, side * 0.5f};
        domain_.max = center + Vec3f{side * 0.5f, side * 0.5f, side * 0.5f};
    }
    NeuralOctreeNode root;
    root.cube = domain_;
    root.parent = -1;
    root.repKind = static_cast<int32_t>(RepresentationKind::NeuralRef);
    root.loD = static_cast<uint8_t>(settings.loD);
    root.computeCorners(field);
    nodes_.push_back(root);

    struct Analysis {
        float maxErr = 0.0f;
        float gradientVariation = 0.0f;
        float curvature = 0.0f;
        float centerValue = 0.0f;
        float featureImportance = 1.0f;
        bool certified = false;
        bool uncertain = false;
        bool signChange = false;
        bool feature = false;
        float priority = 0.0f;
    };
    const int P = std::max(1, settings.probeOrder);
    auto analyze = [&](int idx) -> Analysis {
        Analysis a;
        const NeuralOctreeNode node = nodes_[idx];
        const Vec3f size = node.cube.size();
        const float maxSize = std::max(size.x, std::max(size.y, size.z));
        bool hasPos = false, hasNeg = false;
        for (int c = 0; c < 8; ++c) {
            if (std::isfinite(node.corners[c])) {
                if (node.corners[c] >= 0.0f) hasPos = true; else hasNeg = true;
            }
        }
        for (int i = 1; i <= P; ++i) {
            for (int j = 1; j <= P; ++j) {
                for (int k = 1; k <= P; ++k) {
                    const float lx = static_cast<float>(i) / (P + 1);
                    const float ly = static_cast<float>(j) / (P + 1);
                    const float lz = static_cast<float>(k) / (P + 1);
                    const Vec3f p{node.cube.min.x + lx * size.x, node.cube.min.y + ly * size.y,
                                  node.cube.min.z + lz * size.z};
                    const float actual = field(p);
                    const float interp = trilinearCorners(node.corners, lx, ly, lz);
                    a.maxErr = std::max(a.maxErr, std::fabs(actual - interp));
                    if (std::isfinite(actual)) {
                        if (actual >= 0.0f) hasPos = true; else hasNeg = true;
                    }
                }
            }
        }
        const Vec3f center{node.cube.min.x + 0.5f * size.x, node.cube.min.y + 0.5f * size.y,
                           node.cube.min.z + 0.5f * size.z};
        a.centerValue = field(center);
        if (std::isfinite(a.centerValue)) {
            if (a.centerValue >= 0.0f) hasPos = true; else hasNeg = true;
        }
        a.signChange = hasPos && hasNeg;
        const float r = 0.5f * std::sqrt(3.0f) * maxSize;
        const bool Lvalid = settings.lipschitzValidated && std::isfinite(lipschitz_) && lipschitz_ > 0.0f;
        a.certified = Lvalid && std::isfinite(a.centerValue) &&
                      std::fabs(a.centerValue) > (1.0f + std::max(0.0f, settings.safetyMargin)) * lipschitz_ * r;
        a.uncertain = !a.signChange && !a.certified;
        // gradient variation and curvature proxy from corners
        if (maxSize > 0.0f) {
            bool finite = true;
            for (int c = 0; c < 8; ++c) finite = finite && std::isfinite(node.corners[c]);
            if (finite) {
                const float inv = 1.0f / maxSize;
                float gx[4], gy[4], gz[4];
                int q = 0;
                for (int y = 0; y < 2; ++y) for (int z = 0; z < 2; ++z)
                    gx[q++] = (node.corners[cornerIndex(1, y, z)] - node.corners[cornerIndex(0, y, z)]) * inv;
                q = 0;
                for (int x = 0; x < 2; ++x) for (int z = 0; z < 2; ++z)
                    gy[q++] = (node.corners[cornerIndex(x, 1, z)] - node.corners[cornerIndex(x, 0, z)]) * inv;
                q = 0;
                for (int x = 0; x < 2; ++x) for (int y = 0; y < 2; ++y)
                    gz[q++] = (node.corners[cornerIndex(x, y, 1)] - node.corners[cornerIndex(x, y, 0)]) * inv;
                auto range = [](const float v[4]) {
                    float mn = v[0], mx = v[0];
                    for (int i = 1; i < 4; ++i) { mn = std::min(mn, v[i]); mx = std::max(mx, v[i]); }
                    return mx - mn;
                };
                a.gradientVariation = std::max(range(gx), std::max(range(gy), range(gz)));
                float curv = 0.0f;
                for (int i = 0; i < 3; ++i) curv = std::max(curv, std::fabs(gx[i + 1] - gx[i]));
                for (int i = 0; i < 3; ++i) curv = std::max(curv, std::fabs(gy[i + 1] - gy[i]));
                for (int i = 0; i < 3; ++i) curv = std::max(curv, std::fabs(gz[i + 1] - gz[i]));
                a.curvature = curv;
            } else {
                a.gradientVariation = a.curvature = std::numeric_limits<float>::infinity();
            }
        }
        if (!settings.featurePoints.empty() && settings.featureWeight > 0.0f) {
            float dmin = std::numeric_limits<float>::infinity();
            for (const auto& fp : settings.featurePoints) dmin = std::min(dmin, length(center - fp));
            const float radius = std::max(settings.featureRadius, 0.25f * maxSize);
            a.featureImportance = 1.0f + settings.featureWeight * std::exp(-dmin / std::max(radius, 1e-9f));
            a.feature = a.featureImportance > 1.05f;
        }
        nodes_[idx].error = a.maxErr;
        nodes_[idx].centerValue = a.centerValue;
        nodes_[idx].lipschitz = Lvalid ? lipschitz_ : 0.0f;
        nodes_[idx].uncertainty = a.uncertain ? 1.0f : (a.certified ? 0.0f : 0.25f);
        nodes_[idx].sampleCount = static_cast<float>(8 + P * P * P + 1);
        nodes_[idx].flags &= static_cast<uint8_t>(~(kOctFlagCertifiedEmpty | kOctFlagUncertain |
                                                    kOctFlagSurfaceContaining | kOctFlagFeature));
        if (a.certified) nodes_[idx].flags |= kOctFlagCertifiedEmpty;
        else if (a.signChange) nodes_[idx].flags |= kOctFlagSurfaceContaining;
        else nodes_[idx].flags |= kOctFlagUncertain;
        if (a.feature) {
            nodes_[idx].flags |= kOctFlagFeature;
            nodes_[idx].semantic = std::max<uint8_t>(nodes_[idx].semantic, 1);
        }
        const float errTerm = settings.adaptive ? a.maxErr / std::max(settings.errorThreshold, 1e-9f) : 1.0f;
        const float gradTerm = settings.gradientThreshold >= 0.0f && settings.gradientThreshold > 0.0f
                                   ? a.gradientVariation / settings.gradientThreshold : 0.0f;
        const float curvTerm = settings.curvatureThreshold >= 0.0f && settings.curvatureThreshold > 0.0f
                                   ? a.curvature / settings.curvatureThreshold : 0.0f;
        a.priority = errTerm + 0.75f * (a.featureImportance - 1.0f) + (a.uncertain ? 0.5f : 0.0f) +
                     0.5f * gradTerm + 0.25f * curvTerm + 0.1f * a.featureImportance;
        return a;
    };
    auto depthOf = [&](int idx) {
        int depth = 0;
        for (int p = nodes_[idx].parent; p >= 0; p = nodes_[p].parent) ++depth;
        return depth;
    };
    std::priority_queue<std::pair<float, int>> open;
    Analysis rootA = analyze(0);
    open.push({rootA.priority, 0});
    while (!open.empty() && static_cast<int>(nodes_.size()) < settings.nodeBudget) {
        const int idx = open.top().second;
        open.pop();
        if (idx < 0 || idx >= static_cast<int>(nodes_.size()) || !nodes_[idx].leaf()) continue;
        const NeuralOctreeNode node = nodes_[idx];
        const Vec3f size = node.cube.size();
        const float maxSize = std::max(size.x, std::max(size.y, size.z));
        const int depth = depthOf(idx);
        if (maxSize <= settings.minLeafSize || depth >= settings.maxDepth) continue;
        const Analysis a = analyze(idx);
        if (a.certified) continue;
        bool wantSplit;
        if (settings.adaptive) {
            const float feat = std::max(a.featureImportance, 1.0f);
            wantSplit = a.maxErr > settings.errorThreshold / feat;
            if (settings.gradientThreshold >= 0.0f && a.gradientVariation > settings.gradientThreshold / feat) wantSplit = true;
            if (settings.curvatureThreshold >= 0.0f && a.curvature > settings.curvatureThreshold / feat) wantSplit = true;
            if (settings.refineUncertain && a.uncertain) wantSplit = true;
        } else {
            wantSplit = (depth + 1 < settings.maxDepth);
        }
        if (!wantSplit) continue;
        if (static_cast<int>(nodes_.size()) + 8 > settings.nodeBudget) continue;
        const int base = static_cast<int>(nodes_.size());
        const Vec3f half = size * 0.5f;
        for (int c = 0; c < 8; ++c) {
            NeuralOctreeNode child;
            child.cube.min = Vec3f{node.cube.min.x + ((c >> 2) & 1) * half.x,
                                   node.cube.min.y + ((c >> 1) & 1) * half.y,
                                   node.cube.min.z + (c & 1) * half.z};
            child.cube.max = child.cube.min + half;
            child.parent = idx;
            child.repKind = node.repKind;
            child.repRef = node.repRef;
            child.loD = static_cast<uint8_t>(std::min<int>(settings.loD + 1, 255));
            child.computeCorners(field);
            nodes_[idx].children[c] = base + c;
            nodes_.push_back(child);
        }
        nodes_[idx].flags |= kOctFlagSubdivided;
        for (int c = 0; c < 8; ++c) {
            const int cidx = base + c;
            const Analysis childA = analyze(cidx);
            open.push({childA.priority, cidx});
        }
    }
    // analyze any remaining leaves for accurate flags/states
    for (size_t i = 0; i < nodes_.size(); ++i) {
        if (nodes_[i].leaf() && !(nodes_[i].flags & (kOctFlagCertifiedEmpty | kOctFlagUncertain | kOctFlagSurfaceContaining))) {
            analyze(static_cast<int>(i));
        }
    }
}

int NeuralOctree::leafCount() const {
    int n = 0;
    for (const auto& node : nodes_) if (node.leaf()) ++n;
    return n;
}

int NeuralOctree::maxDepthReached() const {
    int best = 0;
    for (const auto& node : nodes_) {
        int d = 0;
        for (int p = node.parent; p >= 0; p = nodes_[p].parent) ++d;
        best = std::max(best, d);
    }
    return best;
}

DedupStats NeuralOctree::deduplicateRepresentations(const std::function<float(const Vec3f&)>& field,
                                                    float cornerTolerance, float interiorTolerance) {
    DedupStats stats;
    struct RepEntry {
        int repRef;
        float corners[8];
        std::vector<float> signature;
        std::vector<uint8_t> occupancy;
    };
    std::vector<RepEntry> reps;
    std::set<int> alreadyShared;
    // Bucketed candidate lookup: hash the quantised corner vector; full
    // geometric verification decides merges (hash only proposes candidates).
    std::unordered_map<std::string, std::vector<size_t>> buckets;
    const float bucketStep = std::max(cornerTolerance * 4.0f, 1e-9f);
    auto bucketKey = [&](const float corners[8]) {
        std::string key(sizeof(int64_t) * 8, '\0');
        for (int c = 0; c < 8; ++c) {
            const int64_t q = static_cast<int64_t>(std::llround(corners[c] / bucketStep));
            std::memcpy(&key[static_cast<size_t>(c) * sizeof(int64_t)], &q, sizeof(q));
        }
        return key;
    };
    for (auto& node : nodes_) {
        if (!node.leaf()) continue;
        if (node.flags & 2u) continue;  // already shared
        ++stats.candidates;
        // Interior verification signature: 4x4x4 interior stencil values and
        // occupancy bits, plus corner-of-stencil occupancy topology (connected
        // components / transitions) to distinguish different interiors.
        const int S = 4;
        std::vector<float> sig;
        std::vector<uint8_t> occ;
        sig.reserve(S * S * S);
        occ.reserve(S * S * S);
        const Vec3f size = node.cube.size();
        for (int i = 0; i < S; ++i) {
            for (int j = 0; j < S; ++j) {
                for (int k = 0; k < S; ++k) {
                    const float lx = (i + 0.5f) / S, ly = (j + 0.5f) / S, lz = (k + 0.5f) / S;
                    const Vec3f p{node.cube.min.x + lx * size.x, node.cube.min.y + ly * size.y,
                                  node.cube.min.z + lz * size.z};
                    const float v = field(p);
                    sig.push_back(v);
                    occ.push_back(v < 0.0f ? 1 : 0);
                }
            }
        }
        // topology signature: count of negative cells and number of sign
        // transitions along the three stencil axes
        int negative = 0;
        int transitions = 0;
        for (size_t q = 0; q < occ.size(); ++q) negative += occ[q];
        auto idxOf = [&](int i, int j, int k) { return (i * S + j) * S + k; };
        for (int i = 0; i < S; ++i) {
            for (int j = 0; j < S; ++j) {
                for (int k = 0; k < S; ++k) {
                    const uint8_t o = occ[idxOf(i, j, k)];
                    if (i + 1 < S && occ[idxOf(i + 1, j, k)] != o) ++transitions;
                    if (j + 1 < S && occ[idxOf(i, j + 1, k)] != o) ++transitions;
                    if (k + 1 < S && occ[idxOf(i, j, k + 1)] != o) ++transitions;
                }
            }
        }
        bool cornersMatch = false;
        int matchRep = -1;
        const std::string bucketKeyValue = bucketKey(node.corners);
        auto bit = buckets.find(bucketKeyValue);
        static const std::vector<size_t> kEmptyBucket;
        const std::vector<size_t>& candidates = (bit == buckets.end()) ? kEmptyBucket : bit->second;
        for (size_t r : candidates) {
            ++stats.bucketLookups;
            bool cm = true;
            for (int c = 0; c < 8; ++c) {
                if (std::fabs(reps[r].corners[c] - node.corners[c]) > cornerTolerance) { cm = false; break; }
            }
            if (!cm) continue;
            cornersMatch = true;
            // interior verification
            float maxDiff = 0.0f;
            for (size_t q = 0; q < sig.size(); ++q) maxDiff = std::max(maxDiff, std::fabs(sig[q] - reps[r].signature[q]));
            int repNeg = 0, repTrans = 0;
            const int S2 = 4;
            auto ridx = [&](int i, int j, int k) { return (i * S2 + j) * S2 + k; };
            for (size_t q = 0; q < reps[r].occupancy.size(); ++q) repNeg += reps[r].occupancy[q];
            for (int i = 0; i < S2; ++i) {
                for (int j = 0; j < S2; ++j) {
                    for (int k = 0; k < S2; ++k) {
                        const uint8_t o = reps[r].occupancy[ridx(i, j, k)];
                        if (i + 1 < S2 && reps[r].occupancy[ridx(i + 1, j, k)] != o) ++repTrans;
                        if (j + 1 < S2 && reps[r].occupancy[ridx(i, j + 1, k)] != o) ++repTrans;
                        if (k + 1 < S2 && reps[r].occupancy[ridx(i, j, k + 1)] != o) ++repTrans;
                    }
                }
            }
            const bool topologyMatch = (negative == repNeg) && (transitions == repTrans);
            if (maxDiff <= interiorTolerance && topologyMatch) {
                matchRep = reps[r].repRef;
                stats.maxMergedInteriorDifference = std::max(stats.maxMergedInteriorDifference, static_cast<double>(maxDiff));
                break;
            }
        }
        if (matchRep >= 0) {
            node.repRef = matchRep;
            node.flags |= 2u;
            ++stats.merged;
        } else {
            if (cornersMatch) ++stats.rejectedInteriorMismatch;
            const int newRef = static_cast<int>(reps.size());
            RepEntry e;
            e.repRef = newRef;
            for (int c = 0; c < 8; ++c) e.corners[c] = node.corners[c];
            e.signature = std::move(sig);
            e.occupancy = std::move(occ);
            reps.push_back(std::move(e));
            buckets[bucketKeyValue].push_back(static_cast<size_t>(newRef));
            node.repRef = newRef;
        }
    }
    stats.uniqueRepresentations = static_cast<int>(reps.size());
    stats.buckets = static_cast<int>(buckets.size());
    return stats;
}

bool NeuralOctree::save(const std::string& path, std::string* error) const {
    if (nodes_.empty()) {
        if (error) *error = "cannot save an empty octree";
        return false;
    }
    Json header = Json::object();
    header["format"] = "TSLO";
    header["version"] = static_cast<int>(kTsloVersion);
    header["representation"] = representation_;
    header["lipschitz"] = lipschitz_;
    header["node_count"] = static_cast<int>(nodes_.size());
    Json dmin = Json::array(), dmax = Json::array();
    for (int i = 0; i < 3; ++i) {
        dmin.push(domain_.min[i]);
        dmax.push(domain_.max[i]);
    }
    header["domain_min"] = dmin;
    header["domain_max"] = dmax;
    // Node record vector: children stored in the 8 slots as indices (-1 for none).
    // firstChild is set to the smallest child index when all present, else -1.
    std::vector<uint8_t> out;
    std::string headerText = header.dump(-1);
    uint32_t headerLen = static_cast<uint32_t>(headerText.size());
    out.insert(out.end(), {'T', 'S', 'L', 'O'});
    appendPod<uint32_t>(out, kTsloVersion);
    appendPod<uint32_t>(out, 0u);
    appendPod<uint32_t>(out, headerLen);
    out.insert(out.end(), headerText.begin(), headerText.end());
    for (const auto& node : nodes_) {
        NodeRecord rec{};
        for (int i = 0; i < 3; ++i) rec.mn[i] = node.cube.min[i];
        rec.size = node.cube.size().x;
        for (int c = 0; c < 8; ++c) rec.corners[c] = node.corners[c];
        rec.parent = node.parent;
        rec.firstChild = node.children[0];
        uint8_t mask = 0;
        for (int c = 0; c < 8; ++c) if (node.children[c] >= 0) mask |= static_cast<uint8_t>(1u << c);
        rec.childMask = mask;
        rec.repKind = node.repKind;
        rec.repRef = node.repRef;
        rec.loD = node.loD;
        rec.flags = node.flags;
        rec.semantic = node.semantic;
        rec.error = node.error;
        rec.uncertainty = node.uncertainty;
        rec.sampleCount = node.sampleCount;
        rec.lipschitz = node.lipschitz;
        rec.centerValue = node.centerValue;
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&rec);
        out.insert(out.end(), p, p + sizeof(rec));
    }
    for (const auto& node : nodes_) {
        for (int c = 0; c < 8; ++c) appendPod<int32_t>(out, node.children[c]);
    }
    Sha256::Digest digest = Sha256::hash(out.data(), out.size());
    out.insert(out.end(), digest.begin(), digest.end());
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        if (error) *error = "cannot write " + path;
        return false;
    }
    f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    return static_cast<bool>(f);
}

bool NeuralOctree::saveCompact(const std::string& path, std::string* error) const {
    if (nodes_.empty()) {
        if (error) *error = "cannot save an empty octree";
        return false;
    }
    const int n = static_cast<int>(nodes_.size());
    auto isSharedLeaf = [&](int i) {
        return nodes_[static_cast<size_t>(i)].leaf() && (nodes_[static_cast<size_t>(i)].flags & 2u) != 0;
    };
    std::vector<int> uniqueLeaves;
    for (int i = 0; i < n; ++i) {
        if (nodes_[static_cast<size_t>(i)].leaf() && !isSharedLeaf(i)) uniqueLeaves.push_back(i);
    }
    std::vector<std::array<float, 8>> table;
    std::map<int, int> entryOfNode;
    for (int i = 0; i < n; ++i) {
        if (isSharedLeaf(i)) continue;
        const NeuralOctreeNode& node = nodes_[static_cast<size_t>(i)];
        const float sz = std::max(node.cube.size().x, 1e-12f);
        std::array<float, 8> e{};
        for (int c = 0; c < 8; ++c) e[static_cast<size_t>(c)] = node.corners[c] / sz;
        entryOfNode[i] = static_cast<int>(table.size());
        table.push_back(e);
    }
    std::vector<std::pair<int, std::array<float, 8>>> overrides;
    for (int i = 0; i < n; ++i) {
        if (!isSharedLeaf(i)) continue;
        const NeuralOctreeNode& node = nodes_[static_cast<size_t>(i)];
        const int rr = node.repRef;
        bool needOverride = rr < 0 || rr >= static_cast<int>(uniqueLeaves.size());
        if (!needOverride) {
            const int repNode = uniqueLeaves[static_cast<size_t>(rr)];
            const int entry = entryOfNode[repNode];
            const float sz = std::max(node.cube.size().x, 1e-12f);
            for (int c = 0; c < 8; ++c) {
                const float approx = table[static_cast<size_t>(entry)][static_cast<size_t>(c)] * sz;
                const float tol = 1e-5f * std::max(1.0f, sz);
                if (std::fabs(approx - node.corners[c]) > tol) { needOverride = true; break; }
            }
        }
        if (needOverride) {
            std::array<float, 8> cc{};
            for (int c = 0; c < 8; ++c) cc[static_cast<size_t>(c)] = node.corners[c];
            overrides.emplace_back(i, cc);
        }
    }
    Json header = Json::object();
    header["format"] = "TSLO";
    header["version"] = static_cast<int>(kTsloVersionCompact);
    header["compact"] = true;
    header["representation"] = representation_;
    header["lipschitz"] = lipschitz_;
    header["node_count"] = n;
    header["representation_count"] = static_cast<int>(table.size());
    header["corner_override_count"] = static_cast<int>(overrides.size());
    Json dmin = Json::array(), dmax = Json::array();
    for (int i = 0; i < 3; ++i) {
        dmin.push(domain_.min[i]);
        dmax.push(domain_.max[i]);
    }
    header["domain_min"] = dmin;
    header["domain_max"] = dmax;
    std::vector<uint8_t> out;
    std::string headerText = header.dump(-1);
    const uint32_t headerLen = static_cast<uint32_t>(headerText.size());
    out.insert(out.end(), {'T', 'S', 'L', 'O'});
    appendPod<uint32_t>(out, kTsloVersionCompact);
    appendPod<uint32_t>(out, 0u);
    appendPod<uint32_t>(out, headerLen);
    out.insert(out.end(), headerText.begin(), headerText.end());
    for (const auto& node : nodes_) {
        CompactNodeRecord rec{};
        for (int i = 0; i < 3; ++i) rec.mn[i] = node.cube.min[i];
        rec.size = node.cube.size().x;
        rec.parent = node.parent;
        rec.firstChild = node.children[0];
        uint8_t mask = 0;
        for (int c = 0; c < 8; ++c) if (node.children[c] >= 0) mask |= static_cast<uint8_t>(1u << c);
        rec.childMask = mask;
        rec.repKind = node.repKind;
        rec.repRef = node.repRef;
        rec.loD = node.loD;
        rec.flags = node.flags;
        rec.semantic = node.semantic;
        rec.error = node.error;
        rec.uncertainty = node.uncertainty;
        rec.sampleCount = node.sampleCount;
        rec.lipschitz = node.lipschitz;
        rec.centerValue = node.centerValue;
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&rec);
        out.insert(out.end(), p, p + sizeof(rec));
    }
    for (const auto& node : nodes_) {
        for (int c = 0; c < 8; ++c) appendPod<int32_t>(out, node.children[c]);
    }
    for (const auto& e : table) {
        for (int c = 0; c < 8; ++c) appendPod<float>(out, e[static_cast<size_t>(c)]);
    }
    for (const auto& ov : overrides) {
        appendPod<int32_t>(out, ov.first);
        for (int c = 0; c < 8; ++c) appendPod<float>(out, ov.second[static_cast<size_t>(c)]);
    }
    Sha256::Digest digest = Sha256::hash(out.data(), out.size());
    out.insert(out.end(), digest.begin(), digest.end());
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        if (error) *error = "cannot write " + path;
        return false;
    }
    f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    return static_cast<bool>(f);
}

bool NeuralOctree::load(const std::string& path, std::string* error) {
    auto fail = [&](const std::string& msg) {
        if (error) *error = msg;
        return false;
    };
    std::ifstream in(path, std::ios::binary);
    if (!in) return fail("cannot open octree file: " + path);
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (raw.size() < 16 + 32) return fail("TSLO file too small");
    if (std::memcmp(raw.data(), "TSLO", 4) != 0) return fail("bad TSLO magic");
    const uint32_t version = readU32(raw.data() + 4);
    if (version != kTsloVersion && version != kTsloVersionCompact) return fail("unsupported TSLO version");
    const uint32_t headerLen = readU32(raw.data() + 12);
    const size_t bodyLen = raw.size() - 32;
    Sha256::Digest digest;
    {
        Sha256 h;
        h.update(raw.data(), bodyLen);
        digest = h.finalize();
    }
    if (std::memcmp(digest.data(), raw.data() + bodyLen, 32) != 0) return fail("TSLO checksum mismatch");
    if (headerLen == 0 || 16 + static_cast<size_t>(headerLen) > bodyLen) return fail("TSLO header out of bounds");
    Json header;
    std::string perr;
    if (!Json::parse(std::string_view(reinterpret_cast<const char*>(raw.data() + 16), headerLen), header, &perr))
        return fail("invalid TSLO header: " + perr);
    if (header["node_count"].asInt(0) <= 0) return fail("TSLO node_count invalid");
    const int count = header["node_count"].asInt();
    size_t pos = 16 + headerLen;
    nodes_.assign(static_cast<size_t>(count), NeuralOctreeNode{});
    if (version == kTsloVersion) {
        const size_t recordsEnd = pos + static_cast<size_t>(count) * sizeof(NodeRecord);
        const size_t childrenEnd = recordsEnd + static_cast<size_t>(count) * 8 * sizeof(int32_t);
        if (childrenEnd > bodyLen) return fail("TSLO payload truncated");
        for (int i = 0; i < count; ++i) {
            NodeRecord rec{};
            std::memcpy(&rec, raw.data() + pos, sizeof(rec));
            pos += sizeof(rec);
            NeuralOctreeNode node;
            node.cube.min = Vec3f{rec.mn[0], rec.mn[1], rec.mn[2]};
            node.cube.max = node.cube.min + Vec3f{rec.size, rec.size, rec.size};
            for (int c = 0; c < 8; ++c) node.corners[c] = rec.corners[c];
            node.parent = rec.parent;
            node.repKind = rec.repKind;
            node.repRef = rec.repRef;
            node.loD = rec.loD;
            node.flags = rec.flags;
            node.semantic = rec.semantic;
            node.error = rec.error;
            node.uncertainty = rec.uncertainty;
            node.sampleCount = rec.sampleCount;
            node.lipschitz = rec.lipschitz;
            node.centerValue = rec.centerValue;
            nodes_[static_cast<size_t>(i)] = node;
        }
        for (int i = 0; i < count; ++i) {
            for (int c = 0; c < 8; ++c) {
                int32_t child = -1;
                std::memcpy(&child, raw.data() + pos, sizeof(child));
                pos += sizeof(child);
                nodes_[static_cast<size_t>(i)].children[c] = child;
            }
        }
    } else {
        // ---- compact v2: normalized corner table + shared leaf references ----
        const int R = header["representation_count"].asInt(-1);
        const int O = header["corner_override_count"].asInt(0);
        if (R < 0 || O < 0 || R > count) return fail("compact TSLO representation counts invalid");
        const size_t needed = static_cast<size_t>(count) * sizeof(CompactNodeRecord) +
                              static_cast<size_t>(count) * 8 * sizeof(int32_t) +
                              static_cast<size_t>(R) * 8 * sizeof(float) +
                              static_cast<size_t>(O) * (sizeof(int32_t) + 8 * sizeof(float));
        if (pos + needed != bodyLen) return fail("compact TSLO payload size mismatch");
        for (int i = 0; i < count; ++i) {
            CompactNodeRecord rec{};
            std::memcpy(&rec, raw.data() + pos, sizeof(rec));
            pos += sizeof(rec);
            NeuralOctreeNode node;
            node.cube.min = Vec3f{rec.mn[0], rec.mn[1], rec.mn[2]};
            node.cube.max = node.cube.min + Vec3f{rec.size, rec.size, rec.size};
            for (int c = 0; c < 8; ++c) node.corners[c] = 0.0f;
            node.parent = rec.parent;
            node.repKind = rec.repKind;
            node.repRef = rec.repRef;
            node.loD = rec.loD;
            node.flags = rec.flags;
            node.semantic = rec.semantic;
            node.error = rec.error;
            node.uncertainty = rec.uncertainty;
            node.sampleCount = rec.sampleCount;
            node.lipschitz = rec.lipschitz;
            node.centerValue = rec.centerValue;
            nodes_[static_cast<size_t>(i)] = node;
        }
        for (int i = 0; i < count; ++i) {
            for (int c = 0; c < 8; ++c) {
                int32_t child = -1;
                std::memcpy(&child, raw.data() + pos, sizeof(child));
                pos += sizeof(child);
                nodes_[static_cast<size_t>(i)].children[c] = child;
            }
        }
        std::vector<std::array<float, 8>> table(static_cast<size_t>(R));
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < 8; ++c) {
                float v = 0.0f;
                std::memcpy(&v, raw.data() + pos, sizeof(v));
                pos += sizeof(v);
                table[static_cast<size_t>(r)][static_cast<size_t>(c)] = v;
            }
        }
        std::map<int, std::array<float, 8>> overrides;
        for (int o = 0; o < O; ++o) {
            int32_t nodeIdx = -1;
            std::memcpy(&nodeIdx, raw.data() + pos, sizeof(nodeIdx));
            pos += sizeof(nodeIdx);
            if (nodeIdx < 0 || nodeIdx >= count) return fail("compact TSLO override index out of range");
            std::array<float, 8> cc{};
            for (int c = 0; c < 8; ++c) {
                std::memcpy(&cc[static_cast<size_t>(c)], raw.data() + pos, sizeof(float));
                pos += sizeof(float);
            }
            overrides[nodeIdx] = cc;
        }
        auto isSharedLeaf = [&](int i) {
            const NeuralOctreeNode& n = nodes_[static_cast<size_t>(i)];
            return n.leaf() && (n.flags & 2u) != 0;
        };
        std::vector<int> uniqueLeaves;
        for (int i = 0; i < count; ++i) {
            if (nodes_[static_cast<size_t>(i)].leaf() && !isSharedLeaf(i)) uniqueLeaves.push_back(i);
        }
        std::map<int, int> entryOfNode;
        int nextEntry = 0;
        for (int i = 0; i < count; ++i) {
            if (isSharedLeaf(i)) continue;
            if (nextEntry >= R) return fail("compact TSLO corner table too small");
            entryOfNode[i] = nextEntry;
            const float sz = std::max(nodes_[static_cast<size_t>(i)].cube.size().x, 1e-12f);
            for (int c = 0; c < 8; ++c)
                nodes_[static_cast<size_t>(i)].corners[c] = table[static_cast<size_t>(nextEntry)][static_cast<size_t>(c)] * sz;
            ++nextEntry;
        }
        if (nextEntry != R) return fail("compact TSLO corner table count mismatch");
        for (int i = 0; i < count; ++i) {
            if (!isSharedLeaf(i)) {
                if (overrides.count(i)) return fail("compact TSLO override for non-shared node");
                continue;
            }
            if (overrides.count(i)) {
                for (int c = 0; c < 8; ++c)
                    nodes_[static_cast<size_t>(i)].corners[c] = overrides[i][static_cast<size_t>(c)];
                continue;
            }
            const int rr = nodes_[static_cast<size_t>(i)].repRef;
            if (rr < 0 || rr >= static_cast<int>(uniqueLeaves.size()))
                return fail("compact TSLO shared leaf invalid repRef");
            const int repNode = uniqueLeaves[static_cast<size_t>(rr)];
            const int entry = entryOfNode[repNode];
            const float sz = std::max(nodes_[static_cast<size_t>(i)].cube.size().x, 1e-12f);
            for (int c = 0; c < 8; ++c)
                nodes_[static_cast<size_t>(i)].corners[c] = table[static_cast<size_t>(entry)][static_cast<size_t>(c)] * sz;
        }
    }
    if (header["domain_min"].isArray() && header["domain_max"].isArray()) {
        for (int i = 0; i < 3; ++i) {
            domain_.min[i] = header["domain_min"].at(i).asFloat();
            domain_.max[i] = header["domain_max"].at(i).asFloat();
        }
    } else {
        domain_ = nodes_[0].cube;
    }
    representation_ = header["representation"].asString("neural_ref");
    lipschitz_ = header["lipschitz"].asFloat(1.0f);
    return true;
}

float NeuralOctree::evalTrilinear(const Vec3f& p) const {
    if (nodes_.empty()) return std::numeric_limits<float>::quiet_NaN();
    if (p.x < domain_.min.x - 1e-6f || p.x > domain_.max.x + 1e-6f ||
        p.y < domain_.min.y - 1e-6f || p.y > domain_.max.y + 1e-6f ||
        p.z < domain_.min.z - 1e-6f || p.z > domain_.max.z + 1e-6f)
        return std::numeric_limits<float>::quiet_NaN();
    int idx = 0;
    for (int step = 0; step < 64; ++step) {
        const NeuralOctreeNode& node = nodes_[static_cast<size_t>(idx)];
        if (node.leaf()) {
            const float side = node.cube.size().x;
            if (!(side > 0.0f)) return std::numeric_limits<float>::quiet_NaN();
            const float lx = std::clamp((p.x - node.cube.min.x) / side, 0.0f, 1.0f);
            const float ly = std::clamp((p.y - node.cube.min.y) / side, 0.0f, 1.0f);
            const float lz = std::clamp((p.z - node.cube.min.z) / side, 0.0f, 1.0f);
            return trilinearCorners(node.corners, lx, ly, lz);
        }
        const float hx = node.cube.min.x + 0.5f * node.cube.size().x;
        const float hy = node.cube.min.y + 0.5f * node.cube.size().y;
        const float hz = node.cube.min.z + 0.5f * node.cube.size().z;
        const int c = ((p.x >= hx) ? 4 : 0) | ((p.y >= hy) ? 2 : 0) | ((p.z >= hz) ? 1 : 0);
        const int child = node.children[c];
        if (child < 0 || child >= static_cast<int>(nodes_.size()))
            return std::numeric_limits<float>::quiet_NaN();
        idx = child;
    }
    return std::numeric_limits<float>::quiet_NaN();
}

void NeuralOctree::evalTrilinearBatch(const Vec3f* points, size_t count, float* out) const {
    for (size_t i = 0; i < count; ++i) out[i] = evalTrilinear(points[i]);
}

}  // namespace tsl
