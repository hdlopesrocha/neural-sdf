#include "src/runtime/OctreeBridge.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <queue>

#include "src/core/Sha256.hpp"

namespace tsl {

namespace {
constexpr uint32_t kTableVersion = 1;

void appendPod(std::vector<uint8_t>& out, const void* data, size_t size) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    out.insert(out.end(), p, p + size);
}
}  // namespace

EngineTable buildEngineTable(const NeuralOctree& octree, float lipschitzBound) {
    EngineTable table;
    const auto& oct = octree.nodes();
    table.totalOctreeNodes = static_cast<uint32_t>(oct.size());
    if (oct.empty()) return table;
    const float invL = 1.0f / std::max(lipschitzBound, 1e-3f);
    // Root must be a surface node for the shader to descend it.
    if (NeuralOctree::spaceType(oct[0].corners) != 1) return table;

    auto makeRecord = [&](const NeuralOctreeNode& n) {
        RaymarchNodeRecord rec{};
        for (int c = 0; c < 8; ++c) rec.sdf[c] = n.corners[c];
        for (int i = 0; i < 3; ++i) rec.cubeMin[i] = n.cube.min[i];
        rec.cubeSize = n.cube.size().x;
        rec.meta[0] = static_cast<int32_t>(n.loD);
        rec.meta[1] = 0;
        rec.meta[2] = 0;
        rec.meta[3] = n.leaf() ? 1 : 0;
        rec.hsv0[0] = 0.0f; rec.hsv0[1] = 0.5f; rec.hsv0[2] = 0.5f; rec.hsv0[3] = 0.0f;
        rec.hsv1[0] = 0.0f; rec.hsv1[1] = 0.0f; rec.hsv1[2] = invL; rec.hsv1[3] = 0.0f;
        return rec;
    };

    table.nodes.push_back(makeRecord(oct[0]));
    std::queue<std::pair<int, int>> pending;  // (octree index, table index)
    pending.push({0, 0});
    while (!pending.empty()) {
        auto [octIdx, tableIdx] = pending.front();
        pending.pop();
        const NeuralOctreeNode& node = oct[octIdx];
        if (node.leaf()) continue;
        int types[8];
        int surfaceSlots = 0;
        uint32_t typeBits = 0;
        uint32_t childMask = 0;
        for (int s = 0; s < 8; ++s) {
            const int child = node.children[s];
            if (child < 0) {
                types[s] = 0;
            } else {
                types[s] = NeuralOctree::spaceType(oct[child].corners);
            }
            if (types[s] == 1) ++surfaceSlots;
            else typeBits |= (static_cast<uint32_t>(types[s]) & 3u) << (16 + s * 2);
        }
        if (surfaceSlots == 0) {
            table.nodes[tableIdx].meta[3] |= static_cast<int32_t>(typeBits);
            // no stored children: keep childBase 0 and mask 0 (leaf flag stays clear)
            continue;
        }
        const int childBase = static_cast<int>(table.nodes.size());
        for (int s = 0; s < 8; ++s) {
            if (types[s] != 1) continue;
            const int child = node.children[s];
            table.nodes.push_back(makeRecord(oct[child]));
            childMask |= (1u << s);
            pending.push({child, childBase + static_cast<int>(table.nodes.size()) - childBase - 1});
        }
        table.nodes[tableIdx].meta[1] = childBase;
        table.nodes[tableIdx].meta[3] |= static_cast<int32_t>(typeBits);
        table.nodes[tableIdx].hsv1[3] = static_cast<float>(childMask);
    }
    table.surfaceNodeCount = static_cast<uint32_t>(table.nodes.size());

    RaymarchRootRecord root{};
    root.nodeIndex = 0;
    root.layerId = 0;
    root.kind = 0;
    root.pad = 0;
    float mn[3] = {1e30f, 1e30f, 1e30f};
    float mx[3] = {-1e30f, -1e30f, -1e30f};
    for (const auto& rec : table.nodes) {
        for (int a = 0; a < 3; ++a) {
            mn[a] = std::min(mn[a], rec.cubeMin[a]);
            mx[a] = std::max(mx[a], rec.cubeMin[a] + rec.cubeSize);
        }
    }
    for (int a = 0; a < 3; ++a) {
        root.surfaceMin[a] = mn[a];
        root.surfaceMax[a] = mx[a];
    }
    root.surfaceMin[3] = 0.0f;
    root.surfaceMax[3] = 0.0f;
    table.roots.push_back(root);
    return table;
}

bool writeEngineTable(const std::string& path, const EngineTable& table, std::string* error) {
    std::vector<uint8_t> out;
    appendPod(out, "TSLT", 4);
    appendPod(out, &kTableVersion, sizeof(kTableVersion));
    const uint32_t nodeCount = static_cast<uint32_t>(table.nodes.size());
    const uint32_t rootCount = static_cast<uint32_t>(table.roots.size());
    const uint32_t reserved = 0;
    appendPod(out, &nodeCount, 4);
    appendPod(out, &rootCount, 4);
    appendPod(out, &reserved, 4);
    if (!table.nodes.empty()) appendPod(out, table.nodes.data(), table.nodes.size() * sizeof(RaymarchNodeRecord));
    if (!table.roots.empty()) appendPod(out, table.roots.data(), table.roots.size() * sizeof(RaymarchRootRecord));
    Sha256::Digest digest = Sha256::hash(out.data(), out.size());
    out.insert(out.end(), digest.begin(), digest.end());
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        if (error) *error = "cannot write table: " + path;
        return false;
    }
    f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    return static_cast<bool>(f);
}

bool readEngineTable(const std::string& path, EngineTable& table, std::string* error) {
    auto fail = [&](const std::string& msg) {
        if (error) *error = msg;
        return false;
    };
    std::ifstream in(path, std::ios::binary);
    if (!in) return fail("cannot open table: " + path);
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (raw.size() < 20 + 32) return fail("table file too small");
    if (std::memcmp(raw.data(), "TSLT", 4) != 0) return fail("bad table magic");
    uint32_t version = 0, nodeCount = 0, rootCount = 0;
    std::memcpy(&version, raw.data() + 4, 4);
    std::memcpy(&nodeCount, raw.data() + 8, 4);
    std::memcpy(&rootCount, raw.data() + 12, 4);
    if (version != kTableVersion) return fail("unsupported table version");
    const size_t body = raw.size() - 32;
    Sha256::Digest digest;
    {
        Sha256 h;
        h.update(raw.data(), body);
        digest = h.finalize();
    }
    if (std::memcmp(digest.data(), raw.data() + body, 32) != 0) return fail("table checksum mismatch");
    const size_t expected = 20 + static_cast<size_t>(nodeCount) * sizeof(RaymarchNodeRecord) +
                            static_cast<size_t>(rootCount) * sizeof(RaymarchRootRecord);
    if (expected != body) return fail("table size mismatch");
    table.nodes.resize(nodeCount);
    table.roots.resize(rootCount);
    if (nodeCount) std::memcpy(table.nodes.data(), raw.data() + 20, nodeCount * sizeof(RaymarchNodeRecord));
    if (rootCount)
        std::memcpy(table.roots.data(), raw.data() + 20 + nodeCount * sizeof(RaymarchNodeRecord),
                    rootCount * sizeof(RaymarchRootRecord));
    table.surfaceNodeCount = nodeCount;
    return true;
}

}  // namespace tsl
