#pragma once

// Engine-compatible octree raymarch table bridge.
//
// Converts a NeuralOctree (or a Model sampled into an adaptive octree) into
// the exact record layouts consumed by the existing Vulkan engine's raymarch
// shaders:
//   RaymarchNodeRecord: 96 bytes, mirror of OctreeRaymarchNode /
//     RaymarchNode in shaders/includes/octree/RaymarchNodeRecord.glsl
//   RaymarchRootRecord: 48 bytes, mirror of OctreeRaymarchRoot / RaymarchRoot
// The engine itself is not modified; the table is written to a documented
// binary file that an isolated engine-side loader can consume.
//
// Record semantics preserved:
//   - corners indexed bit2=x, bit1=y, bit0=z (sdf0 = x=0 face, sdf1 = x=1)
//   - surface nodes only, children stored contiguously from meta.y (childBase)
//     with an 8-bit presence mask in hsv1.w resolved by popcount
//   - non-surface child types packed two bits per slot at flags bits 16..31
//   - hsv1.z carries 1 / Lipschitz bound
//   - leaf flag bit0; bits 8..15 pruned mask (always zero here)

#include <cstdint>
#include <string>
#include <vector>

#include "src/octree/NeuralOctree.hpp"

namespace tsl {

struct RaymarchNodeRecord {
    float sdf[8];        // sdf0 (0..3), sdf1 (4..7)
    float cubeMin[3];
    float cubeSize;
    int32_t meta[4];     // [0]=lod, [1]=childBase, [2]=brushIndex, [3]=flags
    float hsv0[4];       // hsv.xyz, textureType
    float hsv1[4];       // data.xy, 1/Lipschitz, childMask
};
static_assert(sizeof(RaymarchNodeRecord) == 96, "RaymarchNodeRecord must match the engine's 96-byte layout");

struct RaymarchRootRecord {
    uint32_t nodeIndex;
    int32_t layerId;
    uint32_t kind;       // 0 solid, 1 water
    uint32_t pad;
    float surfaceMin[4]; // xyz + unused
    float surfaceMax[4];
};
static_assert(sizeof(RaymarchRootRecord) == 48, "RaymarchRootRecord must match the engine's 48-byte layout");

struct EngineTable {
    std::vector<RaymarchNodeRecord> nodes;
    std::vector<RaymarchRootRecord> roots;
    uint32_t surfaceNodeCount = 0;
    uint32_t totalOctreeNodes = 0;
};

EngineTable buildEngineTable(const NeuralOctree& octree, float lipschitzBound);

// Binary file "TSLT": magic(4) version(u32) nodeCount(u32) rootCount(u32)
// reserved(u32), then node records, then root records, then SHA-256 of all
// preceding bytes.
bool writeEngineTable(const std::string& path, const EngineTable& table, std::string* error = nullptr);
bool readEngineTable(const std::string& path, EngineTable& table, std::string* error = nullptr);

}  // namespace tsl
