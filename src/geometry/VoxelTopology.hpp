#pragma once

// Voxel topology metrics on a 3D occupancy grid (true = inside solid).
// - solid connected components under 6-connectivity
// - empty regions under 6-connectivity: those touching the grid boundary are
//   "outside", the rest are enclosed cavities
// - Euler characteristic of the occupied cubical complex (V - E + F - C)
// - tunnel/handle count beta1 = beta0 + beta2 - chi (interpreted for a solid
//   whose boundary is a closed surface and whose occupied complex is a
//   deformation retract of the solid).
// The same algorithm is implemented in python/terrain_learning/topology.

#include <cstdint>
#include <vector>

namespace tsl {

struct TopologyStats {
    int nx = 0, ny = 0, nz = 0;
    int solidVoxels = 0;
    int components = 0;
    int cavities = 0;
    int outsideEmptyComponents = 0;
    int eulerCharacteristic = 0;
    int tunnels = 0;  // beta1 = components + cavities - euler
    int largestComponentVoxels = 0;
};

TopologyStats analyzeTopology(const std::vector<uint8_t>& occupancy, int nx, int ny, int nz);

}  // namespace tsl
