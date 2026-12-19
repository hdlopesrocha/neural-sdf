#include "src/geometry/VoxelTopology.hpp"

#include <algorithm>
#include <queue>

namespace tsl {

namespace {
inline size_t idx(int x, int y, int z, int nx, int ny) {
    return (static_cast<size_t>(z) * ny + y) * nx + x;
}
}  // namespace

TopologyStats analyzeTopology(const std::vector<uint8_t>& occupancy, int nx, int ny, int nz) {
    TopologyStats s;
    s.nx = nx; s.ny = ny; s.nz = nz;
    if (nx <= 0 || ny <= 0 || nz <= 0) return s;
    const size_t n = static_cast<size_t>(nx) * ny * nz;
    if (occupancy.size() != n) return s;
    std::vector<uint8_t> visited(n, 0);

    auto inBounds = [&](int x, int y, int z) { return x >= 0 && y >= 0 && z >= 0 && x < nx && y < ny && z < nz; };
    const int dx[6] = {1, -1, 0, 0, 0, 0};
    const int dy[6] = {0, 0, 1, -1, 0, 0};
    const int dz[6] = {0, 0, 0, 0, 1, -1};

    // Solid components (6-connectivity).
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                const size_t start = idx(x, y, z, nx, ny);
                if (!occupancy[start]) continue;
                ++s.solidVoxels;
                if (visited[start]) continue;
                ++s.components;
                int count = 0;
                std::queue<int> q;
                q.push(static_cast<int>(start));
                visited[start] = 1;
                while (!q.empty()) {
                    const int cur = q.front(); q.pop();
                    ++count;
                    const int cx = cur % nx;
                    const int cy = (cur / nx) % ny;
                    const int cz = cur / (nx * ny);
                    for (int d = 0; d < 6; ++d) {
                        const int ax = cx + dx[d], ay = cy + dy[d], az = cz + dz[d];
                        if (!inBounds(ax, ay, az)) continue;
                        const size_t ni = idx(ax, ay, az, nx, ny);
                        if (occupancy[ni] && !visited[ni]) {
                            visited[ni] = 1;
                            q.push(static_cast<int>(ni));
                        }
                    }
                }
                s.largestComponentVoxels = std::max(s.largestComponentVoxels, count);
            }
        }
    }
    // Empty components (6-connectivity): outside vs enclosed cavities.
    std::fill(visited.begin(), visited.end(), 0);
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                const size_t start = idx(x, y, z, nx, ny);
                if (occupancy[start] || visited[start]) continue;
                bool touchesBoundary = false;
                std::queue<int> q;
                q.push(static_cast<int>(start));
                visited[start] = 1;
                while (!q.empty()) {
                    const int cur = q.front(); q.pop();
                    const int cx = cur % nx;
                    const int cy = (cur / nx) % ny;
                    const int cz = cur / (nx * ny);
                    if (cx == 0 || cy == 0 || cz == 0 || cx == nx - 1 || cy == ny - 1 || cz == nz - 1)
                        touchesBoundary = true;
                    for (int d = 0; d < 6; ++d) {
                        const int ax = cx + dx[d], ay = cy + dy[d], az = cz + dz[d];
                        if (!inBounds(ax, ay, az)) continue;
                        const size_t ni = idx(ax, ay, az, nx, ny);
                        if (!occupancy[ni] && !visited[ni]) {
                            visited[ni] = 1;
                            q.push(static_cast<int>(ni));
                        }
                    }
                }
                if (touchesBoundary) ++s.outsideEmptyComponents;
                else ++s.cavities;
            }
        }
    }

    // Euler characteristic of the occupied cubical complex: count unique
    // vertices, edges, faces and cubes belonging to at least one occupied voxel.
    // Encode lattice points with a hash set.
    struct Key {
        int64_t a, b, c;
        bool operator==(const Key& o) const { return a == o.a && b == o.b && c == o.c; }
    };
    struct KeyHash {
        size_t operator()(const Key& k) const {
            uint64_t h = static_cast<uint64_t>(k.a) * 73856093ull;
            h ^= static_cast<uint64_t>(k.b) * 19349663ull;
            h ^= static_cast<uint64_t>(k.c) * 83492791ull;
            return static_cast<size_t>(h);
        }
    };
    // Count incidences and deduplicate with sorted vectors of keys (smaller
    // memory than unordered_set for large grids).
    std::vector<Key> vertices, edges, faces;
    // We tag edges/faces by their base lattice point + orientation.
    struct OKey {
        int64_t a, b, c;
        uint8_t o;
        bool operator<(const OKey& k) const {
            if (a != k.a) return a < k.a;
            if (b != k.b) return b < k.b;
            if (c != k.c) return c < k.c;
            return o < k.o;
        }
        bool operator==(const OKey& k) const { return a == k.a && b == k.b && c == k.c && o == k.o; }
    };
    std::vector<OKey> vkeys, ekeys, fkeys;
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                if (!occupancy[idx(x, y, z, nx, ny)]) continue;
                for (int i = 0; i <= 1; ++i)
                    for (int j = 0; j <= 1; ++j)
                        for (int k = 0; k <= 1; ++k)
                            vkeys.push_back({x + i, y + j, z + k, 0});
                // 12 edges: orientation 0=x,1=y,2=z
                for (int j = 0; j <= 1; ++j)
                    for (int k = 0; k <= 1; ++k) ekeys.push_back({x, y + j, z + k, 0});
                for (int i = 0; i <= 1; ++i)
                    for (int k = 0; k <= 1; ++k) ekeys.push_back({x + i, y, z + k, 1});
                for (int i = 0; i <= 1; ++i)
                    for (int j = 0; j <= 1; ++j) ekeys.push_back({x + i, y + j, z, 2});
                // 6 faces: orientation 0 = xy (normal z), 1 = xz (normal y), 2 = yz (normal x)
                for (int k = 0; k <= 1; ++k) fkeys.push_back({x, y, z + k, 0});
                for (int j = 0; j <= 1; ++j) fkeys.push_back({x, y + j, z, 1});
                for (int i = 0; i <= 1; ++i) fkeys.push_back({x + i, y, z, 2});
            }
        }
    }
    auto countUnique = [](std::vector<OKey>& keys) {
        std::sort(keys.begin(), keys.end());
        return static_cast<int>(std::unique(keys.begin(), keys.end()) - keys.begin());
    };
    const int V = countUnique(vkeys);
    const int E = countUnique(ekeys);
    const int F = countUnique(fkeys);
    const int C = s.solidVoxels;
    s.eulerCharacteristic = V - E + F - C;
    s.tunnels = s.components + s.cavities - s.eulerCharacteristic;
    return s;
}

}  // namespace tsl
