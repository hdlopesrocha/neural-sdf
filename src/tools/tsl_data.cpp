// tsl-data: native geospatial/heightfield utilities (TSLH inspect, GDAL warp,
// voxel topology of a heightfield solid).

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "src/core/Config.hpp"
#include "src/core/Json.hpp"
#include "src/core/Version.hpp"
#include "src/data/Heightfield.hpp"
#include "src/geometry/VoxelTopology.hpp"
#include "src/geospatial/GdalWarp.hpp"

using namespace tsl;

namespace {

void usage() {
    std::printf(
        "tsl-data %s - terrain-sdf-learning native data tools\n"
        "Usage:\n"
        "  tsl-data info <file.tslh>\n"
        "  tsl-data warp --sources a.tif[,b.tif...] --epsg <code> --bounds e0,n0,e1,n1\n"
        "                --pixel <m> [--resampling bilinear|cubic] --out <file.tslh>\n"
        "  tsl-data topology <file.tslh> [--nx 32] [--out stats.json]\n",
        kProjectVersion);
}

std::vector<std::string> splitComma(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        if (c == ',') {
            out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

std::string argValue(int argc, char** argv, const std::string& name, const std::string& fallback = "") {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == name) return argv[i + 1];
    }
    return fallback;
}

int cmdInfo(const std::string& path) {
    Heightfield hf;
    std::string err;
    if (!hf.load(path, &err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    Json j = Json::object();
    j["file"] = path;
    j["width"] = hf.width;
    j["height"] = hf.height;
    j["origin_e"] = hf.originE;
    j["origin_n"] = hf.originN;
    j["pixel_size"] = hf.pixelSize;
    j["epsg"] = hf.epsg;
    j["valid_count"] = static_cast<int64_t>(hf.validCount);
    j["min_m"] = hf.minValue;
    j["max_m"] = hf.maxValue;
    j["extent_x_m"] = hf.extentX();
    j["extent_z_m"] = hf.extentZ();
    std::printf("%s", j.dump(2).c_str());
    return 0;
}

int cmdWarp(int argc, char** argv) {
    const std::string sourcesArg = argValue(argc, argv, "--sources");
    const std::string boundsArg = argValue(argc, argv, "--bounds");
    const std::string out = argValue(argc, argv, "--out");
    const int epsg = std::atoi(argValue(argc, argv, "--epsg", "0").c_str());
    const double pixel = std::atof(argValue(argc, argv, "--pixel", "0").c_str());
    const std::string resampling = argValue(argc, argv, "--resampling", "bilinear");
    if (sourcesArg.empty() || boundsArg.empty() || out.empty() || epsg <= 0 || pixel <= 0) {
        std::fprintf(stderr, "error: warp requires --sources, --bounds, --epsg, --pixel and --out\n");
        return 1;
    }
    auto sources = splitComma(sourcesArg);
    auto bounds = splitComma(boundsArg);
    if (bounds.size() != 4) {
        std::fprintf(stderr, "error: --bounds expects e0,n0,e1,n1\n");
        return 1;
    }
    const double e0 = std::atof(bounds[0].c_str()), n0 = std::atof(bounds[1].c_str());
    const double e1 = std::atof(bounds[2].c_str()), n1 = std::atof(bounds[3].c_str());
    Heightfield hf;
    std::string err;
    if (!gdalWarpToHeightfield(sources, epsg, e0, n0, e1, n1, pixel, resampling, hf, &err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    if (!hf.save(out, &err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    std::printf("wrote %s: %dx%d range %.2f..%.2f m mean %.2f m (epsg %d, %.1f m pixel)\n",
                out.c_str(), hf.width, hf.height, hf.minValue, hf.maxValue,
                (hf.minValue + hf.maxValue) * 0.5, hf.epsg, hf.pixelSize);
    return 0;
}

int cmdTopology(int argc, char** argv) {
    if (argc < 3) {
        usage();
        return 1;
    }
    const std::string path = argv[2];
    const int nx = std::atoi(argValue(argc, argv, "--nx", "32").c_str());
    Heightfield hf;
    std::string err;
    if (!hf.load(path, &err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    const double extX = hf.extentX(), extZ = hf.extentZ();
    const double relief = std::max(static_cast<double>(hf.maxValue) - hf.minValue, 1.0);
    const double yMin = static_cast<double>(hf.minValue) - 0.1 * relief;
    const double yMax = static_cast<double>(hf.maxValue) + 0.1 * relief;
    const double extY = yMax - yMin;
    const int nz = std::max(4, nx);
    const int ny = std::max(4, static_cast<int>(std::lround(nx * extY / std::max(extX, 1.0))));
    const double hx = extX / nx, hz = extZ / nz, hy = extY / ny;
    std::vector<uint8_t> occ(static_cast<size_t>(nx) * ny * nz, 0);
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            const double y = yMin + (j + 0.5) * hy;
            for (int i = 0; i < nx; ++i) {
                const float h = hf.sample(static_cast<float>((i + 0.5) * hx), static_cast<float>((k + 0.5) * hz));
                if (!std::isfinite(h)) continue;
                if (y <= h) occ[(static_cast<size_t>(k) * ny + j) * nx + i] = 1;
            }
        }
    }
    TopologyStats st = analyzeTopology(occ, nx, ny, nz);
    Json j = Json::object();
    j["file"] = path;
    j["grid"] = Json::array();
    j["grid"].push(nx); j["grid"].push(ny); j["grid"].push(nz);
    j["solid_voxels"] = st.solidVoxels;
    j["components"] = st.components;
    j["cavities"] = st.cavities;
    j["outside_empty_components"] = st.outsideEmptyComponents;
    j["euler_characteristic"] = st.eulerCharacteristic;
    j["tunnels"] = st.tunnels;
    j["largest_component_voxels"] = st.largestComponentVoxels;
    const std::string out = argValue(argc, argv, "--out");
    if (!out.empty()) {
        std::string werr;
        writeTextFile(out, j.dump(2), &werr);
    }
    std::printf("%s", j.dump(2).c_str());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        usage();
        return 1;
    }
    const std::string cmd = argv[1];
    if (cmd == "info" && argc >= 3) return cmdInfo(argv[2]);
    if (cmd == "warp") return cmdWarp(argc, argv);
    if (cmd == "topology" && argc >= 3) return cmdTopology(argc, argv);
    if (cmd == "--version" || cmd == "version") {
        std::printf("tsl-data %s\n", kProjectVersion);
        return 0;
    }
    usage();
    return 1;
}
