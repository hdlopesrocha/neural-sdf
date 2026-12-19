#pragma once

// Native GDAL reprojection/crop helper (built when libgdal is available via
// pkg-config).  Mirrors the Python pipeline: mosaic -> warp (-t_srs, -te,
// -tr, -r) -> float32 grid -> TSLH Heightfield.

#include <string>
#include <vector>

#include "src/data/Heightfield.hpp"

namespace tsl {

bool gdalWarpAvailable();

bool gdalWarpToHeightfield(const std::vector<std::string>& sources, int epsg,
                           double eMin, double nMin, double eMax, double nMax,
                           double pixelSize, const std::string& resampling,
                           Heightfield& out, std::string* error = nullptr);

}  // namespace tsl
