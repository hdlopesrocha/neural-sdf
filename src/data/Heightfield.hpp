#pragma once

// TSLH: project-local georeferenced heightfield raster (float32 metres,
// row-major, row 0 = north).  Local metric coordinates:
//   x = E - originE            (east, metres, 0 at west edge)
//   z = originN - N            (south, metres, 0 at north edge)
//   y = elevation              (metres above the source vertical reference)
// Cell (i, j) has its centre at x = (i + 0.5) * pixelSize,
// z = (j + 0.5) * pixelSize.

#include <cstdint>
#include <string>
#include <vector>

#include "src/core/Math.hpp"

namespace tsl {

struct Heightfield {
    int width = 0;
    int height = 0;
    double originE = 0.0;
    double originN = 0.0;
    double pixelSize = 1.0;
    int32_t epsg = 0;
    float nodata = 0.0f;  // NaN when there is no nodata sentinel
    float minValue = 0.0f;
    float maxValue = 0.0f;
    uint32_t validCount = 0;
    std::vector<float> data;  // width * height

    bool empty() const { return width <= 0 || height <= 0 || data.size() != static_cast<size_t>(width) * height; }
    double extentX() const { return width * pixelSize; }
    double extentZ() const { return height * pixelSize; }

    float raw(int i, int j) const { return data[static_cast<size_t>(j) * width + i]; }
    float& raw(int i, int j) { return data[static_cast<size_t>(j) * width + i]; }
    bool validAt(int i, int j) const {
        float v = raw(i, j);
        return v == v;  // NaN marks invalid
    }

    // Bilinear sample at local metric coordinates.  Invalid neighbours are
    // skipped and the remaining weights renormalised; returns NaN when the
    // cell has no valid data.
    float sample(float x, float z) const;
    // Height + analytic bilinear gradient (dh/dx, dh/dz).
    bool sampleWithGradient(float x, float z, float& value, float& gx, float& gz) const;

    // Slope-scaled approximate signed distance: negative below the surface.
    // Returns NaN outside valid data.
    float approxSdf(const Vec3f& localMeters) const;

    void recomputeStats();

    bool save(const std::string& path, std::string* error = nullptr) const;
    bool load(const std::string& path, std::string* error = nullptr);

    static constexpr const char* kMagic = "TSLH";
    static constexpr uint32_t kVersion = 1;
};

}  // namespace tsl
