#include "src/geospatial/GdalWarp.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>

#if defined(TSL_HAVE_GDAL)
#include <cpl_conv.h>
#include <cpl_error.h>
#include <cpl_string.h>
#include <gdal.h>
#include <gdal_utils.h>
#include <cpl_vsi.h>
#endif

namespace tsl {

bool gdalWarpAvailable() {
#if defined(TSL_HAVE_GDAL)
    return true;
#else
    return false;
#endif
}

bool gdalWarpToHeightfield(const std::vector<std::string>& sources, int epsg,
                           double eMin, double nMin, double eMax, double nMax,
                           double pixelSize, const std::string& resampling,
                           Heightfield& out, std::string* error) {
#if !defined(TSL_HAVE_GDAL)
    (void)sources; (void)epsg; (void)eMin; (void)nMin; (void)eMax; (void)nMax;
    (void)pixelSize; (void)resampling; (void)out;
    if (error) *error = "built without GDAL (TSL_HAVE_GDAL undefined)";
    return false;
#else
    auto fail = [&](const std::string& msg) {
        if (error) *error = msg;
        return false;
    };
    if (sources.empty()) return fail("no sources");
    const int width = static_cast<int>(std::llround((eMax - eMin) / pixelSize));
    const int height = static_cast<int>(std::llround((nMax - nMin) / pixelSize));
    if (width <= 0 || height <= 0) return fail("invalid bounds/pixel size");
    const double e1 = eMin + width * pixelSize;
    const double n0 = nMax - height * pixelSize;

    GDALAllRegister();
    CPLErrorReset();
    std::vector<GDALDatasetH> opened;
    for (const auto& s : sources) {
        GDALDatasetH ds = GDALOpenEx(s.c_str(), GDAL_OF_RASTER | GDAL_OF_READONLY, nullptr, nullptr, nullptr);
        if (!ds) return fail("GDAL cannot open source: " + s);
        opened.push_back(ds);
    }
    GDALDatasetH vrt = nullptr;
    if (opened.size() == 1) {
        vrt = opened[0];
    } else {
        std::vector<const char*> names;
        names.reserve(sources.size());
        for (const auto& s : sources) names.push_back(s.c_str());
        std::vector<std::string> vrtOptStrings = {"gdalbuildvrt", "-resolution", "highest"};
        std::vector<char*> vrtArgv;
        for (auto& s : vrtOptStrings) vrtArgv.push_back(s.data());
        GDALBuildVRTOptions* vrtOpts = GDALBuildVRTOptionsNew(vrtArgv.data(), nullptr);
        int vrtErr = 0;
        vrt = GDALBuildVRT("", static_cast<int>(names.size()), nullptr, names.data(), vrtOpts, &vrtErr);
        GDALBuildVRTOptionsFree(vrtOpts);
        if (!vrt || vrtErr != 0) {
            for (GDALDatasetH ds : opened) GDALClose(ds);
            return fail("GDALBuildVRT failed");
        }
    }

    std::vector<float> grid(static_cast<size_t>(width) * height, NAN);
    // Warp into an in-memory GeoTIFF under /vsimem (no disk I/O, no MEM
    // DATAPOINTER creation-option issues across GDAL versions), then read the
    // band back into our float32 grid.
    const std::string vsiPath = "/vsimem/tsl_warp_" + std::to_string(static_cast<long long>(eMin)) + "_" +
                                std::to_string(static_cast<long long>(nMin)) + ".tif";
    std::string targetSrs = "EPSG:" + std::to_string(epsg);
    char e0s[40], n0s[40], e1s[40], n1s[40], pxs[40];
    std::snprintf(e0s, sizeof(e0s), "%.10f", eMin);
    std::snprintf(n0s, sizeof(n0s), "%.10f", n0);
    std::snprintf(e1s, sizeof(e1s), "%.10f", e1);
    std::snprintf(n1s, sizeof(n1s), "%.10f", nMax);
    std::snprintf(pxs, sizeof(pxs), "%.10f", pixelSize);
    std::vector<std::string> optStrings = {
        "gdalwarp", "-t_srs", targetSrs,
        "-te", e0s, n0s, e1s, n1s,
        "-tr", pxs, pxs,
        "-r", resampling.empty() ? "bilinear" : resampling,
        "-dstnodata", "nan", "-of", "GTiff",
    };
    std::vector<const char*> opts;
    for (const auto& s : optStrings) opts.push_back(s.c_str());
    opts.push_back(nullptr);
    GDALWarpAppOptions* warpOpts = GDALWarpAppOptionsNew(const_cast<char**>(opts.data()), nullptr);
    if (!warpOpts) {
        if (vrt != opened[0]) GDALClose(vrt);
        for (GDALDatasetH ds : opened) GDALClose(ds);
        return fail("GDALWarpAppOptionsNew failed");
    }
    int usageError = 0;
    GDALDatasetH warped = GDALWarp(vsiPath.c_str(), nullptr, 1, &vrt, warpOpts, &usageError);
    GDALWarpAppOptionsFree(warpOpts);
    if (vrt != opened[0]) GDALClose(vrt);
    for (GDALDatasetH ds : opened) GDALClose(ds);
    if (!warped || usageError != 0) {
        const char* msg = CPLGetLastErrorMsg();
        if (warped) GDALClose(warped);
        VSIUnlink(vsiPath.c_str());
        return fail(std::string("GDALWarp failed: ") + (msg ? msg : "unknown error"));
    }
    GDALClose(warped);
    GDALDatasetH result = GDALOpen(vsiPath.c_str(), GA_ReadOnly);
    if (!result) {
        VSIUnlink(vsiPath.c_str());
        return fail("cannot reopen warped /vsimem dataset");
    }
    const int rw = GDALGetRasterXSize(result), rh = GDALGetRasterYSize(result);
    if (rw != width || rh != height) {
        GDALClose(result);
        VSIUnlink(vsiPath.c_str());
        return fail("GDAL warp output dimensions differ from requested grid");
    }
    GDALRasterBandH band = GDALGetRasterBand(result, 1);
    CPLErr rerr = GDALRasterIO(band, GF_Read, 0, 0, width, height, grid.data(), width, height, GDT_Float32, 0, 0);
    GDALClose(result);
    VSIUnlink(vsiPath.c_str());
    if (rerr != CE_None) return fail("GDALRasterIO failed reading warped grid");

    Heightfield hf;
    hf.width = width;
    hf.height = height;
    hf.originE = eMin;
    hf.originN = nMax;
    hf.pixelSize = pixelSize;
    hf.epsg = epsg;
    hf.nodata = NAN;
    hf.data = std::move(grid);
    hf.recomputeStats();
    if (hf.validCount == 0) return fail("GDAL warp produced no valid pixels");
    out = std::move(hf);
    return true;
#endif
}

}  // namespace tsl
