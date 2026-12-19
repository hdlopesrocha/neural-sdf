#pragma once

// TSLM portable model file reader with strict validation: magic, version,
// manifest schema, block alignment/bounds, per-block SHA-256 and trailing
// file SHA-256.

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "src/core/Json.hpp"

namespace tsl {

struct BinaryBlock {
    std::string dtype;          // "float32" | "int32" | "uint8"
    std::vector<int> shape;
    std::vector<uint8_t> bytes;
};

struct TslmFile {
    uint32_t version = 0;
    uint32_t flags = 0;
    uint64_t createdUnix = 0;
    Json manifest;
    std::map<std::string, BinaryBlock> blocks;
};

// Loads and validates a .tslm file.  Returns false with a description on any
// structural or checksum error.
bool loadTslmFile(const std::string& path, TslmFile& out, std::string* error = nullptr);

// Convenience accessors on a validated file.
std::vector<float> blockAsFloats(const TslmFile& file, const std::string& name,
                                 std::vector<int>* shapeOut = nullptr, bool* ok = nullptr);
std::vector<int32_t> blockAsInts(const TslmFile& file, const std::string& name, bool* ok = nullptr);

}  // namespace tsl
