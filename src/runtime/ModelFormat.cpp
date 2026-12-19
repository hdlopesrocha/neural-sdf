#include "src/runtime/ModelFormat.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <utility>
#include <vector>

#include "src/core/Sha256.hpp"
#include "src/core/Version.hpp"

namespace tsl {

namespace {

constexpr uint32_t kMaxManifestBytes = 64u * 1024u * 1024u;
constexpr size_t kMaxBlocks = 4096;
constexpr uint64_t kMaxBlockBytes = 1024ull * 1024ull * 1024ull;
constexpr size_t kMaxShapeDims = 8;

bool readFileBytes(const std::string& path, std::vector<uint8_t>& out, std::string* error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (error) *error = "cannot open model file: " + path;
        return false;
    }
    out.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return true;
}

uint32_t readU32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t readU64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | p[i];
    return v;
}

}  // namespace

bool loadTslmFile(const std::string& path, TslmFile& out, std::string* error) {
    auto fail = [&](const std::string& msg) {
        if (error) *error = msg;
        return false;
    };
    std::vector<uint8_t> raw;
    if (!readFileBytes(path, raw, error)) return false;
    if (raw.size() < 24 + 32) return fail("TSLM file too small");
    if (std::memcmp(raw.data(), kTslmMagic, 4) != 0) return fail("bad TSLM magic");
    const uint32_t version = readU32(raw.data() + 4);
    const uint32_t flags = readU32(raw.data() + 8);
    const uint32_t headerLen = readU32(raw.data() + 12);
    const uint64_t created = readU64(raw.data() + 16);
    if (version != kTslmFormatVersion) return fail("unsupported TSLM version " + std::to_string(version));
    if (headerLen == 0 || headerLen > kMaxManifestBytes) return fail("invalid manifest length");
    if (static_cast<uint64_t>(24) + headerLen > raw.size() - 32) return fail("manifest length out of bounds");

    // Trailing file digest: SHA-256 over everything before it.
    const size_t bodyLen = raw.size() - 32;
    Sha256::Digest digest;
    {
        Sha256 h;
        h.update(raw.data(), bodyLen);
        digest = h.finalize();
    }
    if (std::memcmp(digest.data(), raw.data() + bodyLen, 32) != 0) return fail("TSLM file checksum mismatch");

    TslmFile file;
    file.version = version;
    file.flags = flags;
    file.createdUnix = created;
    std::string manifestText(reinterpret_cast<const char*>(raw.data() + 24), headerLen);
    std::string parseErr;
    if (!Json::parse(manifestText, file.manifest, &parseErr)) return fail("invalid TSLM manifest JSON: " + parseErr);
    if (!file.manifest.isObject()) return fail("TSLM manifest must be a JSON object");
    if (file.manifest["format"].asString() != "TSLM") return fail("manifest.format must be TSLM");
    if (file.manifest["format_version"].asInt(0) != static_cast<int>(kTslmFormatVersion))
        return fail("manifest.format_version mismatch");
    if (!file.manifest["bounds_min"].isArray() || file.manifest["bounds_min"].size() != 3 ||
        !file.manifest["bounds_max"].isArray() || file.manifest["bounds_max"].size() != 3)
        return fail("manifest bounds_min/bounds_max must be 3-vectors");

    const Json& blocksJson = file.manifest["blocks"];
    if (!blocksJson.isArray()) return fail("manifest.blocks must be an array");
    if (blocksJson.size() > kMaxBlocks) return fail("manifest.blocks exceeds maximum count");
    const uint64_t dataStart = (static_cast<uint64_t>(24) + headerLen + 15ull) & ~15ull;
    std::vector<std::pair<uint64_t, uint64_t>> intervals;
    intervals.reserve(blocksJson.size());
    for (size_t i = 0; i < blocksJson.size(); ++i) {
        const Json& bj = blocksJson.at(i);
        if (!bj.isObject()) return fail("block descriptor must be an object");
        const std::string name = bj["name"].asString();
        const std::string dtype = bj["dtype"].asString();
        const int64_t offset = bj["offset"].asInt64(-1);
        const int64_t nbytes = bj["nbytes"].asInt64(-1);
        if (name.empty()) return fail("block with empty name");
        if (file.blocks.count(name)) return fail("duplicate block name: " + name);
        if (offset < 0 || static_cast<uint64_t>(offset) < dataStart || (offset % 16) != 0)
            return fail("block offset not 16-byte aligned or inside manifest padding: " + name);
        if (nbytes < 0) return fail("negative block size: " + name);
        const uint64_t uoff = static_cast<uint64_t>(offset);
        const uint64_t un = static_cast<uint64_t>(nbytes);
        if (un > kMaxBlockBytes) return fail("block exceeds maximum size: " + name);
        if (uoff > bodyLen || un > bodyLen - uoff)
            return fail("block out of bounds: " + name);
        size_t elemSize = 1;
        if (dtype == "float32" || dtype == "int32") elemSize = 4;
        else if (dtype == "uint8") elemSize = 1;
        else return fail("unsupported block dtype: " + dtype);
        const Json& shapeJson = bj["shape"];
        if (!shapeJson.isArray()) return fail("block shape must be an array: " + name);
        if (shapeJson.size() > kMaxShapeDims) return fail("block shape has too many dimensions: " + name);
        uint64_t count = 1;
        std::vector<int> shape;
        for (size_t k = 0; k < shapeJson.size(); ++k) {
            const int d = shapeJson.at(k).asInt(0);
            if (d <= 0) return fail("block shape must be positive: " + name);
            if (count > (kMaxBlockBytes / elemSize) / static_cast<uint64_t>(d))
                return fail("block shape product too large: " + name);
            count *= static_cast<uint64_t>(d);
            shape.push_back(d);
        }
        if (count * elemSize != un) return fail("block shape/size mismatch: " + name);
        const uint8_t* payload = raw.data() + uoff;
        Sha256::Digest bd = Sha256::hash(payload, static_cast<size_t>(un));
        if (Sha256::toHex(bd) != bj["sha256"].asString()) return fail("block checksum mismatch: " + name);
        BinaryBlock block;
        block.dtype = dtype;
        block.bytes.assign(payload, payload + static_cast<size_t>(un));
        block.shape = shape;
        file.blocks[name] = std::move(block);
        intervals.emplace_back(uoff, uoff + un);
    }
    std::sort(intervals.begin(), intervals.end());
    for (size_t i = 1; i < intervals.size(); ++i) {
        if (intervals[i].first < intervals[i - 1].second) return fail("overlapping TSLM blocks");
    }
    out = std::move(file);
    return true;
}

std::vector<float> blockAsFloats(const TslmFile& file, const std::string& name,
                                 std::vector<int>* shapeOut, bool* ok) {
    auto it = file.blocks.find(name);
    if (it == file.blocks.end() || it->second.dtype != "float32") {
        if (ok) *ok = false;
        return {};
    }
    if (shapeOut) *shapeOut = it->second.shape;
    std::vector<float> out(it->second.bytes.size() / sizeof(float));
    if (!out.empty()) std::memcpy(out.data(), it->second.bytes.data(), it->second.bytes.size());
    if (ok) *ok = true;
    return out;
}

std::vector<int32_t> blockAsInts(const TslmFile& file, const std::string& name, bool* ok) {
    auto it = file.blocks.find(name);
    if (it == file.blocks.end() || it->second.dtype != "int32") {
        if (ok) *ok = false;
        return {};
    }
    std::vector<int32_t> out(it->second.bytes.size() / sizeof(int32_t));
    if (!out.empty()) std::memcpy(out.data(), it->second.bytes.data(), it->second.bytes.size());
    if (ok) *ok = true;
    return out;
}

}  // namespace tsl
