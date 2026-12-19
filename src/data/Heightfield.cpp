#include "src/data/Heightfield.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>

#include "src/core/Sha256.hpp"

namespace tsl {

namespace {

template <typename T>
void appendPod(std::vector<uint8_t>& out, const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(T));
}

template <typename T>
bool readPod(const std::vector<uint8_t>& in, size_t& pos, T& v) {
    if (pos + sizeof(T) > in.size()) return false;
    std::memcpy(&v, in.data() + pos, sizeof(T));
    pos += sizeof(T);
    return true;
}

}  // namespace

void Heightfield::recomputeStats() {
    uint32_t count = 0;
    float mn = std::numeric_limits<float>::infinity();
    float mx = -std::numeric_limits<float>::infinity();
    for (float v : data) {
        if (v == v) {
            ++count;
            mn = std::min(mn, v);
            mx = std::max(mx, v);
        }
    }
    validCount = count;
    minValue = count ? mn : 0.0f;
    maxValue = count ? mx : 0.0f;
}

float Heightfield::sample(float x, float z) const {
    float v = 0.0f, gx = 0.0f, gz = 0.0f;
    if (!sampleWithGradient(x, z, v, gx, gz)) return std::numeric_limits<float>::quiet_NaN();
    return v;
}

bool Heightfield::sampleWithGradient(float x, float z, float& value, float& gx, float& gz) const {
    if (empty()) return false;
    float u = static_cast<float>(x / pixelSize - 0.5);
    float v = static_cast<float>(z / pixelSize - 0.5);
    // Clamp into the cell-centre range [0, width-1] x [0, height-1].
    u = std::clamp(u, 0.0f, static_cast<float>(width - 1));
    v = std::clamp(v, 0.0f, static_cast<float>(height - 1));
    int i0 = static_cast<int>(std::floor(u));
    int j0 = static_cast<int>(std::floor(v));
    int i1 = std::min(i0 + 1, width - 1);
    int j1 = std::min(j0 + 1, height - 1);
    float fx = u - static_cast<float>(i0);
    float fz = v - static_cast<float>(j0);

    float w[4] = {(1 - fx) * (1 - fz), fx * (1 - fz), (1 - fx) * fz, fx * fz};
    float h[4] = {raw(i0, j0), raw(i1, j0), raw(i0, j1), raw(i1, j1)};
    float sumW = 0.0f, sumH = 0.0f;
    for (int k = 0; k < 4; ++k) {
        if (h[k] == h[k]) {
            sumW += w[k];
            sumH += w[k] * h[k];
        }
    }
    if (sumW <= 1e-8f) return false;
    value = sumH / sumW;

    // Gradient of the bilinear interpolant (finite differences along the
    // grid axes are exact for bilinear patches).
    auto cellHeight = [&](int i, int j) -> float {
        float a = raw(std::clamp(i, 0, width - 1), std::clamp(j, 0, height - 1));
        return (a == a) ? a : value;
    };
    float hx0 = cellHeight(i0 + 1, j0) - cellHeight(i0, j0);
    float hx1 = cellHeight(i0 + 1, j0 + 1) - cellHeight(i0, j0 + 1);
    gx = ((1 - fz) * hx0 + fz * hx1) / static_cast<float>(pixelSize);
    float hz0 = cellHeight(i0, j0 + 1) - cellHeight(i0, j0);
    float hz1 = cellHeight(i0 + 1, j0 + 1) - cellHeight(i0 + 1, j0);
    gz = ((1 - fx) * hz0 + fx * hz1) / static_cast<float>(pixelSize);
    return true;
}

float Heightfield::approxSdf(const Vec3f& p) const {
    float h = 0.0f, gx = 0.0f, gz = 0.0f;
    if (!sampleWithGradient(p.x, p.z, h, gx, gz)) return std::numeric_limits<float>::quiet_NaN();
    float slope = std::sqrt(1.0f + gx * gx + gz * gz);
    return (p.y - h) / slope;
}

bool Heightfield::save(const std::string& path, std::string* error) const {
    if (empty()) {
        if (error) *error = "cannot save empty heightfield";
        return false;
    }
    std::vector<uint8_t> bytes;
    bytes.reserve(64 + data.size() * 4 + 32);
    bytes.insert(bytes.end(), kMagic, kMagic + 4);
    appendPod<uint32_t>(bytes, kVersion);
    appendPod<uint32_t>(bytes, static_cast<uint32_t>(width));
    appendPod<uint32_t>(bytes, static_cast<uint32_t>(height));
    appendPod<double>(bytes, originE);
    appendPod<double>(bytes, originN);
    appendPod<double>(bytes, pixelSize);
    appendPod<int32_t>(bytes, epsg);
    float nan = std::numeric_limits<float>::quiet_NaN();
    appendPod<float>(bytes, (nodata == nodata) ? nodata : nan);
    appendPod<float>(bytes, minValue);
    appendPod<float>(bytes, maxValue);
    appendPod<uint32_t>(bytes, validCount);
    appendPod<uint32_t>(bytes, 0u);
    const uint8_t* rawPtr = reinterpret_cast<const uint8_t*>(data.data());
    bytes.insert(bytes.end(), rawPtr, rawPtr + data.size() * sizeof(float));
    Sha256::Digest digest = Sha256::hash(bytes.data(), bytes.size());
    bytes.insert(bytes.end(), digest.begin(), digest.end());

    std::ofstream out(path, std::ios::binary);
    if (!out) {
        if (error) *error = "cannot open output file: " + path;
        return false;
    }
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!out) {
        if (error) *error = "failed writing: " + path;
        return false;
    }
    return true;
}

bool Heightfield::load(const std::string& path, std::string* error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (error) *error = "cannot open heightfield: " + path;
        return false;
    }
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (bytes.size() < 64 + 32 + 4) {
        if (error) *error = "heightfield file too small";
        return false;
    }
    if (std::memcmp(bytes.data(), kMagic, 4) != 0) {
        if (error) *error = "bad TSLH magic";
        return false;
    }
    size_t pos = 4;
    uint32_t version = 0, w = 0, h = 0, valid = 0, reserved = 0;
    if (!readPod(bytes, pos, version) || version != kVersion) {
        if (error) *error = "unsupported TSLH version";
        return false;
    }
    readPod(bytes, pos, w);
    readPod(bytes, pos, h);
    if (w == 0 || h == 0 || static_cast<uint64_t>(w) * h > (1ull << 28)) {
        if (error) *error = "invalid TSLH dimensions";
        return false;
    }
    Heightfield hf;
    hf.width = static_cast<int>(w);
    hf.height = static_cast<int>(h);
    readPod(bytes, pos, hf.originE);
    readPod(bytes, pos, hf.originN);
    readPod(bytes, pos, hf.pixelSize);
    readPod(bytes, pos, hf.epsg);
    readPod(bytes, pos, hf.nodata);
    readPod(bytes, pos, hf.minValue);
    readPod(bytes, pos, hf.maxValue);
    readPod(bytes, pos, valid);
    readPod(bytes, pos, reserved);
    hf.validCount = valid;
    size_t payload = static_cast<size_t>(w) * h * sizeof(float);
    if (pos + payload + 32 != bytes.size()) {
        if (error) *error = "TSLH size mismatch";
        return false;
    }
    hf.data.resize(static_cast<size_t>(w) * h);
    std::memcpy(hf.data.data(), bytes.data() + pos, payload);
    pos += payload;
    Sha256::Digest expected{};
    std::memcpy(expected.data(), bytes.data() + pos, 32);
    Sha256::Digest actual = Sha256::hash(bytes.data(), pos);
    if (expected != actual) {
        if (error) *error = "TSLH checksum mismatch";
        return false;
    }
    *this = std::move(hf);
    return true;
}

}  // namespace tsl
