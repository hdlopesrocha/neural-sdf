#include "src/neural/NeuralSdf.hpp"

#include <cmath>
#include <cstring>

namespace tsl {

namespace {

inline float activate(float x, const std::string& name) {
    if (name == "silu") {
        float c = std::clamp(x, -60.0f, 60.0f);
        return x / (1.0f + std::exp(-c));
    }
    if (name == "tanh") return std::tanh(x);
    if (name == "relu") return x > 0.0f ? x : 0.0f;
    if (name == "sine") return std::sin(x);
    if (name == "sigmoid") {
        float c = std::clamp(x, -60.0f, 60.0f);
        return 1.0f / (1.0f + std::exp(-c));
    }
    if (name == "softplus") {
        float ax = std::fabs(x);
        return std::log1p(std::exp(-ax)) + (x > 0.0f ? x : 0.0f);
    }
    return x;
}

inline uint64_t hashIndex(int64_t ix, int64_t iy, int64_t iz, uint64_t tableSize) {
    const uint64_t x = static_cast<uint64_t>(ix);
    const uint64_t y = static_cast<uint64_t>(iy);
    const uint64_t z = static_cast<uint64_t>(iz);
    const uint64_t h = (x * 1ull) ^ (y * 2654435761ull) ^ (z * 805459861ull);
    return h % tableSize;
}

constexpr float kHashCorner[8][3] = {
    {0, 0, 0}, {0, 0, 1}, {0, 1, 0}, {0, 1, 1},
    {1, 0, 0}, {1, 0, 1}, {1, 1, 0}, {1, 1, 1},
};

}  // namespace

bool NeuralSdf::load(const Json& neural, const std::map<std::string, TensorBlock>& blocks,
                     const Vec3f& center, const Vec3f& halfExtent, std::string* error) {
    loaded_ = false;
    center_ = center;
    halfExtent_ = halfExtent;
    if (!neural.isObject()) {
        if (error) *error = "manifest.neural must be an object";
        return false;
    }
    encoding_ = neural["encoding"].asString();
    if (encoding_.empty()) encoding_ = "fourier";
    if (encoding_ != "fourier" && encoding_ != "hash" && encoding_ != "fourier_hash" && encoding_ != "none") {
        if (error) *error = "unsupported neural encoding: " + encoding_;
        return false;
    }
    encodingDim_ = neural["encoding_dim"].asInt(0);
    fourierNumFrequencies_ = 0;
    fourierIncludeInput_ = true;
    fourierWeight_.clear();
    hashNumLevels_ = 0;
    hashFeaturesPerLevel_ = 0;
    hashTableSize_ = 0;
    hashResolutions_.clear();
    hashTable_.clear();
    if (encoding_ == "fourier" || encoding_ == "fourier_hash") {
        const Json& f = neural["fourier"];
        if (!f.isObject()) {
            if (error) *error = "missing manifest.neural.fourier";
            return false;
        }
        fourierNumFrequencies_ = f["num_frequencies"].asInt(0);
        fourierIncludeInput_ = f["include_input"].asBool(true);
        std::string blockName = f["weight_block"].asString("encoding.fourier.weight");
        auto it = blocks.find(blockName);
        if (it == blocks.end()) {
            if (error) *error = "missing Fourier weight block: " + blockName;
            return false;
        }
        fourierWeight_ = it->second.data;
        const auto& shape = it->second.shape;
        size_t expected = static_cast<size_t>(fourierNumFrequencies_) * 3u * 3u;
        if (shape.size() != 2 || fourierWeight_.size() != expected) {
            if (error) *error = "Fourier weight block has unexpected shape";
            return false;
        }
    }
    if (encoding_ == "hash" || encoding_ == "fourier_hash") {
        const Json& h = neural["hash"];
        if (!h.isObject()) {
            if (error) *error = "missing manifest.neural.hash";
            return false;
        }
        hashNumLevels_ = h["num_levels"].asInt(0);
        hashFeaturesPerLevel_ = h["features_per_level"].asInt(0);
        hashTableSize_ = h["table_size"].asInt(0);
        hashResolutions_.clear();
        for (size_t i = 0; i < h["resolutions"].size(); ++i) {
            hashResolutions_.push_back(h["resolutions"].at(i).asFloat());
        }
        std::string tableBlock = h["table_block"].asString("hash.table");
        auto it = blocks.find(tableBlock);
        if (it == blocks.end()) {
            if (error) *error = "missing hash table block: " + tableBlock;
            return false;
        }
        hashTable_ = it->second.data;
        if (static_cast<int>(hashResolutions_.size()) != hashNumLevels_ ||
            hashTable_.size() != static_cast<size_t>(hashTableSize_) * hashFeaturesPerLevel_) {
            if (error) *error = "hash grid metadata does not match table block";
            return false;
        }
    }
    const Json& mlp = neural["mlp"];
    if (!mlp.isObject()) {
        if (error) *error = "missing manifest.neural.mlp";
        return false;
    }
    activation_ = mlp["activation"].asString("silu");
    layers_.clear();
    const Json& layersJson = mlp["layers"];
    if (!layersJson.isArray() || layersJson.size() == 0) {
        if (error) *error = "manifest.neural.mlp.layers must be a non-empty array";
        return false;
    }
    int prevOut = -1;
    for (size_t i = 0; i < layersJson.size(); ++i) {
        const Json& lj = layersJson.at(i);
        NeuralLayer layer;
        layer.in = lj["in"].asInt(0);
        layer.out = lj["out"].asInt(0);
        layer.weightBlock = lj["weight_block"].asString();
        layer.biasBlock = lj["bias_block"].asString();
        auto wit = blocks.find(layer.weightBlock);
        auto bit = blocks.find(layer.biasBlock);
        if (wit == blocks.end() || bit == blocks.end()) {
            if (error) *error = "missing MLP weight/bias block at layer " + std::to_string(i);
            return false;
        }
        if (static_cast<int>(wit->second.data.size()) != layer.in * layer.out ||
            static_cast<int>(bit->second.data.size()) != layer.out) {
            if (error) *error = "MLP block shape mismatch at layer " + std::to_string(i);
            return false;
        }
        layer.W = &wit->second.data;
        layer.b = &bit->second.data;
        if (i == 0 && layer.in != encodingDim_) {
            if (error) *error = "first MLP layer input does not match encoding_dim";
            return false;
        }
        if (prevOut >= 0 && layer.in != prevOut) {
            if (error) *error = "MLP layer dimension mismatch";
            return false;
        }
        if (layer.out > 512) {
            if (error) *error = "MLP layer width exceeds supported limit 512";
            return false;
        }
        prevOut = layer.out;
        layers_.push_back(layer);
    }
    if (layers_.back().out != 1) {
        if (error) *error = "final MLP layer must have output dimension 1";
        return false;
    }
    const Json& res = neural["residual"];
    residualEnabled_ = false;
    residualAmplitude_ = 0.0f;
    if (res.isObject()) {
        residualEnabled_ = res["enabled"].asBool(false);
        residualAmplitude_ = res["amplitude"].asFloat(0.0f);
        if (residualEnabled_ && residualAmplitude_ <= 0.0f) {
            if (error) *error = "residual enabled with non-positive amplitude";
            return false;
        }
    }
    loaded_ = true;
    return true;
}

float NeuralSdf::evalNormalized(float qx, float qy, float qz) const {
    // Max encoding dim supported for the stack buffer; larger models use heap.
    constexpr int kStackMax = 512;
    float hStack[kStackMax];
    float nStack[kStackMax];
    std::vector<float> hHeap, nHeap;
    float* h = hStack;
    float* nxt = nStack;
    if (encodingDim_ > kStackMax) {
        hHeap.resize(encodingDim_);
        nHeap.resize(encodingDim_);
        h = hHeap.data();
        nxt = nHeap.data();
    }
    int idx = 0;
    if (encoding_ == "fourier" || encoding_ == "fourier_hash") {
        const bool include = fourierIncludeInput_;
        const int m = 3 * fourierNumFrequencies_;
        if (include) {
            h[idx++] = qx;
            h[idx++] = qy;
            h[idx++] = qz;
        }
        for (int j = 0; j < m; ++j) {
            const float* w = &fourierWeight_[static_cast<size_t>(j) * 3];
            const float proj = w[0] * qx + w[1] * qy + w[2] * qz;
            h[idx + j] = std::sin(proj);
            h[idx + m + j] = std::cos(proj);
        }
        idx += 2 * m;
    }
    if (encoding_ == "hash" || encoding_ == "fourier_hash") {
        const int F = hashFeaturesPerLevel_;
        for (int li = 0; li < hashNumLevels_; ++li) {
            const float res = hashResolutions_[static_cast<size_t>(li)];
            const float sx = qx * res, sy = qy * res, sz = qz * res;
            const int64_t i0x = static_cast<int64_t>(std::floor(sx));
            const int64_t i0y = static_cast<int64_t>(std::floor(sy));
            const int64_t i0z = static_cast<int64_t>(std::floor(sz));
            const float fx = sx - static_cast<float>(i0x);
            const float fy = sy - static_cast<float>(i0y);
            const float fz = sz - static_cast<float>(i0z);
            float* out = h + idx;
            for (int f = 0; f < F; ++f) out[f] = 0.0f;
            for (int c = 0; c < 8; ++c) {
                const int bx = static_cast<int>(kHashCorner[c][0]);
                const int by = static_cast<int>(kHashCorner[c][1]);
                const int bz = static_cast<int>(kHashCorner[c][2]);
                const float wx = bx ? fx : (1.0f - fx);
                const float wy = by ? fy : (1.0f - fy);
                const float wz = bz ? fz : (1.0f - fz);
                const float w = wx * wy * wz;
                const uint64_t id = hashIndex(i0x + bx, i0y + by, i0z + bz, static_cast<uint64_t>(hashTableSize_));
                const float* row = &hashTable_[id * static_cast<uint64_t>(F)];
                for (int f = 0; f < F; ++f) out[f] += row[f] * w;
            }
            idx += F;
        }
    }
    if (encoding_ == "none") {
        h[idx++] = qx;
        h[idx++] = qy;
        h[idx++] = qz;
    }
    if (idx != encodingDim_) return 0.0f;

    float* cur = h;
    float* next = nxt;
    int curDim = idx;
    for (size_t li = 0; li < layers_.size(); ++li) {
        const NeuralLayer& layer = layers_[li];
        const float* W = layer.W->data();
        const float* b = layer.b->data();
        const int out = layer.out;
        for (int j = 0; j < out; ++j) {
            float acc = b[j];
            for (int i = 0; i < curDim; ++i) {
                acc += cur[i] * W[static_cast<size_t>(i) * out + j];
            }
            const bool last = (li + 1 == layers_.size());
            next[j] = last ? acc : activate(acc, activation_);
        }
        std::swap(cur, next);
        curDim = out;
    }
    float d = cur[0];
    if (residualEnabled_ && residualAmplitude_ > 0.0f) {
        d = residualAmplitude_ * std::tanh(d / residualAmplitude_);
    }
    return d;
}

float NeuralSdf::eval(const Vec3f& p) const {
    if (!loaded_) return 0.0f;
    const float qx = (p.x - center_.x) / halfExtent_.x;
    const float qy = (p.y - center_.y) / halfExtent_.y;
    const float qz = (p.z - center_.z) / halfExtent_.z;
    return evalNormalized(qx, qy, qz);
}

void NeuralSdf::evalBatch(const Vec3f* points, size_t count, float* out) const {
    for (size_t i = 0; i < count; ++i) out[i] = eval(points[i]);
}

void NeuralSdf::evalNormalizedBatch(const float* q3, size_t count, float* out) const {
    for (size_t i = 0; i < count; ++i) {
        out[i] = evalNormalized(q3[i * 3 + 0], q3[i * 3 + 1], q3[i * 3 + 2]);
    }
}

}  // namespace tsl
