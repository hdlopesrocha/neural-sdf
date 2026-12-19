#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace tsl {

// FIPS 180-4 SHA-256, used for dataset/model block checksums.  Self-contained
// so the native runtime has no external crypto dependency.
class Sha256 {
public:
    static constexpr size_t kDigestBytes = 32;
    using Digest = std::array<uint8_t, kDigestBytes>;

    Sha256();
    void update(const void* data, size_t size);
    void update(std::span<const uint8_t> data) { update(data.data(), data.size()); }
    Digest finalize();

    static Digest hash(const void* data, size_t size) {
        Sha256 h;
        h.update(data, size);
        return h.finalize();
    }
    static Digest hash(std::span<const uint8_t> data) { return hash(data.data(), data.size()); }
    static Digest hash(std::string_view text) { return hash(text.data(), text.size()); }
    static std::string toHex(const Digest& digest);
    static Digest fromHex(std::string_view hex, bool* ok = nullptr);

private:
    void transform(const uint8_t block[64]);

    uint32_t state_[8];
    uint64_t bitCount_ = 0;
    uint8_t buffer_[64];
    size_t bufferLen_ = 0;
};

}  // namespace tsl
