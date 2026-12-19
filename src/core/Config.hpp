#pragma once

// Small validated configuration wrapper over Json: loads a JSON object from a
// file, exposes typed lookups with defaults and explicit required-field errors.

#include <string>
#include <string_view>

#include "src/core/Json.hpp"

namespace tsl {

class Config {
public:
    bool loadFile(const std::string& path, std::string* error = nullptr);
    bool loadText(std::string_view text, std::string* error = nullptr);

    const Json& root() const { return root_; }
    Json& root() { return root_; }
    bool valid() const { return valid_; }

    bool has(std::string_view key) const { return root_.contains(key); }
    std::string getString(std::string_view key, const std::string& fallback = {}) const;
    double getNumber(std::string_view key, double fallback = 0.0) const;
    int getInt(std::string_view key, int fallback = 0) const;
    bool getBool(std::string_view key, bool fallback = false) const;

private:
    Json root_;
    bool valid_ = false;
};

bool readTextFile(const std::string& path, std::string& out, std::string* error = nullptr);
bool writeTextFile(const std::string& path, std::string_view text, std::string* error = nullptr);

}  // namespace tsl
