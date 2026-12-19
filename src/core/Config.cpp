#include "src/core/Config.hpp"

#include <fstream>
#include <sstream>

namespace tsl {

bool readTextFile(const std::string& path, std::string& out, std::string* error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (error) *error = "cannot open file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

bool writeTextFile(const std::string& path, std::string_view text, std::string* error) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        if (error) *error = "cannot write file: " + path;
        return false;
    }
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!out) {
        if (error) *error = "write failed: " + path;
        return false;
    }
    return true;
}

bool Config::loadFile(const std::string& path, std::string* error) {
    std::string text;
    if (!readTextFile(path, text, error)) {
        valid_ = false;
        return false;
    }
    return loadText(text, error);
}

bool Config::loadText(std::string_view text, std::string* error) {
    Json parsed;
    if (!Json::parse(text, parsed, error)) {
        valid_ = false;
        return false;
    }
    if (!parsed.isObject()) {
        if (error) *error = "config root must be a JSON object";
        valid_ = false;
        return false;
    }
    root_ = std::move(parsed);
    valid_ = true;
    return true;
}

std::string Config::getString(std::string_view key, const std::string& fallback) const {
    const Json* j = root_.find(key);
    return (j && j->isString()) ? j->asString() : fallback;
}

double Config::getNumber(std::string_view key, double fallback) const {
    const Json* j = root_.find(key);
    return (j && j->isNumber()) ? j->asNumber() : fallback;
}

int Config::getInt(std::string_view key, int fallback) const {
    const Json* j = root_.find(key);
    return (j && j->isNumber()) ? j->asInt() : fallback;
}

bool Config::getBool(std::string_view key, bool fallback) const {
    const Json* j = root_.find(key);
    return (j && j->isBool()) ? j->asBool() : fallback;
}

}  // namespace tsl
