#pragma once

// Minimal deterministic JSON value / parser / writer used by the TSLM model
// manifest, the SDF graph serialisation and the native command-line tools.
// Objects preserve insertion order so dumped manifests are byte-stable.

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tsl {

class Json {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    using Array = std::vector<Json>;
    using Member = std::pair<std::string, Json>;
    using Object = std::vector<Member>;

    Json() = default;
    Json(std::nullptr_t) {}
    Json(bool b) : type_(Type::Bool), bool_(b) {}
    Json(int v) : type_(Type::Number), number_(static_cast<double>(v)) {}
    Json(int64_t v) : type_(Type::Number), number_(static_cast<double>(v)) {}
    Json(uint32_t v) : type_(Type::Number), number_(static_cast<double>(v)) {}
    Json(uint64_t v) : type_(Type::Number), number_(static_cast<double>(v)) {}
    Json(float v) : type_(Type::Number), number_(static_cast<double>(v)) {}
    Json(double v) : type_(Type::Number), number_(v) {}
    Json(const char* s) : type_(Type::String), string_(s) {}
    Json(std::string s) : type_(Type::String), string_(std::move(s)) {}
    Json(std::string_view s) : type_(Type::String), string_(s) {}

    static Json array() { Json j; j.type_ = Type::Array; return j; }
    static Json object() { Json j; j.type_ = Type::Object; return j; }

    Type type() const { return type_; }
    bool isNull() const { return type_ == Type::Null; }
    bool isBool() const { return type_ == Type::Bool; }
    bool isNumber() const { return type_ == Type::Number; }
    bool isString() const { return type_ == Type::String; }
    bool isArray() const { return type_ == Type::Array; }
    bool isObject() const { return type_ == Type::Object; }

    bool asBool(bool fallback = false) const { return isBool() ? bool_ : fallback; }
    double asNumber(double fallback = 0.0) const { return isNumber() ? number_ : fallback; }
    int asInt(int fallback = 0) const { return isNumber() ? static_cast<int>(number_) : fallback; }
    int64_t asInt64(int64_t fallback = 0) const { return isNumber() ? static_cast<int64_t>(number_) : fallback; }
    float asFloat(float fallback = 0.0f) const { return isNumber() ? static_cast<float>(number_) : fallback; }
    std::string asString(std::string fallback = {}) const { return isString() ? string_ : std::move(fallback); }

    // Array access.
    size_t size() const;
    Json& push(Json value);
    const Json& at(size_t index) const;
    Json& at(size_t index);

    // Object access; operator[] inserts a null member when missing.
    bool contains(std::string_view key) const;
    const Json* find(std::string_view key) const;
    Json* find(std::string_view key);
    Json& operator[](std::string_view key);
    const Json& operator[](std::string_view key) const;
    void set(std::string_view key, Json value);
    const Object& members() const { return object_; }
    const Array& items() const { return array_; }
    Array& items() { return array_; }

    std::string dump(int indent = -1) const;
    static bool parse(std::string_view text, Json& out, std::string* error = nullptr);

private:
    void dumpTo(std::string& out, int indent, int depth) const;

    Type type_ = Type::Null;
    bool bool_ = false;
    double number_ = 0.0;
    std::string string_;
    Array array_;
    Object object_;
};

}  // namespace tsl
