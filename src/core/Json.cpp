#include "src/core/Json.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace tsl {

namespace {

struct Parser {
    std::string_view text;
    size_t pos = 0;
    std::string* error = nullptr;

    bool fail(const std::string& message) {
        if (error) {
            *error = message + " at byte " + std::to_string(pos);
        }
        return false;
    }

    void skipWs() {
        while (pos < text.size()) {
            char c = text[pos];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos;
            } else {
                break;
            }
        }
    }

    bool parseValue(Json& out, int depth) {
        if (depth > 200) return fail("nesting too deep");
        skipWs();
        if (pos >= text.size()) return fail("unexpected end of input");
        char c = text[pos];
        if (c == '{') return parseObject(out, depth);
        if (c == '[') return parseArray(out, depth);
        if (c == '"') {
            std::string s;
            if (!parseString(s)) return false;
            out = Json(std::move(s));
            return true;
        }
        if (c == 't') return parseLiteral("true", Json(true), out);
        if (c == 'f') return parseLiteral("false", Json(false), out);
        if (c == 'n') return parseLiteral("null", Json(nullptr), out);
        if (c == '-' || (c >= '0' && c <= '9')) return parseNumber(out);
        return fail("unexpected character");
    }

    bool parseLiteral(std::string_view lit, Json value, Json& out) {
        if (text.substr(pos, lit.size()) != lit) return fail("invalid literal");
        pos += lit.size();
        out = std::move(value);
        return true;
    }

    bool parseNumber(Json& out) {
        size_t start = pos;
        if (text[pos] == '-') ++pos;
        while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') ++pos;
        if (pos < text.size() && text[pos] == '.') {
            ++pos;
            while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') ++pos;
        }
        if (pos < text.size() && (text[pos] == 'e' || text[pos] == 'E')) {
            ++pos;
            if (pos < text.size() && (text[pos] == '+' || text[pos] == '-')) ++pos;
            while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') ++pos;
        }
        std::string token(text.substr(start, pos - start));
        char* end = nullptr;
        double v = std::strtod(token.c_str(), &end);
        if (end == token.c_str() || *end != '\0') return fail("invalid number");
        out = Json(v);
        return true;
    }

    static void appendUtf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool parseHex4(uint32_t& value) {
        if (pos + 4 > text.size()) return fail("truncated unicode escape");
        value = 0;
        for (int i = 0; i < 4; ++i) {
            char c = text[pos++];
            value <<= 4;
            if (c >= '0' && c <= '9') value |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') value |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') value |= static_cast<uint32_t>(c - 'A' + 10);
            else return fail("invalid hex digit");
        }
        return true;
    }

    bool parseString(std::string& out) {
        if (text[pos] != '"') return fail("expected string");
        ++pos;
        out.clear();
        while (pos < text.size()) {
            char c = text[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= text.size()) return fail("truncated escape");
                char e = text[pos++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parseHex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (pos + 2 <= text.size() && text[pos] == '\\' && text[pos + 1] == 'u') {
                                pos += 2;
                                uint32_t low = 0;
                                if (!parseHex4(low)) return false;
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                            }
                        }
                        appendUtf8(out, cp);
                        break;
                    }
                    default: return fail("invalid escape");
                }
            } else {
                out.push_back(c);
            }
        }
        return fail("unterminated string");
    }

    bool parseArray(Json& out, int depth) {
        ++pos;  // [
        out = Json::array();
        skipWs();
        if (pos < text.size() && text[pos] == ']') { ++pos; return true; }
        while (true) {
            Json item;
            if (!parseValue(item, depth + 1)) return false;
            out.push(std::move(item));
            skipWs();
            if (pos >= text.size()) return fail("unterminated array");
            if (text[pos] == ',') { ++pos; continue; }
            if (text[pos] == ']') { ++pos; return true; }
            return fail("expected ',' or ']'");
        }
    }

    bool parseObject(Json& out, int depth) {
        ++pos;  // {
        out = Json::object();
        skipWs();
        if (pos < text.size() && text[pos] == '}') { ++pos; return true; }
        while (true) {
            skipWs();
            if (pos >= text.size() || text[pos] != '"') return fail("expected object key");
            std::string key;
            if (!parseString(key)) return false;
            skipWs();
            if (pos >= text.size() || text[pos] != ':') return fail("expected ':'");
            ++pos;
            Json value;
            if (!parseValue(value, depth + 1)) return false;
            out.set(key, std::move(value));
            skipWs();
            if (pos >= text.size()) return fail("unterminated object");
            if (text[pos] == ',') { ++pos; continue; }
            if (text[pos] == '}') { ++pos; return true; }
            return fail("expected ',' or '}'");
        }
    }
};

void escapeString(std::string& out, const std::string& s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
}

}  // namespace

size_t Json::size() const {
    if (isArray()) return array_.size();
    if (isObject()) return object_.size();
    return 0;
}

Json& Json::push(Json value) {
    if (!isArray()) type_ = Type::Array;
    array_.push_back(std::move(value));
    return array_.back();
}

const Json& Json::at(size_t index) const {
    static const Json kNull;
    if (!isArray() || index >= array_.size()) return kNull;
    return array_[index];
}

Json& Json::at(size_t index) {
    if (!isArray()) type_ = Type::Array;
    if (index >= array_.size()) array_.resize(index + 1);
    return array_[index];
}

bool Json::contains(std::string_view key) const { return find(key) != nullptr; }

const Json* Json::find(std::string_view key) const {
    if (!isObject()) return nullptr;
    for (const auto& m : object_) {
        if (m.first == key) return &m.second;
    }
    return nullptr;
}

Json* Json::find(std::string_view key) {
    if (!isObject()) return nullptr;
    for (auto& m : object_) {
        if (m.first == key) return &m.second;
    }
    return nullptr;
}

Json& Json::operator[](std::string_view key) {
    if (!isObject()) {
        type_ = Type::Object;
        object_.clear();
    }
    for (auto& m : object_) {
        if (m.first == key) return m.second;
    }
    object_.emplace_back(std::string(key), Json());
    return object_.back().second;
}

const Json& Json::operator[](std::string_view key) const {
    static const Json kNull;
    const Json* j = find(key);
    return j ? *j : kNull;
}

void Json::set(std::string_view key, Json value) {
    if (!isObject()) {
        type_ = Type::Object;
        object_.clear();
    }
    for (auto& m : object_) {
        if (m.first == key) {
            m.second = std::move(value);
            return;
        }
    }
    object_.emplace_back(std::string(key), std::move(value));
}

std::string Json::dump(int indent) const {
    std::string out;
    dumpTo(out, indent, 0);
    if (indent >= 0) out.push_back('\n');
    return out;
}

void Json::dumpTo(std::string& out, int indent, int depth) const {
    auto newline = [&](int d) {
        if (indent >= 0) {
            out.push_back('\n');
            out.append(static_cast<size_t>(indent * d), ' ');
        }
    };
    switch (type_) {
        case Type::Null: out += "null"; break;
        case Type::Bool: out += bool_ ? "true" : "false"; break;
        case Type::Number: {
            if (std::isfinite(number_) && number_ == std::floor(number_) &&
                std::fabs(number_) < 9.0e15) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "%.0f", number_);
                out += buf;
            } else if (std::isfinite(number_)) {
                char buf[40];
                std::snprintf(buf, sizeof(buf), "%.9g", number_);
                out += buf;
            } else {
                out += "0";
            }
            break;
        }
        case Type::String: escapeString(out, string_); break;
        case Type::Array: {
            out.push_back('[');
            for (size_t i = 0; i < array_.size(); ++i) {
                if (i) out.push_back(',');
                if (indent >= 0) newline(depth + 1);
                array_[i].dumpTo(out, indent, depth + 1);
            }
            if (!array_.empty() && indent >= 0) newline(depth);
            out.push_back(']');
            break;
        }
        case Type::Object: {
            out.push_back('{');
            for (size_t i = 0; i < object_.size(); ++i) {
                if (i) out.push_back(',');
                if (indent >= 0) newline(depth + 1);
                escapeString(out, object_[i].first);
                out.push_back(':');
                if (indent >= 0) out.push_back(' ');
                object_[i].second.dumpTo(out, indent, depth + 1);
            }
            if (!object_.empty() && indent >= 0) newline(depth);
            out.push_back('}');
            break;
        }
    }
}

bool Json::parse(std::string_view text, Json& out, std::string* error) {
    Parser p{text, 0, error};
    if (!p.parseValue(out, 0)) return false;
    p.skipWs();
    if (p.pos != text.size()) {
        p.fail("trailing characters after JSON value");
        return false;
    }
    return true;
}

}  // namespace tsl
