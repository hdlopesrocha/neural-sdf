#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace tsl {

struct Vec3f {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    Vec3f() = default;
    Vec3f(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    float& operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }
    float operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
    Vec3f operator+(const Vec3f& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3f operator-(const Vec3f& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3f operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3f operator/(float s) const { return {x / s, y / s, z / s}; }
    Vec3f operator-() const { return {-x, -y, -z}; }
    Vec3f& operator+=(const Vec3f& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3f& operator*=(float s) { x *= s; y *= s; z *= s; return *this; }
};

inline Vec3f operator*(float s, const Vec3f& v) { return v * s; }
inline float dot(const Vec3f& a, const Vec3f& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3f cross(const Vec3f& a, const Vec3f& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length(const Vec3f& v) { return std::sqrt(dot(v, v)); }
inline Vec3f normalize(const Vec3f& v) {
    float len = length(v);
    return len > 1e-12f ? v / len : Vec3f{0.0f, 1.0f, 0.0f};
}

struct Vec3d {
    double x = 0.0, y = 0.0, z = 0.0;
    Vec3d() = default;
    Vec3d(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}
    Vec3d(const Vec3f& v) : x(v.x), y(v.y), z(v.z) {}
    Vec3d operator+(const Vec3d& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3d operator-(const Vec3d& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3d operator*(double s) const { return {x * s, y * s, z * s}; }
    Vec3d operator/(double s) const { return {x / s, y / s, z / s}; }
    Vec3d operator-() const { return {-x, -y, -z}; }
};

struct Box3f {
    Vec3f min{0, 0, 0};
    Vec3f max{0, 0, 0};

    static Box3f empty() {
        Box3f b;
        b.min = {1e30f, 1e30f, 1e30f};
        b.max = {-1e30f, -1e30f, -1e30f};
        return b;
    }
    void expand(const Vec3f& p) {
        min.x = std::min(min.x, p.x); min.y = std::min(min.y, p.y); min.z = std::min(min.z, p.z);
        max.x = std::max(max.x, p.x); max.y = std::max(max.y, p.y); max.z = std::max(max.z, p.z);
    }
    void expand(const Box3f& b) { expand(b.min); expand(b.max); }
    Vec3f center() const { return (min + max) * 0.5f; }
    Vec3f size() const { return max - min; }
    bool contains(const Vec3f& p) const {
        return p.x >= min.x && p.y >= min.y && p.z >= min.z &&
               p.x <= max.x && p.y <= max.y && p.z <= max.z;
    }
    bool valid() const { return min.x <= max.x && min.y <= max.y && min.z <= max.z; }
};

// 3x3 matrix stored row-major; used for rotations in the SDF graph.
struct Mat3f {
    float m[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};

    static Mat3f identity() { return Mat3f{}; }
    static Mat3f rotationAxisAngle(Vec3f axis, float angle) {
        axis = normalize(axis);
        float c = std::cos(angle), s = std::sin(angle), t = 1.0f - c;
        float x = axis.x, y = axis.y, z = axis.z;
        Mat3f r;
        r.m[0] = t * x * x + c;     r.m[1] = t * x * y - s * z; r.m[2] = t * x * z + s * y;
        r.m[3] = t * x * y + s * z; r.m[4] = t * y * y + c;     r.m[5] = t * y * z - s * x;
        r.m[6] = t * x * z - s * y; r.m[7] = t * y * z + s * x; r.m[8] = t * z * z + c;
        return r;
    }
    Vec3f operator*(const Vec3f& v) const {
        return {m[0] * v.x + m[1] * v.y + m[2] * v.z,
                m[3] * v.x + m[4] * v.y + m[5] * v.z,
                m[6] * v.x + m[7] * v.y + m[8] * v.z};
    }
    Mat3f transposed() const {
        Mat3f t;
        t.m[0] = m[0]; t.m[1] = m[3]; t.m[2] = m[6];
        t.m[3] = m[1]; t.m[4] = m[4]; t.m[5] = m[7];
        t.m[6] = m[2]; t.m[7] = m[5]; t.m[8] = m[8];
        return t;
    }
    Mat3f operator*(const Mat3f& o) const {
        Mat3f r;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < 3; ++k) sum += m[i * 3 + k] * o.m[k * 3 + j];
                r.m[i * 3 + j] = sum;
            }
        }
        return r;
    }
    // Spectral-norm upper bound via Frobenius norm (conservative, cheap).
    float frobeniusNorm() const {
        float s = 0.0f;
        for (float v : m) s += v * v;
        return std::sqrt(s);
    }
};

inline uint32_t floatToBits(float v) {
    uint32_t u;
    __builtin_memcpy(&u, &v, sizeof(u));
    return u;
}
inline float bitsToFloat(uint32_t u) {
    float v;
    __builtin_memcpy(&v, &u, sizeof(v));
    return v;
}

}  // namespace tsl
