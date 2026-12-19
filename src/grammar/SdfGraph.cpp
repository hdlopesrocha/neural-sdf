#include "src/grammar/SdfGraph.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace tsl {

namespace {

inline float jsonNum(const Json& obj, const char* key, float fallback = 0.0f) {
    const Json* j = obj.find(key);
    return (j && j->isNumber()) ? j->asFloat() : fallback;
}

inline Vec3f jsonVec3(const Json& obj, const char* key, Vec3f fallback = Vec3f{0, 0, 0}) {
    const Json* j = obj.find(key);
    if (!j || !j->isArray() || j->size() < 3) return fallback;
    return Vec3f(j->at(0).asFloat(), j->at(1).asFloat(), j->at(2).asFloat());
}

// 2-component parameter (x, z) used by terrain segment primitives.
inline Vec3f jsonVec2(const Json& obj, const char* key, Vec3f fallback = Vec3f{0, 0, 0}) {
    const Json* j = obj.find(key);
    if (!j || !j->isArray() || j->size() < 2) return fallback;
    return Vec3f(j->at(0).asFloat(), j->at(1).asFloat(), 0.0f);
}

inline Vec3f axisNormalize(const Vec3f& a) {
    return normalize(a);
}

// R = I + a [r]_x + b [r]_x^2 with a = sin(t)/t, b = (1-cos t)/t^2.
inline void rotationMatrix(const Vec3f& r, float R[3][3]) {
    const float rx = r.x, ry = r.y, rz = r.z;
    const float t2 = rx * rx + ry * ry + rz * rz + 1e-12f;
    const float t = std::sqrt(t2);
    const float a = std::sin(t) / t;
    const float b = (1.0f - std::cos(t)) / t2;
    R[0][0] = 1.0f - b * (ry * ry + rz * rz);
    R[0][1] = -a * rz + b * rx * ry;
    R[0][2] = a * ry + b * rx * rz;
    R[1][0] = a * rz + b * rx * ry;
    R[1][1] = 1.0f - b * (rx * rx + rz * rz);
    R[1][2] = -a * rx + b * ry * rz;
    R[2][0] = -a * ry + b * rx * rz;
    R[2][1] = a * rx + b * ry * rz;
    R[2][2] = 1.0f - b * (rx * rx + ry * ry);
}

inline float smoothMin(float a, float b, float k) {
    const float kk = k + 1e-12f;
    float h = 0.5f + 0.5f * (b - a) / kk;
    h = std::clamp(h, 0.0f, 1.0f);
    return b + (a - b) * h - kk * h * (1.0f - h);
}

inline float segmentDist2D(float px, float pz, float ax, float az, float bx, float bz) {
    const float dx = bx - ax, dz = bz - az;
    const float denom = dx * dx + dz * dz + 1e-12f;
    float t = ((px - ax) * dx + (pz - az) * dz) / denom;
    t = std::clamp(t, 0.0f, 1.0f);
    const float cx = ax + t * dx, cz = az + t * dz;
    return std::sqrt((px - cx) * (px - cx) + (pz - cz) * (pz - cz));
}

inline float smoothstep01(float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

}  // namespace

bool SdfGraph::load(const Json& graphJson, std::string* error) {
    json_ = graphJson;
    nodes_.clear();
    root_ = -1;
    if (!graphJson.isObject()) {
        if (error) *error = "graph must be a JSON object";
        return false;
    }
    const Json& nodesJson = graphJson["nodes"];
    if (!nodesJson.isArray() || nodesJson.size() == 0) {
        if (error) *error = "graph.nodes must be a non-empty array";
        return false;
    }
    for (size_t i = 0; i < nodesJson.size(); ++i) {
        const Json& nj = nodesJson.at(i);
        Node n;
        n.id = nj["id"].asInt(static_cast<int>(i));
        n.kind = nj["kind"].asString();
        n.op = nj["op"].asString();
        n.params = nj["params"];
        n.feature = nj["feature"].asString();
        const Json& inputs = nj["inputs"];
        if (inputs.isArray()) {
            for (size_t k = 0; k < inputs.size(); ++k) n.inputs.push_back(inputs.at(k).asInt(-1));
        }
        if (n.id != static_cast<int>(i)) {
            if (error) *error = "graph node ids must equal their topological index";
            return false;
        }
        if (n.kind.empty()) {
            if (n.op == "input") n.kind = "input";
            else if (n.op.rfind("macro:", 0) == 0) n.kind = "macro";
            else n.kind = n.inputs.empty() ? "primitive" : "operator";
        }
        nodes_.push_back(std::move(n));
    }
    root_ = graphJson["root"].asInt(static_cast<int>(nodes_.size()) - 1);
    return valid(error);
}

bool SdfGraph::valid(std::string* error) const {
    if (nodes_.empty()) {
        if (error) *error = "graph has no nodes";
        return false;
    }
    if (root_ < 0 || root_ >= static_cast<int>(nodes_.size())) {
        if (error) *error = "graph root out of range";
        return false;
    }
    for (size_t i = 0; i < nodes_.size(); ++i) {
        const Node& n = nodes_[i];
        if (n.kind == "macro" || n.kind == "input") {
            if (error) *error = "graph contains unexpanded macro/input nodes";
            return false;
        }
        if (n.kind == "primitive") {
            if (!n.inputs.empty()) {
                if (error) *error = "primitive node with inputs at " + std::to_string(i);
                return false;
            }
            static const char* kPrims[] = {
                "plane", "sphere", "ellipsoid", "box", "rounded_box", "capsule", "cylinder", "cone",
                "torus", "heightfield_patch", "ridge_segment", "valley_segment", "channel_segment",
                "cliff_segment"};
            bool known = false;
            for (const char* p : kPrims) if (n.op == p) { known = true; break; }
            if (!known) {
                if (error) *error = "unknown primitive: " + n.op;
                return false;
            }
        } else if (n.kind == "operator") {
            size_t arity = (n.op == "transform" || n.op == "rotation" || n.op == "scaling" ||
                            n.op == "bounded_deformation" || n.op == "repeat") ? 1u : 2u;
            if (n.inputs.size() != arity) {
                if (error) *error = "operator " + n.op + " has wrong arity";
                return false;
            }
            for (int inp : n.inputs) {
                if (inp < 0 || inp >= static_cast<int>(i)) {
                    if (error) *error = "operator input is not topological";
                    return false;
                }
            }
            static const char* kOps[] = {
                "union", "intersection", "subtraction", "smooth_union", "smooth_intersection",
                "smooth_subtraction", "transform", "rotation", "scaling", "bounded_deformation", "repeat"};
            bool known = false;
            for (const char* o : kOps) if (n.op == o) { known = true; break; }
            if (!known) {
                if (error) *error = "unknown operator: " + n.op;
                return false;
            }
        } else {
            if (error) *error = "unknown node kind: " + n.kind;
            return false;
        }
    }
    return true;
}

float SdfGraph::eval(const Vec3f& p) const { return evalNode(root_, p.x, p.y, p.z); }

void SdfGraph::evalBatch(const Vec3f* points, size_t count, float* out) const {
    for (size_t i = 0; i < count; ++i) out[i] = eval(points[i]);
}

float SdfGraph::evalNode(int id, float px, float py, float pz) const {
    const Node& n = nodes_[id];
    if (n.kind == "primitive") return evalPrimitive(n, px, py, pz);
    return evalOperator(n, px, py, pz);
}

float SdfGraph::evalPrimitive(const Node& n, float px, float py, float pz) const {
    const Json& P = n.params;
    const std::string& op = n.op;
    if (op == "plane") {
        const Vec3f nn = jsonVec3(P, "n", Vec3f{0, 1, 0});
        return nn.x * px + nn.y * py + nn.z * pz - jsonNum(P, "offset");
    }
    if (op == "sphere") {
        const Vec3f c = jsonVec3(P, "center");
        const float r = jsonNum(P, "radius", 1.0f);
        return std::sqrt((px - c.x) * (px - c.x) + (py - c.y) * (py - c.y) + (pz - c.z) * (pz - c.z)) - r;
    }
    if (op == "ellipsoid") {
        const Vec3f c = jsonVec3(P, "center");
        const Vec3f r = jsonVec3(P, "radii", Vec3f{1, 1, 1});
        const float ux = (px - c.x) / r.x, uy = (py - c.y) / r.y, uz = (pz - c.z) / r.z;
        const float rmin = std::min(r.x, std::min(r.y, r.z));
        return (std::sqrt(ux * ux + uy * uy + uz * uz) - 1.0f) * rmin;
    }
    if (op == "box" || op == "rounded_box") {
        const Vec3f c = jsonVec3(P, "center");
        const Vec3f h = jsonVec3(P, "half_extents", Vec3f{1, 1, 1});
        const float r = (op == "rounded_box") ? jsonNum(P, "round", 0.0f) : 0.0f;
        const float qx = std::fabs(px - c.x) - (h.x - r);
        const float qy = std::fabs(py - c.y) - (h.y - r);
        const float qz = std::fabs(pz - c.z) - (h.z - r);
        const float ox = std::max(qx, 0.0f), oy = std::max(qy, 0.0f), oz = std::max(qz, 0.0f);
        const float outside = std::sqrt(ox * ox + oy * oy + oz * oz);
        const float inside = std::min(std::max(std::max(qx, qy), qz), 0.0f);
        return outside + inside - r;
    }
    if (op == "capsule" || op == "cone") {
        const Vec3f a = jsonVec3(P, "a");
        const Vec3f b = jsonVec3(P, "b", Vec3f{0, 1, 0});
        const float dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
        const float denom = dx * dx + dy * dy + dz * dz + 1e-12f;
        float t = ((px - a.x) * dx + (py - a.y) * dy + (pz - a.z) * dz) / denom;
        t = std::clamp(t, 0.0f, 1.0f);
        const float qx = px - (a.x + t * dx), qy = py - (a.y + t * dy), qz = pz - (a.z + t * dz);
        const float dist = std::sqrt(qx * qx + qy * qy + qz * qz);
        if (op == "capsule") return dist - jsonNum(P, "radius", 1.0f);
        const float ra = jsonNum(P, "ra", 1.0f), rb = jsonNum(P, "rb", 0.5f);
        return dist - (ra + (rb - ra) * t);
    }
    if (op == "cylinder") {
        const Vec3f c = jsonVec3(P, "center");
        const Vec3f u = axisNormalize(jsonVec3(P, "axis", Vec3f{0, 1, 0}));
        const float qx = px - c.x, qy = py - c.y, qz = pz - c.z;
        const float axial = qx * u.x + qy * u.y + qz * u.z;
        const float rx = qx - axial * u.x, ry = qy - axial * u.y, rz = qz - axial * u.z;
        const float radial = std::sqrt(rx * rx + ry * ry + rz * rz);
        const float dRad = radial - jsonNum(P, "radius", 1.0f);
        const float dAx = std::fabs(axial) - jsonNum(P, "half_height", 1.0f);
        const float ox = std::max(dRad, 0.0f), oy = std::max(dAx, 0.0f);
        return std::sqrt(ox * ox + oy * oy) + std::min(std::max(dRad, dAx), 0.0f);
    }
    if (op == "torus") {
        const Vec3f c = jsonVec3(P, "center");
        const Vec3f u = axisNormalize(jsonVec3(P, "axis", Vec3f{0, 1, 0}));
        const float qx = px - c.x, qy = py - c.y, qz = pz - c.z;
        const float axial = qx * u.x + qy * u.y + qz * u.z;
        const float rx = qx - axial * u.x, ry = qy - axial * u.y, rz = qz - axial * u.z;
        const float radial = std::sqrt(rx * rx + ry * ry + rz * rz);
        const float dr = radial - jsonNum(P, "major_radius", 5.0f);
        return std::sqrt(dr * dr + axial * axial) - jsonNum(P, "minor_radius", 1.0f);
    }
    if (op == "ridge_segment" || op == "valley_segment" || op == "channel_segment" || op == "cliff_segment") {
        const Vec3f a = jsonVec2(P, "a");
        const Vec3f b = jsonVec2(P, "b");
        const float u = segmentDist2D(px, pz, a.x, a.y, b.x, b.y);
        if (op == "ridge_segment") {
            const float w = jsonNum(P, "half_width", 100.0f);
            const float H = jsonNum(P, "height", 10.0f);
            const float slope = H / (w + 1e-9f);
            const float s = std::sqrt(1.0f + slope * slope);
            const float ridgeH = jsonNum(P, "crest_y", 0.0f) - slope * u;
            return std::max((py - ridgeH) / s, u - w);
        }
        if (op == "valley_segment") {
            const float w = jsonNum(P, "half_width", 100.0f);
            const float depth = jsonNum(P, "depth", 10.0f);
            const float slope = depth / (w + 1e-9f);
            const float s = std::sqrt(1.0f + slope * slope);
            const float floorY = jsonNum(P, "rim_y", 0.0f) - depth + slope * u;
            return std::max((floorY - py) / s, u - w);
        }
        if (op == "channel_segment") {
            const float w = jsonNum(P, "half_width", 100.0f);
            const float depth = jsonNum(P, "depth", 10.0f);
            const float fw = std::clamp(jsonNum(P, "flat_half_width", 0.0f), 0.0f, 0.99f * w);
            const float span = w - fw + 1e-9f;
            const float t = std::clamp((u - fw) / span, 0.0f, 1.0f);
            const float floorY = jsonNum(P, "rim_y", 0.0f) - depth + depth * smoothstep01(t);
            const float maxSlope = 1.5f * depth / span;
            const float s = std::sqrt(1.0f + maxSlope * maxSlope);
            return std::max((floorY - py) / s, u - w);
        }
        const float th = jsonNum(P, "half_thickness", 1.0f);
        const float top = jsonNum(P, "top_y", 1.0f), base = jsonNum(P, "base_y", 0.0f);
        return std::max(std::max(u - th, py - top), base - py);
    }
    if (op == "heightfield_patch") {
        const float cx = jsonNum(P, "center_x"), cz = jsonNum(P, "center_z");
        const float sx = jsonNum(P, "size_x", 1.0f), sz = jsonNum(P, "size_z", 1.0f);
        const Json& hj = P["heights"];
        const int nu = static_cast<int>(hj.size());
        const int nv = (nu > 0) ? static_cast<int>(hj.at(0).size()) : 0;
        if (nu <= 0 || nv <= 0) return 1e6f;
        auto interp = [&](float coord, int count, int &i0, float &f) -> void {
            const float t = std::clamp(coord, 0.0f, 1.0f) * static_cast<float>(count - 1);
            i0 = (count > 1) ? static_cast<int>(std::floor(t)) : 0;
            if (i0 > count - 2) i0 = count - 2;
            if (i0 < 0) i0 = 0;
            f = t - static_cast<float>(i0);
        };
        const float tx = (px - (cx - 0.5f * sx)) / sx;
        const float tz = (pz - (cz - 0.5f * sz)) / sz;
        int iu = 0, iv = 0;
        float fu = 0.0f, fv = 0.0f;
        interp(tx, nu, iu, fu);
        interp(tz, nv, iv, fv);
        const int iu1 = std::min(iu + 1, nu - 1);
        const int iv1 = std::min(iv + 1, nv - 1);
        auto H = [&](int i, int j) -> float { return hj.at(i).at(j).asFloat(); };
        const float h00 = H(iu, iv), h10 = H(iu1, iv), h01 = H(iu, iv1), h11 = H(iu1, iv1);
        const float h = (1 - fu) * (1 - fv) * h00 + fu * (1 - fv) * h10 + (1 - fu) * fv * h01 + fu * fv * h11;
        // derivatives wrt x and z (piecewise bilinear; matches the tensor path)
        const float du = static_cast<float>(nu - 1) / sx;
        const float dv = static_cast<float>(nv - 1) / sz;
        const float dhdu = (1 - fv) * (h10 - h00) + fv * (h11 - h01);
        const float dhdv = (1 - fu) * (h01 - h00) + fu * (h11 - h10);
        const float dhdx = dhdu * du;
        const float dhdz = dhdv * dv;
        const float s = std::sqrt(1.0f + dhdx * dhdx + dhdz * dhdz);
        return (py - h) / s;
    }
    return 1e6f;
}

float SdfGraph::evalOperator(const Node& n, float px, float py, float pz) const {
    const Json& P = n.params;
    const std::string& op = n.op;
    if (op == "union" || op == "intersection" || op == "subtraction" ||
        op == "smooth_union" || op == "smooth_intersection" || op == "smooth_subtraction") {
        const float a = evalNode(n.inputs[0], px, py, pz);
        const float b = evalNode(n.inputs[1], px, py, pz);
        if (op == "union") return std::min(a, b);
        if (op == "intersection") return std::max(a, b);
        if (op == "subtraction") return std::max(a, -b);
        const float k = jsonNum(P, "k", 1.0f);
        if (op == "smooth_union") return smoothMin(a, b, k);
        if (op == "smooth_intersection") return -smoothMin(-a, -b, k);
        return -smoothMin(-a, b, k);
    }
    if (op == "transform") {
        const Vec3f t = jsonVec3(P, "t");
        const Vec3f rot = jsonVec3(P, "rotation");
        const float s = jsonNum(P, "scale", 1.0f);
        float R[3][3];
        rotationMatrix(rot, R);
        const float dx = px - t.x, dy = py - t.y, dz = pz - t.z;
        const float lx = (R[0][0] * dx + R[1][0] * dy + R[2][0] * dz) / s;
        const float ly = (R[0][1] * dx + R[1][1] * dy + R[2][1] * dz) / s;
        const float lz = (R[0][2] * dx + R[1][2] * dy + R[2][2] * dz) / s;
        return s * evalNode(n.inputs[0], lx, ly, lz);
    }
    if (op == "rotation") {
        const Vec3f rot = jsonVec3(P, "rotation");
        float R[3][3];
        rotationMatrix(rot, R);
        const float lx = R[0][0] * px + R[1][0] * py + R[2][0] * pz;
        const float ly = R[0][1] * px + R[1][1] * py + R[2][1] * pz;
        const float lz = R[0][2] * px + R[1][2] * py + R[2][2] * pz;
        return evalNode(n.inputs[0], lx, ly, lz);
    }
    if (op == "scaling") {
        const float s = jsonNum(P, "scale", 1.0f);
        return s * evalNode(n.inputs[0], px / s, py / s, pz / s);
    }
    if (op == "bounded_deformation") {
        const float amp = jsonNum(P, "amplitude", 0.0f);
        const Vec3f d = jsonVec3(P, "direction", Vec3f{0, 1, 0});
        const Vec3f f = jsonVec3(P, "frequency");
        const float phase = jsonNum(P, "phase", 0.0f);
        const float w = std::sin(2.0f * 3.14159265358979323846f * (f.x * px + f.y * py + f.z * pz) + phase) * amp;
        return evalNode(n.inputs[0], px + d.x * w, py + d.y * w, pz + d.z * w);
    }
    if (op == "repeat") {
        const Vec3f period = jsonVec3(P, "period", Vec3f{100, 0, 100});
        const Vec3f count = jsonVec3(P, "count", Vec3f{1, 1, 1});
        const int cx = static_cast<int>(std::lround(count.x));
        const int cy = static_cast<int>(std::lround(count.y));
        const int cz = static_cast<int>(std::lround(count.z));
        float result = 1e30f;
        for (int i = 0; i < cx; ++i) {
            const float ox = (static_cast<float>(i) - 0.5f * (cx - 1)) * period.x;
            for (int j = 0; j < cy; ++j) {
                const float oy = (static_cast<float>(j) - 0.5f * (cy - 1)) * period.y;
                for (int k = 0; k < cz; ++k) {
                    const float oz = (static_cast<float>(k) - 0.5f * (cz - 1)) * period.z;
                    result = std::min(result, evalNode(n.inputs[0], px - ox, py - oy, pz - oz));
                }
            }
        }
        return result;
    }
    return 1e6f;
}

}  // namespace tsl
