#include "src/neural/IntervalLipschitz.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace tsl {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;

struct IV {
    std::vector<double> lo, hi;
    size_t size() const { return lo.size(); }
};

void sinInterval(double lo, double hi, double& outLo, double& outHi) {
    if (!(hi >= lo)) { outLo = outHi = 0.0; return; }
    if (hi - lo >= kTwoPi) { outLo = -1.0; outHi = 1.0; return; }
    const double s0 = std::sin(lo), s1 = std::sin(hi);
    double mn = std::min(s0, s1), mx = std::max(s0, s1);
    const double kmax = std::ceil((lo - kPi / 2.0) / kTwoPi);
    const double xmax = kPi / 2.0 + kTwoPi * kmax;
    if (xmax <= hi) mx = 1.0;
    const double kmin = std::ceil((lo + kPi / 2.0) / kTwoPi);
    const double xmin = -kPi / 2.0 + kTwoPi * kmin;
    if (xmin <= hi) mn = -1.0;
    outLo = std::min(std::max(mn, -1.0), 1.0);
    outHi = std::min(std::max(mx, -1.0), 1.0);
    // small outward rounding margin
    outLo = std::max(-1.0, outLo - 1e-12);
    outHi = std::min(1.0, outHi + 1e-12);
}

void cosInterval(double lo, double hi, double& outLo, double& outHi) {
    sinInterval(lo + kPi / 2.0, hi + kPi / 2.0, outLo, outHi);
}

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-std::min(std::max(x, -80.0), 80.0))); }

void mulInterval(double alo, double ahi, double blo, double bhi, double& lo, double& hi) {
    const double p1 = alo * blo, p2 = alo * bhi, p3 = ahi * blo, p4 = ahi * bhi;
    lo = std::min(std::min(p1, p2), std::min(p3, p4));
    hi = std::max(std::max(p1, p2), std::max(p3, p4));
}

void activationInterval(const std::vector<double>& plo, const std::vector<double>& phi,
                        const std::string& act, std::vector<double>& lo, std::vector<double>& hi) {
    const size_t n = plo.size();
    lo.resize(n); hi.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const double a = plo[i], b = phi[i];
        if (act == "relu") {
            lo[i] = std::max(a, 0.0); hi[i] = std::max(b, 0.0);
        } else if (act == "tanh") {
            lo[i] = std::tanh(a); hi[i] = std::tanh(b);
        } else if (act == "sigmoid") {
            lo[i] = sigmoid(a); hi[i] = sigmoid(b);
        } else if (act == "softplus") {
            auto f = [](double x) { const double ax = std::fabs(x); return std::log1p(std::exp(-ax)) + std::max(x, 0.0); };
            lo[i] = f(a); hi[i] = f(b);
        } else if (act == "sine") {
            sinInterval(a, b, lo[i], hi[i]);
        } else if (act == "silu") {
            const double fa = a * sigmoid(a), fb = b * sigmoid(b);
            double l = std::min(fa, fb), h = std::max(fa, fb);
            const double xmin = -1.278464542761074;
            if (a <= xmin && b >= xmin) l = std::min(l, -0.2784645428);
            lo[i] = l; hi[i] = h;
        } else {
            lo[i] = a; hi[i] = b;
        }
    }
}

void activationDerivativeInterval(const std::vector<double>& plo, const std::vector<double>& phi,
                                  const std::string& act, std::vector<double>& dlo, std::vector<double>& dhi) {
    const size_t n = plo.size();
    dlo.resize(n); dhi.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const double a = plo[i], b = phi[i];
        if (act == "relu") {
            dlo[i] = (b < 0.0) ? 0.0 : ((a > 0.0) ? 1.0 : 0.0);
            dhi[i] = (b < 0.0) ? 0.0 : 1.0;
        } else if (act == "tanh") {
            const double absLo = (a <= 0.0 && b >= 0.0) ? 0.0 : std::min(std::fabs(a), std::fabs(b));
            const double absHi = std::max(std::fabs(a), std::fabs(b));
            const double tl = std::tanh(absLo), th = std::tanh(absHi);
            dlo[i] = std::max(1.0 - th * th, 0.0);
            dhi[i] = std::max(1.0 - tl * tl, 0.0);
        } else if (act == "sigmoid") {
            const double yl = sigmoid(a), yh = sigmoid(b);
            const double vl = yl * (1.0 - yl), vh = yh * (1.0 - yh);
            dlo[i] = std::max(std::min(vl, vh), 0.0);
            dhi[i] = (yl <= 0.5 && yh >= 0.5) ? 0.25 : std::max(vl, vh);
        } else if (act == "softplus") {
            dlo[i] = sigmoid(a); dhi[i] = sigmoid(b);
        } else if (act == "sine") {
            cosInterval(a, b, dlo[i], dhi[i]);
        } else if (act == "silu") {
            auto fp = [](double x) { const double s = sigmoid(x); return s * (1.0 + x * (1.0 - s)); };
            const double va = fp(a), vb = fp(b);
            double l = std::min(va, vb), h = std::max(va, vb);
            const double r1 = -2.399357280515468, r2 = 2.399357280515467;
            if (a <= r1 && b >= r1) l = std::min(l, -0.0998394);
            if (a <= r2 && b >= r2) h = std::max(h, 1.0998394);
            dlo[i] = l; dhi[i] = h;
        } else {
            dlo[i] = 0.0; dhi[i] = 1.0;
        }
    }
}

void linearInterval(const IV& h, const std::vector<float>& W, const std::vector<float>& b,
                    int in, int out, std::vector<double>& olo, std::vector<double>& ohi) {
    olo.assign(out, 0.0); ohi.assign(out, 0.0);
    for (int j = 0; j < out; ++j) {
        double lo = b.empty() ? 0.0 : static_cast<double>(b[j]);
        double hi = lo;
        for (int i = 0; i < in; ++i) {
            const double w = static_cast<double>(W[static_cast<size_t>(i) * out + j]);
            if (w >= 0.0) {
                lo += w * h.lo[i]; hi += w * h.hi[i];
            } else {
                lo += w * h.hi[i]; hi += w * h.lo[i];
            }
        }
        olo[j] = lo; ohi[j] = hi;
    }
}

}  // namespace

IntervalLipschitzResult localIntervalLipschitzBound(const NeuralSdf& neural, const Vec3f& center,
                                                    const Vec3f& halfExtent, const Box3f& box) {
    IntervalLipschitzResult out;
    for (int a = 0; a < 3; ++a) {
        if (!std::isfinite(box.min[a]) || !std::isfinite(box.max[a]) || box.max[a] < box.min[a] ||
            !(halfExtent[a] > 0.0f) || !std::isfinite(halfExtent[a])) {
            out.reason = "invalid interval box or model bounds";
            return out;
        }
    }
    const std::string enc = neural.encoding();
    if (enc == "hash" || enc == "fourier_hash" || neural.hashNumLevels() > 0) {
        out.reason = "interval certification supports Fourier/plain MLP encodings only (hash grid excluded)";
        return out;
    }
    if (enc != "fourier" && enc != "none") {
        out.reason = "unsupported encoding for interval certification: " + enc;
        return out;
    }
    std::array<double, 3> qlo, qhi;
    for (int a = 0; a < 3; ++a) {
        qlo[a] = (static_cast<double>(box.min[a]) - center[a]) / halfExtent[a];
        qhi[a] = (static_cast<double>(box.max[a]) - center[a]) / halfExtent[a];
    }
    std::vector<double> zlo, zhi;
    std::vector<std::array<double, 3>> dLo, dHi;  // derivative of each encoded feature wrt q
    const bool includeRaw = (enc == "none") || neural.fourierIncludeInput();
    if (includeRaw) {
        for (int a = 0; a < 3; ++a) {
            zlo.push_back(qlo[a]); zhi.push_back(qhi[a]);
            std::array<double, 3> dl{0, 0, 0}, dh{0, 0, 0};
            dl[a] = dh[a] = 1.0;
            dLo.push_back(dl); dHi.push_back(dh);
        }
    }
    if (enc == "fourier") {
        const int nf = neural.fourierNumFrequencies();
        const int rows = 3 * nf;
        const auto& fw = neural.fourierWeight();
        if (static_cast<int>(fw.size()) < rows * 3) {
            out.reason = "Fourier weight block dimensions mismatch interval path";
            return out;
        }
        std::vector<double> projLo(rows), projHi(rows), sinLo(rows), sinHi(rows), cosLo(rows), cosHi(rows);
        for (int r = 0; r < rows; ++r) {
            double lo = 0.0, hi = 0.0;
            for (int a = 0; a < 3; ++a) {
                const double w = fw[static_cast<size_t>(r) * 3 + a];
                if (w >= 0.0) { lo += w * qlo[a]; hi += w * qhi[a]; }
                else { lo += w * qhi[a]; hi += w * qlo[a]; }
            }
            projLo[r] = lo; projHi[r] = hi;
            sinInterval(lo, hi, sinLo[r], sinHi[r]);
            cosInterval(lo, hi, cosLo[r], cosHi[r]);
        }
        for (int r = 0; r < rows; ++r) {
            zlo.push_back(sinLo[r]); zhi.push_back(sinHi[r]);
            std::array<double, 3> dl{}, dh{};
            for (int a = 0; a < 3; ++a) {
                const double w = fw[static_cast<size_t>(r) * 3 + a];
                const double p1 = w * cosLo[r], p2 = w * cosHi[r];
                dl[a] = std::min(p1, p2); dh[a] = std::max(p1, p2);
            }
            dLo.push_back(dl); dHi.push_back(dh);
        }
        for (int r = 0; r < rows; ++r) {
            zlo.push_back(cosLo[r]); zhi.push_back(cosHi[r]);
            std::array<double, 3> dl{}, dh{};
            for (int a = 0; a < 3; ++a) {
                const double w = -static_cast<double>(fw[static_cast<size_t>(r) * 3 + a]);
                const double p1 = w * sinLo[r], p2 = w * sinHi[r];
                dl[a] = std::min(p1, p2); dh[a] = std::max(p1, p2);
            }
            dLo.push_back(dl); dHi.push_back(dh);
        }
    }
    IV z{zlo, zhi};
    const auto& layers = neural.layers();
    if (layers.empty()) { out.reason = "model has no MLP layers"; return out; }
    IV h = z;
    std::vector<IV> actDeriv;
    for (size_t li = 0; li < layers.size(); ++li) {
        const auto& layer = layers[li];
        if (layer.W == nullptr || layer.b == nullptr || layer.in <= 0 || layer.out <= 0) {
            out.reason = "unresolved MLP weights in interval path";
            return out;
        }
        std::vector<double> plo, phi;
        linearInterval(h, *layer.W, *layer.b, layer.in, layer.out, plo, phi);
        if (li + 1 < layers.size()) {
            std::vector<double> dl, dh, nlo, nhi;
            activationDerivativeInterval(plo, phi, neural.activation(), dl, dh);
            actDeriv.push_back(IV{dl, dh});
            activationInterval(plo, phi, neural.activation(), nlo, nhi);
            h = IV{nlo, nhi};
        } else {
            // store last pre-activation for output width validation
            if (layer.out != 1) { out.reason = "final layer output dimension is not 1"; return out; }
        }
    }
    // reverse interval adjoints
    const auto& last = layers.back();
    IV adj;
    adj.lo.resize(last.in); adj.hi.resize(last.in);
    for (int i = 0; i < last.in; ++i) {
        const double w = static_cast<double>((*last.W)[static_cast<size_t>(i)]);
        adj.lo[i] = w; adj.hi[i] = w;
    }
    for (int li = static_cast<int>(layers.size()) - 2; li >= 0; --li) {
        const auto& dl = actDeriv[static_cast<size_t>(li)].lo;
        const auto& dh = actDeriv[static_cast<size_t>(li)].hi;
        IV aPre;
        aPre.lo.resize(adj.size()); aPre.hi.resize(adj.size());
        for (size_t j = 0; j < adj.size(); ++j) {
            mulInterval(adj.lo[j], adj.hi[j], dl[j], dh[j], aPre.lo[j], aPre.hi[j]);
        }
        const auto& layer = layers[static_cast<size_t>(li)];
        IV ain;
        ain.lo.assign(layer.in, 0.0); ain.hi.assign(layer.in, 0.0);
        for (int i = 0; i < layer.in; ++i) {
            double lo = 0.0, hi = 0.0;
            for (int j = 0; j < layer.out; ++j) {
                const double w = static_cast<double>((*layer.W)[static_cast<size_t>(i) * layer.out + j]);
                if (w >= 0.0) { lo += w * aPre.lo[j]; hi += w * aPre.hi[j]; }
                else { lo += w * aPre.hi[j]; hi += w * aPre.lo[j]; }
            }
            ain.lo[i] = lo; ain.hi[i] = hi;
        }
        adj = std::move(ain);
    }
    if (adj.size() != zlo.size()) {
        out.reason = "interval adjoint/feature dimension mismatch";
        return out;
    }
    double gLo[3] = {0.0, 0.0, 0.0}, gHi[3] = {0.0, 0.0, 0.0};
    for (size_t k = 0; k < zlo.size(); ++k) {
        for (int a = 0; a < 3; ++a) {
            double pl, ph;
            mulInterval(adj.lo[k], adj.hi[k], dLo[k][a], dHi[k][a], pl, ph);
            gLo[a] += pl; gHi[a] += ph;
        }
    }
    double sumSq = 0.0;
    for (int a = 0; a < 3; ++a) {
        const double ha = static_cast<double>(halfExtent[a]);
        const double l = gLo[a] / ha, u = gHi[a] / ha;
        const double am = std::max(std::fabs(l), std::fabs(u));
        out.gradAbsMax[a] = am;
        sumSq += am * am;
    }
    out.supported = true;
    out.bound = std::sqrt(sumSq) * (1.0 + 1e-9);
    return out;
}

}  // namespace tsl
