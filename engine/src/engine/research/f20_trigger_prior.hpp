#pragma once
#include <algorithm>
#include <cmath>

namespace f20 {
// Ranked visits and side-to-move W-L values at the verification decision.
inline double risk(double n1, double n2, double q1, double q2,
                   bool disagrees, double cpu_score, bool has_cpu) {
    const double competition = n1 + n2 > 0 ? 2 * n2 / (n1 + n2) : 0;
    const double reversal = n2 > 0 ? std::clamp(q2 - q1, 0., 1.) : 0;
    const double sharp = has_cpu ? std::min(1., std::abs(cpu_score) / 600.) : 0;
    // Round products to binary64 before summing so a fused multiply-add cannot move threshold ties.
    const volatile double v = .30 * competition, q = .20 * reversal, s = .15 * sharp;
    return .35 * (has_cpu && disagrees) + v + q + s;
}
inline bool trigger(bool eligible, double score, double threshold) {
    return eligible && score >= threshold;
}
inline double conditional_alpha(double p1, double p2, bool disagrees, double cpu_score) {
    const double uncertainty = p1 + p2 > 0 ? 2 * p2 / (p1 + p2) : 0;
    return .07 + .38 * (.55 * disagrees + .25 * uncertainty
                         + .20 * std::min(1., std::abs(cpu_score) / 600.));
}
enum class Pool { linear, kl };
// at(i) returns a writable floating-point reference to an admissible root edge.
// Start each call from the GPU masses. An absent PV falls back to the GPU.
template<class At>
bool fuse(int count, int pv, double alpha, Pool op, At at, bool separatePv = false) {
    if (count <= 0 || !std::isfinite(alpha) || alpha < 0 || alpha > 1) return false;
    double total = 0;
    for (int i = 0; i < count; ++i) {
        const double p = at(i);
        if (!(p >= 0) || !std::isfinite(p)) return false;
        total += p;
    }
    if (!(total > 0) || !std::isfinite(total)) return false;
    if (pv < 0 || pv >= count) alpha = 0;
    const double tail = .10 / count;
    auto mass = [&](int i) {
        const double g = double(at(i)) / total;
        const double c = separatePv ? (count == 1 ? 1. : i == pv ? .90 : .10 / (count - 1))
                                    : tail + (i == pv ? .90 : 0.);
        if (alpha == 0) return g;
        if (alpha == 1) return c;
        if (op == Pool::linear) return (1 - alpha) * g + alpha * c;
        return g > 0 ? std::exp((1 - alpha) * std::log(g) + alpha * std::log(c)) : 0.;
    };
    double norm = 0;
    for (int i = 0; i < count; ++i) norm += mass(i);
    for (int i = 0; i < count; ++i) at(i) = mass(i) / norm;
    return true;
}
} // namespace f20
