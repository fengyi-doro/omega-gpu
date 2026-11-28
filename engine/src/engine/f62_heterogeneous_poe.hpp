// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace f62 {
struct Weights {
    double policy, value, policy_temperature, value_temperature;
    bool valid() const noexcept {
        return policy >= 0 && policy <= 1 && value >= 0 && value <= 1 &&
               policy_temperature > 0 && std::isfinite(policy_temperature) &&
               value_temperature > 0 && std::isfinite(value_temperature);
    }
};
inline float policy_logit(float b24, float mix9, const Weights& w) {
    return float((1 - w.policy) * b24 + w.policy * mix9 / w.policy_temperature);
}
inline double log_odds(double u) {
    u = std::clamp(u, 1e-7, 1.0 - 1e-7);
    return std::log(u) - std::log1p(-u);
}
inline double expected_score(double b24, double mix9, const Weights& w) {
    if (w.value == 0) return b24;
    double z = (1 - w.value) * log_odds(b24) +
               w.value * log_odds(mix9) / w.value_temperature;
    double e = std::exp(-std::abs(z));
    return z >= 0 ? 1 / (1 + e) : e / (1 + e);
}
// Both inputs use the physical board order. legal[a] includes the proof mask.
inline std::array<double,225> policy(const std::array<float,225>& b24,
    const std::array<float,225>& mix9, const std::array<bool,225>& legal,
    const Weights& w) {
    if (!w.valid()) throw std::invalid_argument("F62 weights");
    std::array<double,225> p{};
    double peak = -INFINITY;
    for (int a=0; a<225; ++a) if (legal[a]) {
        p[a] = policy_logit(b24[a],mix9[a],w);
        if (!std::isfinite(p[a])) throw std::invalid_argument("nonfinite policy");
        peak = std::max(peak,p[a]);
    }
    if (!std::isfinite(peak)) throw std::invalid_argument("empty legal set");
    double sum = 0;
    for (int a=0; a<225; ++a) if (legal[a]) sum += (p[a] = std::exp(p[a]-peak));
    for (double& v : p) v /= sum;
    return p;
}
} // namespace f62
