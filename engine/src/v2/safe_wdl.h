// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>

namespace omega {
// Raw value and probabilities are expressed from the searching player's perspective.
inline float drawContemptCandidate(float raw, double win, double loss, double draw, double kappa) {
    if (kappa == 0.0 || loss >= 0.25 || win + draw <= 0.70)
        return raw;
    return static_cast<float>(std::clamp(win - loss - kappa * draw, -0.999, 0.999));
}

inline bool useDrawContempt(int rule, double kappa) {
    return rule == 1 && kappa != 0.0;  // Gomocup Standard
}

template<bool WithContempt, class Eval>
inline float leafValue(const Eval& e, int lo, int hi) {
    if constexpr (WithContempt) {
        if (lo == hi) return static_cast<float>(lo);
        if (lo == -1 && hi == 1) return e.contemptCandidate;
    }
    return e.value;
}
}
