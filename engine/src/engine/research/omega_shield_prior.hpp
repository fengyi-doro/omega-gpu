// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <ostream>
#include <vector>
namespace f50 {
// First policy channel from an existing B24 completion. Use actual game legality before proof/MCTS filters.
template<class BoardMap, class Legal>
std::array<float,225> fullBoardPolicy(const float* logits, const BoardMap& toCanonical, Legal isLegal) {
    std::array<float,225> prob{};
    std::array<bool,225> allowed{};
    float peak = -std::numeric_limits<float>::infinity();
    for (int a=0; a<225; ++a) {
        if (!(allowed[a]=isLegal(a))) continue;
        float l=logits[toCanonical[a]];
        if (!std::isfinite(l)) return {};
        peak=std::max(peak,l);
    }
    double total=0;
    for (int a=0; a<225; ++a)
        if (allowed[a]) total += (prob[a]=std::exp(logits[toCanonical[a]]-peak));
    if (total>0) for (float& p:prob) p=float(p/total);
    return prob;
}
// Append before TURN/YXNBEST in the existing Shield::start command buffer.
inline void writeShieldPrior(std::ostream& out, int rule, const std::vector<int>& history,
                             const std::array<float,225>& p) {
    const auto precision=out.precision();
    out << std::setprecision(std::numeric_limits<float>::max_digits10)
        << "INFO F50_PRIOR 1 0.5 0.85"
        << ' ' << rule << ' ' << history.size();
    for (int m:history) out << ' ' << m;
    for (float x:p) out << ' ' << x;
    out << '\n'; out.precision(precision);
}
} // namespace f50
