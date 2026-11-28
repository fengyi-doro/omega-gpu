#pragma once
#include <algorithm>

namespace omega {
inline double proofMean(double sum, int visits, double estimate, int lo, int hi) {
    return std::clamp(visits ? sum / visits : estimate, double(lo), double(hi));
}

inline double edgeMean(double childMean, int visits, int pending, int childLo, int childHi,
                       double parentMean, double fpu) {
    const double lo = -childHi, hi = -childLo;
    if (!visits && !pending) return std::clamp(parentMean - fpu, lo, hi);
    const double virtualValue = std::clamp(parentMean - fpu - .12, lo, hi);
    return std::clamp((-visits * childMean + pending * virtualValue) / (visits + pending), lo, hi);
}
}
