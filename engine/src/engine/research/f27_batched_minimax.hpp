// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace f27 {
struct Bounds { double lo = -1, hi = 1; };
inline Bounds negate(Bounds b) { return {-b.hi, -b.lo}; }
inline bool closed(Bounds b) { return b.lo == b.hi; }
inline double bounded(double v, Bounds b) { return std::clamp(v, b.lo, b.hi); }

// Supply every legal edge, or certify that each omitted edge loses, to set complete.
inline Bounds propagate(Bounds local, const std::vector<Bounds>& children, bool complete) {
    if (children.empty()) return local;
    Bounds parent{-1, complete ? -1.0 : 1.0};
    for (auto child : children) {
        auto edge = negate(child);
        parent.lo = std::max(parent.lo, edge.lo);
        parent.hi = std::max(parent.hi, edge.hi);
    }
    parent = {std::max(local.lo, parent.lo), std::min(local.hi, parent.hi)};
    if (parent.lo > parent.hi) throw std::logic_error("inconsistent proof bounds");
    return parent;
}
inline double blend(double q, double mm, double alpha, Bounds edge) {
    return bounded((1-alpha)*q + alpha*mm, edge);
}
inline int batch(int rows) { if (rows>16) throw std::out_of_range("batch width"); return rows<=0 ? 0 : rows==1 ? 1 : rows<=4 ? 4 : rows<=8 ? 8 : 16; }
inline int affordable(int rows, std::int64_t left, std::int64_t cpu, const std::array<std::int64_t,17>& price) {
    for (int n=std::min(rows,16); n>0; --n)
        if (n*cpu+price[batch(n)]<=left) return n;
    return 0;
}

struct View { Bounds proof; double value; bool ready; int witness; };
template<class P> struct Wave { Bounds model; int move; std::vector<P> needs; };

// inspect(p) returns a side-to-move View. ordered(p) returns (move, child) in
// policy order, including any certified lower-bound witness. P is a stable handle.
template<class P, class Inspect, class Ordered>
Wave<P> frontier(P p, int depth, Inspect& inspect, Ordered& ordered) {
    const View s = inspect(p);
    if (closed(s.proof)) return {s.proof,s.witness,{}};
    if (!s.ready) return {s.proof,-1,{p}};
    if (depth<=0) {
        double v=bounded(s.value,s.proof);
        return {{v,v},-1,{}};
    }
    std::vector<Wave<P>> branches;
    Bounds value{-1,-1};
    int best=-1;
    for (auto [move,child] : ordered(p)) {
        auto branch=frontier(child,depth-1,inspect,ordered);
        branch.model=negate(branch.model);
        if (move==s.witness) branch.model.lo=std::max(branch.model.lo,s.proof.lo);
        if (best<0 || branch.model.lo>value.lo) { best=move; value.lo=branch.model.lo; }
        value.hi=std::max(value.hi,branch.model.hi);
        branches.push_back(std::move(branch));
    }
    if (best<0) throw std::logic_error("missing candidate at open node");
    value={bounded(value.lo,s.proof),bounded(value.hi,s.proof)};
    Wave<P> result{value,best,{}};
    if (closed(value)) return result;
    std::size_t longest=0;
    for (const auto& b : branches) if (b.model.hi>value.lo) longest=std::max(longest,b.needs.size());
    for (std::size_t i=0;i<longest;++i)
        for (const auto& b : branches)
            if (b.model.hi>value.lo && i<b.needs.size()) result.needs.push_back(b.needs[i]);
    return result;
}
// issue stops at the deadline. safe resolves proof witnesses and rechecks the legal fallback.
template<class P, class Inspect, class Ordered, class Issue, class Safe>
int deepen(P root, int maxDepth, int fallback, Inspect inspect, Ordered ordered, Issue issue, Safe safe) {
    for (int d=1;d<=maxDepth;++d) for (;;) {
        auto w=frontier(root,d,inspect,ordered);
        if (closed(w.model)) { if (w.move>=0) fallback=w.move; break; }
        if (w.needs.empty() || !issue(w.needs)) return safe(fallback);
    }
    return safe(fallback);
}
} // namespace f27
