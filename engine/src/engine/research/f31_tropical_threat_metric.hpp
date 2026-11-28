// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "vct_algebra.hpp" // F17 bitboards, exact-five convention and recursive Renju rules.
namespace f31 {
using f17::Board; using f17::Mask; using f17::Rule; using f17::detail::Segment;
inline constexpr int infinity = 7;
struct Profile { int distance = infinity, fork = 0; };
inline bool ordinary(const Board& b, int p, int side, Rule r) {
    if (r == Rule::Renju && side == 0) return f17::detail::blackMove(b,p) == f17::detail::Legal;
    return !f17::detail::wonHere(b.with(p,side),p,side,r);
}
inline int cost(const Board& b, int side, Rule r, const Segment& w, Mask& holes) {
    const Mask own = b.stones(side), enemy = b.stones(1-side);
    if ((enemy&w.body).any() || (f17::detail::exact(r,side) && (own&w.ends).any())) return infinity;
    holes = w.body & ~own;
    const int k = holes.count();
    if (k <= 1) return k;
    if (k != 2) return infinity;
    Mask order = holes;
    while (order.any()) {
        if (ordinary(b,order.pop(),side,r))
            return 2 + int(!(w.ends & ~b.occupied()).any());
    }
    return infinity;
}
// Cache one nonterminal root. after() accepts only its legal placement children.
class Metric {
    Board base;
    Rule rule;
    std::array<std::vector<const Segment*>,2> near;
    Profile scan(const Board& b, int side, int gain) const {
        Profile result;
        for (const Segment* w : near[side]) {
            Mask holes;
            result.distance = std::min(result.distance,cost(b,side,rule,*w,holes));
        }
        std::array<std::pair<Mask,int>,20> branches;
        int n = 0;
        if (gain >= 0) for (const auto& w : f17::detail::geometry.through[gain][1]) {
            Mask holes;
            int d = cost(b,side,rule,w,holes);
            result.distance = std::min(result.distance,d);
            if (d == infinity || !holes.any()) continue;
            for (int j=0; j<n; ++j) if (!(holes&branches[j].first).any())
                result.fork = std::max(result.fork,4-std::max(d,branches[j].second));
            branches[n++] = {holes,d};
        }
        return result;
    }
public:
    Metric(const Board& b, Rule r) : base(b), rule(r) {
        for (int c=0;c<2;++c) for (const auto& w : f17::detail::geometry.fives)
            if (!(b.stones(1-c)&w.body).any() && (b.stones(c)&w.body).count()>=3)
                near[c].push_back(&w);
    }
    Profile root(int side) const { return scan(base,side,-1); }
    std::pair<Profile,Profile> after(int side, int move) const {
        Board b = base.with(move,side);
        return {scan(b,side,move),scan(b,1-side,-1)};
    }
};
struct Witness { int gain=-1, first=-1, second=-1; };
// Attacker to move on a valid nonterminal board. A missing witness leaves the value open.
inline Witness winInTwo(const Board& b, int side, Rule r) {
    using namespace f17::detail;
    Mask immediate = completions(b,side,exact(r,side));
    if (immediate.any()) return {immediate.pop()};
    Mask counters = completions(b,1-side,exact(r,1-side));
    if (counters.count()>1) return {};
    Mask gains = fourGains(b,side,r);
    if (counters.any()) gains = gains & counters;
    while (gains.any()) {
        int gain = gains.pop();
        Mask ends = anchoredFour(b.with(gain,side),gain,side,r);
        if (ends.count()<2 || !ordinary(b,gain,side,r)) continue;
        int first = ends.pop();
        return {gain,first,ends.pop()};
    }
    return {};
}
} // namespace f31
