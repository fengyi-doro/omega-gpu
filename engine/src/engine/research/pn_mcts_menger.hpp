// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "vct_algebra.hpp"  // F17 15x15 board, exact fives and recursive Renju fouls
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace f22 {

struct Interval {
    int lo = -1, hi = 1;  // local side to move
    bool closed() const { return lo == hi; }
    Interval negate() const { return {-hi, -lo}; }
    Interval intersect(Interval b) const {
        Interval out{std::max(lo,b.lo), std::min(hi,b.hi)};
        if (out.lo > out.hi) throw std::logic_error("contradictory certificates");
        return out;
    }
};

using Count = uint32_t;
inline constexpr Count Infinity = std::numeric_limits<Count>::max();
struct Numbers {
    Count pn = 1, dn = 1;  // fixed proposition: root player can force a win
    bool operator==(const Numbers&) const = default;
};
inline Count proofSum(Count a, Count b) {
    if (a == Infinity || b == Infinity) return Infinity;
    return Count(std::min<uint64_t>(Infinity-1, uint64_t(a)+b));
}
inline Numbers fromBounds(Interval local, bool rootToMove, Numbers unresolved = {}) {
    const Interval root = rootToMove ? local : local.negate();
    if (root.lo == 1) return {0,Infinity};
    if (root.hi < 1) return {Infinity,0};  // a draw disproves root-win
    return unresolved;
}
struct Backup {
    bool rootToMove;
    Interval byMoves{-1,-1};
    Numbers counts;
    explicit Backup(bool rootTurn)
        : rootToMove(rootTurn), counts(rootTurn ? Numbers{Infinity,0} : Numbers{0,Infinity}) {}
    void add(Interval child, Numbers proof, bool track = true) {
        const Interval edge = child.negate();
        byMoves.lo = std::max(byMoves.lo,edge.lo);
        byMoves.hi = std::max(byMoves.hi,edge.hi);
        if (!track) return;
        if (rootToMove) {
            counts.pn=std::min(counts.pn,proof.pn); counts.dn=proofSum(counts.dn,proof.dn);
        } else {
            counts.pn=proofSum(counts.pn,proof.pn); counts.dn=std::min(counts.dn,proof.dn);
        }
    }
};
inline Count orderingKey(Numbers n, bool rootTurn) { return rootTurn ? n.pn : n.dn; }
// Competition ranks (1,1,3). Sort only on a changed child key; slot order stays stable.
inline void ranks(std::span<const Count> keys, std::span<uint16_t> out) {
    if (keys.size()!=out.size() || keys.size()>225) throw std::invalid_argument("15x15 action count");
    std::array<Count,225> sorted;
    std::copy(keys.begin(),keys.end(),sorted.begin());
    auto end=sorted.begin()+keys.size();
    std::sort(sorted.begin(),end);
    for (size_t i=0;i<keys.size();++i)
        out[i]=uint16_t(1+(std::lower_bound(sorted.begin(),end,keys[i])-sorted.begin()));
}
inline double rankBonus(double beta, uint16_t rank, size_t branches) {
    return beta*(1.-double(rank)/double(branches));
}

using f17::Board;
using f17::Mask;
using f17::Rule;
inline Mask singleton(int p) { Mask m; m.add(p); return m; }

struct Threat {
    int gain=-1, left=-1, right=-1;  // one immediate five, or one specific straight-four promotion
    Mask stops;                      // legal local disruptions of that continuation
    bool immediate() const { return left<0; }
};
struct Family {
    std::vector<Threat> edges;
    Mask empty, winningReplies, counterFours;
    bool applicable=false;           // legal alternating nonterminal game history supplied by host
};
struct Intersection {
    Mask common;
    int emptyEdge=-1, first=-1, second=-1; // disjoint nonempty pair; optional witness
};
inline Intersection intersect(const Family& h) {
    Intersection r;
    r.common=h.empty;
    for (size_t i=0;i<h.edges.size();++i) {
        const Mask e=h.edges[i].stops;
        r.common=r.common&e;
        if (!e.any() && r.emptyEdge<0) r.emptyEdge=int(i);
    }
    if (!r.common.any() && r.emptyEdge<0) {
        for (size_t j=1;j<h.edges.size();++j) for (size_t i=0;i<j;++i)
            if (!(h.edges[i].stops&h.edges[j].stops).any()) {
                r.first=int(i); r.second=int(j); return r;
            }
    }
    return r;
}

namespace detail {
class LegalReplies {
    const Board& b;
    int defender;
    Rule rule;
    std::array<int8_t,225> cache{};
public:
    LegalReplies(const Board& board,int side,Rule r) : b(board),defender(side),rule(r) {}
    bool legal(int p) {
        if (rule==Rule::Standard || defender==1) return true;  // caller supplies an empty cell
        if (!cache[p]) cache[p]=f17::detail::blackMove(b,p)<=f17::detail::ExactFive ? 1 : -1;
        return cache[p]>0;
    }
    Mask filter(Mask m) {
        if (rule==Rule::Standard || defender==1) return m;
        Mask out;
        while (m.any()) { int p=m.pop(); if (legal(p)) out.add(p); }
        return out;
    }
};
inline void addPromotion(Family& h,const Board& b,Rule rule,int attacker,
                         int gain,int left,int right,LegalReplies& legal) {
    Mask stops=singleton(gain)|singleton(left)|singleton(right);
    if (rule==Rule::Renju && attacker==0) {
        Mask reads;
        if (f17::detail::blackMove(b,gain,&reads)!=f17::detail::Legal) return;
        // Re-test every empty cell read by recursive black adjudication, including remote dependencies.
        // Outside this trace the identical decision path remains valid after a quiet white placement.
        Mask remote=(reads&h.empty)&~stops;
        while (remote.any()) {
            int p=remote.pop();
            if (f17::detail::blackMove(b.with(p,1),gain)>f17::detail::ExactFive) stops.add(p);
        }
    }
    h.edges.push_back({gain,left,right,legal.filter(stops)});
}
} // namespace detail

// Run on the actual defender-to-move state. The host certifies the preceding history.
inline Family prepare(const Board& b,Rule rule,int defender) {
    using namespace f17::detail;
    Family h;
    if ((rule!=Rule::Renju && rule!=Rule::Standard) || unsigned(defender)>1 ||
        b.black.count()-b.white.count()!=defender || (b.black&b.white).any() ||
        (b.occupied()&~geometry.playable).any() || terminal(b,rule)) return h;
    h.applicable=true;
    const int attacker=1-defender;
    const Mask own=b.stones(attacker), occupied=b.occupied();
    h.empty=geometry.playable&~occupied;
    h.winningReplies=completions(b,defender,exact(rule,defender));
    const Mask attackWins=completions(b,attacker,exact(rule,attacker));
    Mask wins=attackWins;
    detail::LegalReplies legal(b,defender,rule);
    while (wins.any()) {
        const int p=wins.pop();
        h.edges.push_back({p,-1,-1,legal.filter(singleton(p))});
    }
    const size_t immediate=h.edges.size();
    // Four contiguous cells with three attacker stones, an empty promotion, and two winning endpoints.
    for (int d=0;d<4;++d) {
        const int s=directions[d][0]+16*directions[d][1];
        Mask open=geometry.openStarts[d]&~(occupied.left(s)|occupied.right(4*s));
        if (exact(rule,attacker)) open=open&~(own.left(2*s)|own.right(5*s));
        for (int hole=0;hole<4;++hole) {
            Mask starts=open&~occupied.right(hole*s);
            for (int k=0;k<4;++k) if (k!=hole) starts=starts&own.right(k*s);
            while (starts.any()) {
                const int p=starts.pop(), gain=offset(p,d,hole);
                if (!attackWins.has(gain))
                    detail::addPromotion(h,b,rule,attacker,gain,offset(p,d,-1),offset(p,d,4),legal);
            }
        }
    }
    if (h.edges.size()>immediate && !h.winningReplies.any()) {
        Mask candidates=fourGains(b,defender,rule);
        while (candidates.any()) {
            const int p=candidates.pop();
            if (legal.legal(p) && anchoredFour(b.with(p,defender),p,defender,rule).any()) h.counterFours.add(p);
        }
    }
    return h;
}

enum class Decision { Unknown, DefenderWin, Restrict, DefenderLoss };
struct Verdict {
    Decision decision=Decision::Unknown;
    Mask allowed;                  // intersect with the host legal list, only on Restrict
    int winningMove=-1;
};
inline Verdict decide(const Family& h,const Intersection& hit) {
    if (!h.applicable || h.edges.empty()) {
        Mask win=h.winningReplies;
        if (h.applicable && win.any()) return {Decision::DefenderWin,win,win.pop()};
        return {};
    }
    if (h.winningReplies.any()) {
        Mask win=h.winningReplies; int p=win.pop();
        return {Decision::DefenderWin,h.winningReplies,p};
    }
    Mask tempo=h.counterFours;
    for (const Threat& t:h.edges) if (t.immediate()) tempo=tempo&t.stops;
    const Mask allowed=hit.common|tempo;
    if (allowed.any()) return {Decision::Restrict,allowed,-1};
    return {Decision::DefenderLoss,{},-1};
}

// Offline exact set cover and packing, with witnesses. The real-time rule needs only intersect()/decide().
struct Extremes {
    int tau=0, nu=0; // tau=-1 means an empty edge makes a transversal impossible
    Mask transversal;
    std::vector<int> packing;
};
namespace detail {
inline void pack(const Family& h,size_t next,Mask used,std::vector<int>& chosen,std::vector<int>& best) {
    if (chosen.size()>best.size()) best=chosen;
    for (size_t i=next;i<h.edges.size() && chosen.size()+h.edges.size()-i>best.size();++i) {
        Mask e=h.edges[i].stops;
        if (!e.any() || (used&e).any()) continue;
        chosen.push_back(int(i)); pack(h,i+1,used|e,chosen,best); chosen.pop_back();
    }
}
inline void cover(const Family& h,Mask used,int n,Extremes& out) {
    Mask branch,disjoint;
    int narrowest=226, lower=0;
    for (const Threat& t:h.edges) if (!(used&t.stops).any()) {
        const int k=t.stops.count();
        if (k<narrowest) { narrowest=k; branch=t.stops; }
        if (!(disjoint&t.stops).any()) { disjoint=disjoint|t.stops; ++lower; }
    }
    if (narrowest==226) { if (n<out.tau) { out.tau=n; out.transversal=used; } return; }
    if (n+lower>=out.tau) return;
    while (branch.any()) cover(h,used|singleton(branch.pop()),n+1,out);
}
} // namespace detail
inline Extremes exact(const Family& h) {
    Extremes out;
    if (h.edges.empty()) return out;
    std::vector<int> chosen;
    detail::pack(h,0,{},chosen,out.packing); out.nu=int(out.packing.size());
    for (const Threat& t:h.edges) {
        Mask e=t.stops;
        if (!e.any()) { out.tau=-1; out.transversal={}; return out; }
        if (!(out.transversal&e).any()) out.transversal.add(e.pop());
    }
    out.tau=out.transversal.count();
    detail::cover(h,{},0,out);
    return out;
}
} // namespace f22
