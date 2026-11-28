// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "research/f48_neural_dfpn_vct.hpp"

// The search and complete certificate share a single deadline. Each omitted
// defence has a recorded legal completion or an explicit double threat.
namespace omega::dfpn {
using namespace f17;
inline const f48::Node& lookup(const f48::Search& s,const Board& b,int last) {
    return s.table.at(f48::Search::Key{b.black.w,b.white.w,last});
}
// Materialize all compulsory defense edges while the deadline still applies.
// Each omitted reply is represented by the recorded completion or promotion coordinates.
inline Certificate materialize(const f48::Search& s,const Board& b) {
    const auto& root=lookup(s,b,-1);
    int side=s.attacker,m=root.move;
    if (root.pn || m<0) throw std::logic_error("unproved attack");
    s.timer.poll();
    auto p=std::make_shared<Proof>();p->gain=m;
    auto after=b.with(m,side);
    if (detail::wonHere(after,m,side,s.rule)) return p;
    auto points=detail::anchoredFour(after,m,side,s.rule);
    if (points.any()) {
        p->block=points.pop(); p->plies=3;
        if (points.any()) {p->kind=Kind::Fork;p->other=points.pop();return p;}
        if (detail::forbidden(after,p->block,1-side,s.rule,nullptr,&s.timer)) {p->kind=Kind::FoulFour;return p;}
        p->kind=Kind::ForcedFour;
    } else {
        p->kind=Kind::LiveThree;p->usesThree=true;p->plies=5;
        p->extensions=detail::extensions(after,m,side,s.rule,&s.timer);
        if (p->extensions.empty()) throw std::logic_error("missing promotion");
    }
    const auto& defense=lookup(s,after,m);
    if (defense.dn) throw std::logic_error("unproved defense");
    for (const auto& edge: defense.children) {
        int reply=edge.first;
        auto q=materialize(s,after.with(reply,1-side));
        p->edges.push_back({reply,q});
        p->plies=std::max(p->plies,2+q->plies);p->usesThree|=q->usesThree;
    }
    if (p->kind==Kind::ForcedFour && (p->edges.size()!=1 || p->edges[0].reply!=p->block))
        throw std::logic_error("unique legal block missing");
    return p;
}

inline Certificate prove(const Board& board,int side,Rule rule,Clock::time_point deadline,uint64_t cap) {
    f48::Search search(rule,side,1,deadline,cap);
    if(search.find(board,45)<0)return {};
    try{
        auto result=materialize(search,board);
        return Clock::now()<deadline?result:Certificate{};
    }catch(const detail::Cutoff&){return {};}
}
}
