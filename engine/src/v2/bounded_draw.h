#pragma once
#include "search/ab/pairing/f10/search.h"
#include <chrono>

namespace omega {
using DrawClock=std::chrono::steady_clock;

inline bool guardedBlackDefence(const f10::Board& board,const f10::Edges& edges,bool first,
                                const f10::Points& candidates,int ordinaryPre,f10::Proof& proof,
                                DrawClock::time_point deadline){
    const auto lastStart=deadline-std::chrono::microseconds(1400);
    if(DrawClock::now()>=lastStart)return false;
    auto guard=f10::buildGuard(board,edges);
    if(guard.impossible || DrawClock::now()>=deadline)return false;
    f10::Points order;
    auto add=[&](int m){
        if(f10::contains(candidates,m) && !f10::contains(order,m))order.push_back(m);
    };
    if(first){
        auto cover=f10::transversal(edges);
        for(int move:cover.one)add(move);
        for(int move:cover.robust)add(move);
        if(ordinaryPre>=0)add(ordinaryPre);
        for(int move:candidates)if(move>=0)add(move);
    }else add(f10::NoMove);
    for(int move:order){
        for(int tieOrder:{0,1}){
            if(DrawClock::now()>=lastStart)return false;
            f10::Proof candidate;
            if(f10::satisfy(guard,move,board.empty,candidate,tieOrder) && DrawClock::now()<deadline &&
               f10::verify(board,1,first,candidate) && DrawClock::now()<deadline){
                proof=std::move(candidate);return true;
            }
        }
    }
    return false;
}

// Use the upstream certificate construction and verifier. An unfinished or
// unguarded black defence cannot establish a WDL bound.
inline bool drawDefence(const f10::Board& board,int attacker,bool first,f10::Proof& proof,
                        DrawClock::time_point deadline) {
    if(DrawClock::now()>=deadline)return false;
    bool needsGuard=false;
    if(board.rule==f8::Renju && attacker==1){
        auto cheap=f10::cheapBlack(board,first);
        if(cheap.found){proof=std::move(cheap.proof);return DrawClock::now()<deadline;}
        needsGuard=!board.allFutureBlackMovesLegal();
    }
    f8::Family family(board,attacker);
    auto edges=f10::minimal(f10::Edges(family.edges.begin(),family.edges.begin()+family.size()));
    f10::Preferences pref(edges);
    auto candidates=f10::preplays(edges,first,board.empty,pref);
    for(int pre:candidates){
        if(DrawClock::now()>=deadline)return false;
        int hit=pre<0?0:pref.degree[pre];
        if((pre>=0 && !hit) || 2*(int(edges.size())-hit)>pref.twicePairCapacity)continue;
        f10::Proof candidate;
        if(!f10::pairCover(edges,pre,pref,candidate.pairs) &&
           !f10::pairCover(edges,pre,pref,candidate.pairs,1) &&
           !f10::reducedPairing(f10::residual(edges,pre),candidate.pairs))continue;
        candidate.pre=pre;
        if(needsGuard)return guardedBlackDefence(board,edges,first,candidates,pre,proof,deadline);
        if(DrawClock::now()<deadline && f10::verify(board,attacker,first,candidate) && DrawClock::now()<deadline){
            proof=std::move(candidate);return true;
        }
    }
    return false;
}
}
