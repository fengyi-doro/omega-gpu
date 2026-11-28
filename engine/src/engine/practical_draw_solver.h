// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "practical_draw.h"
#include "../v2/bounded_draw.h"

namespace omega {
namespace {
// For each currently viable five, count its remaining holes. Subtract the
// pressure removed by the opponent's best single block before ranking it.
int attackingWindows(const f10::Board& position,int defender,int move){
    f10::Board child=position;
    child.put(move,defender);
    if(child.finished)return 1000000000;
    std::array<int,225> blocked{};
    constexpr std::array<int,6> weight{0,8192,128,10,1,0};
    int total=0;
    for(size_t i=0;i<child.live[defender].size();++i){
        for(auto word=child.live[defender][i];word;word&=word-1){
            const auto& line=f8::geometry.lines[64*i+std::countr_zero(word)];
            int empty=0;
            for(int p:line.p)empty+=child.empty.has(p);
            const int w=weight[empty];
            total+=w;
            if(w)for(int p:line.p)if(child.empty.has(p))blocked[p]+=w;
        }
    }
    const int afterBlock=total-*std::max_element(blocked.begin(),blocked.end());
    return 32*afterBlock+std::min(256,total);
}
}

PracticalDraw chooseDrawAttack(State* state,const Features& board,const uint8_t* legal,int count,
                               int witness,DrawDefencePlan& plan,Clock::time_point deadline){
    PracticalDraw choice;
    choice.move=witness;
    if(count<2 || board.rule<1 || board.rule>2 || state->terminal!=2 ||
       witness<0 || Clock::now()>=deadline)return choice;
    const int side=board.ply%2;
    f10::Board position{f8::Rule(board.rule)};
    for(int p=0;p<225;++p)if(board.cells[p])position.put(p,board.cells[p]-1);
    position.finished=false;
    choice.pressure=choice.referencePressure=attackingWindows(position,side,witness);
    const int previous=plan.reply(board);
    if(previous>=0 && std::find(legal,legal+count,previous)!=legal+count){
        int value=attackingWindows(position,side,previous);
        if(value>choice.pressure){
            choice.move=previous;choice.pressure=value;choice.continued=true;
        }
    }
    std::vector<std::pair<int,int>> ranked;
    for(int i=0;i<count && Clock::now()<deadline;++i){
        int p=legal[i];
        if(p==witness || p==previous)continue;
        const int value=attackingWindows(position,side,p);
        if(value>choice.pressure)ranked.emplace_back(-value,p);
    }
    std::sort(ranked.begin(),ranked.end());
    for(const auto& item:ranked){
        if(Clock::now()>=deadline)break;
        const int m=item.second;
        f10::Board child=position;
        child.put(m,side);
        // The caller has already proved a draw. Any immediate win is a
        // contradiction of its upper bound and needs independent inspection.
        if(child.finished)throw std::logic_error("legal winning move in a certified drawn position");
        f10::Proof proof;
        ++choice.tests;
        if(!drawDefence(child,1-side,false,proof,deadline) ||
           !f10::verify(child,1-side,false,proof) || Clock::now()>=deadline)continue;
        plan=DrawDefencePlan{};
        plan.rule=board.rule;plan.defender=side;plan.fixed=board.cells;plan.fixed[m]=uint8_t(side+1);
        plan.mirror=proof.mirror;plan.mate.fill(f8::None);
        for(const auto& [a,b]:proof.pairs){plan.mate[a]=uint8_t(b);plan.mate[b]=uint8_t(a);}
        choice.move=m;choice.pressure=-item.first;choice.certified=true;choice.continued=false;
        break;
    }
    return choice;
}
}
