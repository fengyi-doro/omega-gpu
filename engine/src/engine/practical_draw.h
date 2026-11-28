// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "../v2/inference.h"

struct State;
namespace omega {

// After the recorded move the opponent plays first. Every possible five for
// that opponent contains both ends of one still available defensive pair.
struct DrawDefencePlan {
    int defender=-1,rule=0;
    bool mirror=false;
    std::array<uint8_t,225> fixed{},mate{};
    int reply(const Features& position) const {
        if(defender!=position.ply%2 || rule!=position.rule)return -1;
        const int mine=defender+1,theirs=3-mine;
        int forced=-1,free=-1;
        for(int p=0;p<225;++p){
            const int a=position.cells[p];
            if(fixed[p] && fixed[p]!=a)return -1;
            if(!a && free<0)free=p;
            int q=mate[p];
            if(q>=225 || q<=p)continue;
            const int b=position.cells[q];
            if(a==theirs && b==theirs)return -1;
            if(mirror && ((a==mine && b!=theirs) || (b==mine && a!=theirs)))return -1;
            const int need=a==theirs && !b?q:b==theirs && !a?p:-1;
            if(need>=0){
                if(forced>=0)return -1;
                forced=need;
            }
        }
        return forced>=0?forced:mirror?-1:free;
    }
};

struct PracticalDraw {
    int move=-1,tests=0,pressure=0,referencePressure=0;
    bool certified=false,continued=false;
};
PracticalDraw chooseDrawAttack(State* state,const Features& board,const uint8_t* legal,int count,
                               int witness,DrawDefencePlan& plan,Clock::time_point deadline);
}
