// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "../v2/inference.h"

struct State;

namespace omega {
// White leaves a permanent black overline square empty until black has no
// legal move. Disjoint defensive pairs cover every still possible black five.
struct WhiteEndgamePlan {
    int hole=-1,first=-1;
    std::array<uint8_t,225> fixed{},mate{};
    int reply(const Features& board) const {
        if(hole<0 || board.rule!=2 || board.ply%2!=1 || board.cells[hole])return -1;
        int must=-1,free=-1;
        for(int p=0;p<225;++p){
            if(fixed[p] && fixed[p]!=board.cells[p])return -1;
            if(p!=hole && !board.cells[p] && free<0)free=p;
            int other=mate[p];
            if(other>=225 || other<=p)continue;
            int a=board.cells[p],b=board.cells[other];
            if(a==1 && b==1)return -1;
            int forced=a==1 && !b?other:b==1 && !a?p:-1;
            if(forced>=0){
                if(must>=0)return -1;
                must=forced;
            }
        }
        return must>=0?must:free;
    }
};
bool proveWhiteEndgame(State* state,const Features& board,WhiteEndgamePlan& plan);
bool endgameCandidate(const State* state);
}
