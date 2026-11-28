// SPDX-License-Identifier: GPL-3.0-or-later
#include "../v2/solver_bridge.cpp"
#include "renju_endgame.h"
#include "practical_draw_solver.h"

namespace omega {
namespace {
bool permanentOverline(const f8::Position& b,int p){
    // Exact five has priority even over a simultaneous overline in Renju.
    for(size_t i=0;i<b.live[0].size();++i)
        if(b.live[0][i]&f8::geometry.interior[p][i])return false;
    for(const auto& axis:f8::dirs){
        int run=1;
        for(int direction:{-1,1}){
            int x=p%15+direction*axis[0],y=p/15+direction*axis[1];
            while(f8::onBoard(x,y) && !b.empty.has(x+15*y) && !b.white.has(x+15*y)){
                if(++run>=6)return true;
                x+=direction*axis[0];y+=direction*axis[1];
            }
        }
    }
    return false;
}
}

bool endgameCandidate(const State* state){
    return state->terminal==2 && state->rule==RENJU && state->pairs.ply>=110 && state->pairs.count(0)<=24;
}
bool proveWhiteEndgame(State* state,const Features& board,WhiteEndgamePlan& plan){
    if(!endgameCandidate(state))return false;
    const auto& b=state->pairs;
    int hole=-1;
    for(int i=0;i<4 && hole<0;++i){
        for(auto word=b.empty.word[i];word;word&=word-1){
            int p=64*i+std::countr_zero(word);
            if(permanentOverline(b,p)){hole=p;break;}
        }
    }
    if(hole<0)return false;
    f8::Family threats(b,0);
    f8::Witness cover;
    const bool white=b.ply%2==1;
    if(!f8::pairing(threats,white,cover))return false;
    plan.hole=hole;plan.fixed=board.cells;plan.mate=cover.mate;plan.first=-1;
    if(plan.mate[hole]!=f8::None || cover.preplay==hole)throw std::logic_error("endgame cover used the reserved hole");
    if(white){
        plan.first=cover.preplay==f8::None?plan.reply(board):cover.preplay;
        if(plan.first<0 || plan.first==hole || board.cells[plan.first])throw std::logic_error("invalid white preplay");
        plan.fixed[plan.first]=2;
    }
    return true;
}
}
