// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "../v2/inference.h"
#include "../v2/solver_api.h"

namespace omega {
// A full legal-move enumeration on a black Renju turn has already called the
// recursive foul checker. Reconstruct the exact neural plane from its complement.
inline std::array<uint64_t,4> featureFouls(State* state,const Features& position,
                                           const uint8_t* legal,int count,bool fullEnumeration){
    std::array<uint64_t,4> result{};
    if(position.rule!=2)return result;
    if(position.ply%2 || !fullEnumeration){
        omega_fouls(state,result.data());return result;
    }
    for(int p=0;p<225;++p)if(!position.cells[p])result[p/64]|=1ULL<<(p%64);
    for(int i=0;i<count;++i){
        const int p=legal[i];result[p/64]&=~(1ULL<<(p%64));
    }
    return result;
}
}
