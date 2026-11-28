// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "../v2/inference.h"
#include "../v2/tactics/host.hpp"
#include "../v2/tactics/vct_algebra.hpp"
namespace omega {
struct TacticalProof {int gain=-1,source=0;};
inline TacticalProof forcingWin(const Features& f,Clock::time_point deadline,int nodes,
                                int plies=15,int whiteMicros=115) {
    if(f.rule<1 || f.rule>2 || f.ply<5 || Clock::now()>=deadline)return {};
    const int side=f.ply%2;
    if(f.rule==2 && side==1){
        auto board=f15::fromOmegaDiagram(f.cells);
        auto stop=std::min(deadline,Clock::now()+std::chrono::microseconds(whiteMicros));
        f15::VcfLimits limits{uint64_t(std::max(128,nodes/16)),[](void* end){return Clock::now()>=*static_cast<Clock::time_point*>(end);},&stop};
        auto result=f15::Vcf(true,limits).solve(board,side);
        if(result.win && Clock::now()<deadline && f15::replayCertificate(board,side,result.line))
            return {result.line.front().gain,12};
    }
    f17::Board board;
    if(!f17::fromCells(f.cells.data(),board))throw std::logic_error("invalid F17 position");
    f17::Limits limits;
    limits.deadline=deadline;limits.nodes=nodes;limits.plies=plies;
    auto result=f17::solve(board,f17::Side(side),f17::Rule(f.rule),limits);
    if(result.status==f17::Status::Proven && result.proof)return {result.proof->gain,13};
    return {};
}
}
