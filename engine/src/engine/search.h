// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "../v2/inference.h"
#include "shield.h"
#include <atomic>

namespace omega {
struct Options {
    int rootWork=1200,leafWork=72,inputVcf=72,cacheEntries=32768,vctNodes=1600,advantageScore=650,pvAnchorPlies=0,replyConfirmMs=0;
    int parallelVctMs=0,drawPressureMs=0,replyConfirmScore=650,finalReplyMs=0;
    int parallelVctPlies=31,parallelVctNodes=6400;
    double replyBankFraction=0.;
    double cpuct=1.35,fpu=.20,cpuPrior=.23,alpha=.20,budgetScale=1.,replyAt=.65;
    double rootTacticsMs=.36,candidateTacticsMs=1.2,supportFraction=0.,adviceMargin=0.;
    double drawCondition=0.,disagreementExtension=0.;
    double openingScale=1.,midgameScale=1.,agreementAt=.70;
    bool frontload=true,shield=true,parallelDfpn=false,f50Order=false;
    int streams=1;
    bool rootMix9=true;
    double stdDrawContempt=0.;
    std::string profile;
    static Options environment(const fs::path& home={});
};
struct Turn {
    int move=-1,lo=-1,hi=1,visits=0,reused=0,gpu=0,slots=0,hits=0,discarded=0,proofHits=0,dagUpdates=0;
    int cpuEvals=0,mix9RootCalls=0,mix9InternalCalls=0,mix9Promotions=0;
    double mix9Us=0.;
    int coalesced=0,f22Pruned=0,f31Pruned=0,f31Wins=0,probes=0,rootTactic=0,tacticalChecks=0,tacticalVeto=0;
    int inputLast=-1,cpuAnchors=0,rootMateMove=-1,endgamePruned=0,reserveSquare=-1;
    int parallelChecks=0,parallelWins=0,parallelVetoes=0;
    int dfpnChecks=0,dfpnWins=0,dfpnVetoes=0,f50Sent=0;
    int drawTests=0,drawCertificate=0,drawContinued=0,drawOriginal=-1,drawPressure=0,replyRestarts=0;
    int finalReplyMove=-1,finalReplyDepth=0,finalReplyScore=0,finalReplyMate=0;
    double finalReplyWall=0.;
    int cpuMove=-1,cpuScore=0,cpuDepth=0,cpuMate=0,priorMove=-1,priorDepth=0,replyMove=-1,replyMate=0,replyDepth=0,replyScore=0;
    double budget=0,initialBudget=0,elapsed=0,value=0,mm=0,tacticalUs=0,replyRequestMs=0,replyStartMs=0,replyMs=0,searchMs=0,resumedRootAt=0,confirmationMs=0;
    const char* reason="mcts";
    std::vector<std::array<double,6>> candidates;
    std::string json() const;
};
class Search {
    struct Impl;
    std::unique_ptr<Impl> p;
public:
    Search(const fs::path& home,const Options& options,const fs::path& model=configuredB24Model());
    ~Search();
    void reset(int rule);
    void set(const std::vector<int>& history,bool knownLast=true);
    bool extend(const std::vector<int>& history);
    void advance(int move);
    void takeBack(int move);
    void clearCache();
    void setRootMix9(bool enabled);
    void setB24Model(const fs::path& model);
    Turn think(double softMs,double hardMs,const std::atomic<uint64_t>& stop,uint64_t seq);
    const std::vector<int>& history() const;
    const std::string& device() const;
};
}
