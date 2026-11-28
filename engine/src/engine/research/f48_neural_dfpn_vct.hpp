// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "research/pn_mcts_menger.hpp"
#include "research/f31_tropical_threat_metric.hpp"
#include <map>
#include <tuple>
namespace f48 {
using namespace f17;
using Count=f22::Count;
constexpr Count inf=f22::Infinity;
struct Node {
    Count pn=1, dn=1; int move=-1; bool opened=false;
    std::vector<std::pair<int,Node*>> children;
    void terminal(bool win,int witness=-1) { pn=win?0:inf; dn=win?inf:0; move=witness; }
};
struct Search {
    using Key=std::tuple<std::array<uint64_t,4>,std::array<uint64_t,4>,int>;
    std::map<Key,Node> table; // One root/rule/attacker/horizon per table. AND keys include the gain.
    Rule rule; int attacker, profile; detail::Control timer; uint64_t cap;
    uint64_t orNodes=0, andNodes=0, visits=0, hits=0, emptyReplies=0, keptReplies=0;
    Search(Rule r,int side,int policy,Clock::time_point end,uint64_t nodes)
        :rule(r),attacker(side),profile(policy),timer{detail::searchDeadline(end)},cap(nodes) {}
    Node& entry(const Board& b,int gain,Count prior=1) {
        auto [it,fresh]=table.try_emplace(Key{b.black.w,b.white.w,gain});
        if (fresh) it->second.dn=prior; else ++hits;
        return it->second;
    }
    void expand(Node& n,const Board& b,int last,int h) {
        using namespace detail;
        if (orNodes+andNodes>=cap) throw Cutoff{};
        n.opened=true;
        bool attack=last<0; int side=attack?attacker:1-attacker;
        attack?++orNodes:++andNodes;
        Mask moves,fours,multi, danger=completions(b,1-side,exact(rule,1-side));
        Mask wins=completions(b,side,exact(rule,side));
        if (wins.any()) { n.terminal(true,wins.pop()); return; }
        std::vector<Extension> ways;
        if (attack) {
            if (h<3 || danger.count()>1) { n.terminal(false); return; }
            auto fork=profile?f31::winInTwo(b,side,rule):f31::Witness{};
            if (fork.gain>=0) { n.terminal(true,fork.gain); return; }
            fours=fourGains(b,side,rule); moves=fours;
            if (h>=5) moves=moves|threeGains(b,side,rule,multi);
            if (danger.any()) moves=moves&danger;
        } else if (danger.any()) {
            if (danger.count()==1) moves=danger;
        } else {
            ways=extensions(b,last,attacker,rule,&timer);
            if (ways.empty() || h<4) { n.terminal(true); return; }
            moves=(localCosts(ways)|fourGains(b,side,rule))&~b.occupied();
        }
        int total=moves.count()+7*(moves&fours).count()+3*(moves&multi&~fours).count();
        if (!attack) emptyReplies+=Cells-b.occupied().count();
        while (moves.any()) {
            timer.poll(); int m=moves.pop();
            if (forbidden(b,m,side,rule,nullptr,&timer)) continue;
            Board child=b.with(m,side);
            if (std::any_of(ways.begin(),ways.end(),[&](const Extension& e){return usable(child,e,attacker,rule,&timer);})) continue;
            int weight=fours.has(m)?8:multi.has(m)?4:1, divisor=(profile==2?2:1)*(16*weight+total);
            Count prior=attack && profile ? (16*total+divisor-1)/divisor : 1;
            n.children.emplace_back(m,&entry(child,attack?m:-1,std::max(Count(1),prior)));
        }
        if (!attack) keptReplies+=n.children.size();
        if (n.children.empty()) n.terminal(false);
    }
    void visit(Node& n,const Board& b,int last,int h,Count thp,Count thd) {
        ++visits; timer.poll();
        if (!n.opened) expand(n,b,last,h);
        while (!n.children.empty()) {
            timer.poll(); Count second=inf; Node* best=nullptr;
            n.pn=inf; n.dn=0;
            for (auto [move,child]:n.children) {
                n.dn=f22::proofSum(n.dn,child->pn);
                if (!best || child->dn<n.pn) { second=n.pn; n.pn=child->dn; best=child; n.move=move; }
                else second=std::min(second,child->dn);
            }
            if (n.pn>=thp || n.dn>=thd || !n.pn || !n.dn) return;
            uint64_t slack=profile?(uint64_t(second)+(profile==2?1:3))/(profile==2?2:4):1;
            Count switchAt=Count(std::min<uint64_t>(inf,uint64_t(second)+std::max<uint64_t>(1,slack)));
            Count sumLimit=thd==inf?inf:thd-n.dn+best->pn;
            visit(*best,b.with(n.move,last<0?attacker:1-attacker),last<0?n.move:-1,h-1,sumLimit,std::min(thp,switchAt));
        }
    }
    int find(const Board& b,int h=45) {
        if (!table.empty() || unsigned(attacker)>1 || (rule!=Rule::Standard && rule!=Rule::Renju) ||
            h<1 || h>225 || b.black.count()-b.white.count()!=attacker || (b.black&b.white).any() ||
            (b.occupied()&~detail::geometry.playable).any() || detail::terminal(b,rule)) return -1;
        auto& root=entry(b,-1);
        try { visit(root,b,-1,std::min(h,Cells-b.occupied().count()),inf,inf); timer.poll(); }
        catch (const detail::Cutoff&) { return -1; }
        return root.pn==0?root.move:-1;
    }
};
inline int winningMove(const uint8_t* cells,int rule,int ply,Clock::time_point end,uint64_t nodes,int profile=1) {
    Board b; if (!fromCells(cells,b) || b.occupied().count()!=ply) return -1;
    int gain=Search(Rule(rule),ply%2,profile,end,nodes).find(b);
    return Clock::now()<end?gain:-1;
}
}
