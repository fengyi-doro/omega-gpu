// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "../v2/inference.h"
#include <deque>
#include <unordered_map>

namespace omega {
using MoveMask = std::array<uint64_t,4>;
inline bool contains(const MoveMask& mask,int move) {
    return move>=0 && move<225 && ((mask[move/64]>>(move%64))&1);
}
inline const Map& inverseMap(int symmetry) {
    static const auto inverse=[] {
        std::array<Map,8> result{};
        for(int d=0;d<8;++d)for(int p=0;p<225;++p)result[d][symmetries()[d][p]]=uint8_t(p);
        return result;
    }();
    return inverse[symmetry];
}

// Only game-theoretic bounds cross a transposition. Edges store moves in
// their parent's frame. Unlinked admissible moves retain the upper bound +1.
class ProofDag {
public:
    struct Record {
        std::array<MoveMask,2> stones{};
        int rule=0, side=0, lo=-1, hi=1, witness=-1, source=0, count=-1;
        MoveMask allowed{};
        std::vector<std::pair<int,Record*>> children;
        std::vector<Record*> parents;
    };
    int hits=0, propagated=0;
private:
    std::unordered_multimap<uint64_t,Record> records;
    static bool tighten(Record& r,int lo,int hi,int move,int source) {
        if(lo>r.hi || hi<r.lo || lo>hi)throw std::logic_error("conflicting proof DAG intervals");
        bool changed=lo>r.lo || hi<r.hi;
        if(lo>r.lo || (move>=0 && lo==r.lo && r.witness<0))r.witness=move;
        r.lo=std::max(r.lo,lo);r.hi=std::min(r.hi,hi);
        if(changed)r.source=source;
        return changed;
    }
    static bool derive(Record& r) {
        if(r.lo==r.hi || r.count<1)return false;
        int lo=-1,hi=-1,witness=-1,linked=0;
        for(auto [move,child]:r.children)if(contains(r.allowed,move)){
            ++linked;
            if(-child->hi>lo){lo=-child->hi;witness=move;}
            hi=std::max(hi,-child->lo);
        }
        return tighten(r,lo,linked==r.count?hi:1,witness,10);
    }
    void notify(Record& changed) {
        std::deque<Record*> todo(changed.parents.begin(),changed.parents.end());
        while(!todo.empty()){
            auto* p=todo.front();todo.pop_front();
            if(derive(*p)){
                ++propagated;
                todo.insert(todo.end(),p->parents.begin(),p->parents.end());
            }
        }
    }
public:
    Record* intern(uint64_t hash,const Features& f,int symmetry) {
        std::array<MoveMask,2> stones{};
        const auto& map=symmetries()[symmetry];
        for(int p=0;p<225;++p)if(f.cells[p]){
            int q=map[p];stones[f.cells[p]-1][q/64]|=uint64_t(1)<<(q%64);
        }
        auto [first,last]=records.equal_range(hash);
        for(;first!=last;++first){
            auto& r=first->second;
            if(r.rule==f.rule && r.side==f.ply%2 && r.stones==stones){++hits;return &r;}
        }
        if(records.size()>=65536)return nullptr;
        auto& r=records.emplace(hash,Record{})->second;
        r.stones=stones;r.rule=f.rule;r.side=f.ply%2;return &r;
    }
    void link(Record* parent,int move,Record* child) {
        if(!parent || !child)return;
        for(const auto& e:parent->children)if(e.first==move){
            if(e.second!=child)throw std::logic_error("canonical proof edge mismatch");
            return;
        }
        parent->children.emplace_back(move,child);
        if(std::find(child->parents.begin(),child->parents.end(),parent)==child->parents.end())
            child->parents.push_back(parent);
        if(derive(*parent))notify(*parent);
    }
    void restrict(Record* r,const uint8_t* moves,int count,int symmetry) {
        if(!r || !count || r->lo==r->hi)return;
        MoveMask mask{};
        for(int i=0;i<count;++i){
            int p=symmetries()[symmetry][moves[i]];
            mask[p/64]|=uint64_t(1)<<(p%64);
        }
        if(r->count>=0)for(int k=0;k<4;++k)mask[k]&=r->allowed[k];
        if(r->count>=0 && mask==r->allowed)return;
        r->allowed=mask;r->count=0;
        for(auto word:mask)r->count+=std::popcount(word);
        if((r->count?derive(*r):tighten(*r,-1,-1,-1,10)))notify(*r);
    }
    void publish(Record* r,int lo,int hi,int move,int source) {
        if(r && tighten(*r,lo,hi,move,source))notify(*r);
    }
    void clear(){records.clear();hits=propagated=0;}
};
}
