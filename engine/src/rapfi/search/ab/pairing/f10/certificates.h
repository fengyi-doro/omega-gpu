// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "../prover.h"
#include <climits>
#include <numeric>
#include <vector>

namespace f10 {
using f8::Cells;
using f8::Edge;
using Edges = std::vector<Edge>;
using Pair = std::pair<int,int>;
using Pairs = std::vector<Pair>;
using Points = std::vector<int>;
constexpr int NoMove = -1;
inline bool has(const Edge& e,int p) {
    return std::find(e.p.begin(),e.p.begin()+e.n,p)!=e.p.begin()+e.n;
}
inline bool subset(const Edge& a,const Edge& b) {
    for (int i=0;i<a.n;++i) if (!has(b,a.p[i])) return false;
    return true;
}
inline Points points(const Edge& e) { return {e.p.begin(),e.p.begin()+e.n}; }
inline Edges minimal(Edges edges) {
    std::stable_sort(edges.begin(),edges.end(),[](auto& a,auto& b){return a.n<b.n;});
    std::array<Points,Cells> byFirst;
    Edges out;
    for (auto& e:edges) {
        if (!e.n) return {e};
        bool redundant=false;
        for (int i=0;i<e.n && !redundant;++i)
            for (int j:byFirst[e.p[i]]) if (subset(out[j],e)) { redundant=true; break; }
        if (!redundant) { byFirst[e.p[0]].push_back(int(out.size())); out.push_back(e); }
    }
    return out;
}
inline Edges residual(const Edges& edges,int breaker) {
    Edges result;
    for (const auto& e:edges) if (!has(e,breaker)) result.push_back(e);
    return result;
}
inline Points active(const Edges& edges) {
    std::array<bool,Cells> seen{}; Points out;
    for (auto& e:edges) for (int i=0;i<e.n;++i) {
        int p=e.p[i]; if (!seen[p]) { seen[p]=true; out.push_back(p); }
    }
    return out;
}
inline bool contains(const Points& v,int p) {return std::find(v.begin(),v.end(),p)!=v.end();}
inline Points commonAfter(const Edges& es,int first) {
    Points common; bool init=false;
    for (auto& e:es) if (!has(e,first)) {
        if (!init) { common=points(e); init=true; }
        else std::erase_if(common,[&](int p){return !has(e,p);});
        if (common.empty()) break;
    }
    return common;
}
struct Transversal { int tau=3; Points one, robust; }; // 3 means greater than two
inline Transversal transversal(const Edges& es) {
    Transversal t;
    if (es.empty()) { t.tau=0; return t; }
    t.one=commonAfter(es,NoMove);
    if (!t.one.empty()) { t.tau=1; return t; }
    for (int x:points(es[0])) if (!commonAfter(es,x).empty()) { t.tau=2; break; }
    if (t.tau==2) for (int x:active(es))
        if (commonAfter(es,x).size()>=2) t.robust.push_back(x);
    return t;
}
struct Proof {
    int pre=NoMove;
    Pairs pairs;
    bool mirror=false;
};
struct Preferences {
    std::array<int,3601> freq{};
    std::array<int,Cells> degree{};
    int twicePairCapacity=0;
    explicit Preferences(const Edges& edges) {
        std::array<int,Cells> maxFreq{};
        for (auto& e:edges) for (int i=0;i<e.n;++i) {
            int p=e.p[i]; ++degree[p];
            for (int j=0;j<i;++j) {
                int q=e.p[j], id=f8::geometry.pairId[p][q];
                int n=++freq[id];
                maxFreq[p]=std::max(maxFreq[p],n); maxFreq[q]=std::max(maxFreq[q],n);
            }
        }
        twicePairCapacity=std::accumulate(maxFreq.begin(),maxFreq.end(),0);
    }
};
// Multiple windows can use the same pair. Two deterministic tie orders.
inline bool pairCover(const Edges& edges,int pre,const Preferences& pref,Pairs& out,int variant=0) {
    int hit=pre<0?0:pref.degree[pre];
    if (2*(int(edges.size())-hit)>pref.twicePairCapacity) return false;
    std::array<int,Cells> mate; mate.fill(-1); out.clear();
    for (auto& e:edges) {
        if (has(e,pre)) continue;
        int best=-100000, a=-1,b=-1;
        bool covered=false;
        for (int i=0;i<e.n && !covered;++i) {
            int p=e.p[i];
            for (int j=0;j<i;++j) {
                int q=e.p[j];
                if (mate[p]==q) { covered=true; break; }
                if (mate[p]>=0 || mate[q]>=0) continue;
                int reuse=pref.freq[f8::geometry.pairId[p][q]];
                int cost=pref.degree[p]+pref.degree[q]+2*std::max(pref.degree[p],pref.degree[q]);
                int score=(variant?12:256)*reuse-cost;
                if (score>best || (variant && score==best)) {best=score; a=p; b=q;}
            }
        }
        if (covered) continue;
        if (a<0) {out.clear(); return false;}
        mate[a]=b; mate[b]=a; out.emplace_back(a,b);
    }
    return true;
}
// Necessary restrictions from immediate wins and two distinct two-edges at a vertex.
inline Points preplays(const Edges& es,bool first,const f8::CellsMask& empty,const Preferences& pref) {
    Points pre{NoMove};
    if (first) for (int p=0;p<Cells;++p) if (empty.has(p)) pre.push_back(p);
    std::array<Points,Cells> neighbors;
    for (auto& e:es) {
        if (e.n>2 || pre.empty()) break;
        if (e.n==1) std::erase_if(pre,[&](int x){return x!=e.p[0];});
        if (e.n==2) {
            for (int k=0;k<2;++k) {
                int c=e.p[k], b=e.p[1-k];
                for (int a:neighbors[c])
                    std::erase_if(pre,[&](int x){return x!=a && x!=b && x!=c;});
                neighbors[c].push_back(b);
            }
        }
    }
    std::stable_sort(pre.begin(),pre.end(),[&](int a,int b){
        return (a<0?1000:pref.degree[a])>(b<0?1000:pref.degree[b]);
    });
    return pre;
}

#include "reduction.inc"
struct Diagnosis {
    Transversal t;
    Points pre;
    bool ordinary=false, accepted=false;
    Proof proof;
};
} // namespace f10
