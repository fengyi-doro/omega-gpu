// SPDX-License-Identifier: GPL-3.0-or-later
#include "search.h"
#include "root_mix9.h"
#include "dfpn_vct.h"
#include "playing_settings.h"
#include "research/omega_shield_prior.hpp"
#include "proof_dag.h"
#include "exact_threats.h"
#include "tactical.h"
#include "renju_endgame.h"
#include "practical_draw.h"
#include "feature_fouls.h"
#include "research/f20_trigger_prior.hpp"
#include "research/f27_batched_minimax.hpp"
#include "../v2/solver_api.h"
#include "../v2/proof_mean.h"
#include <future>
#include <limits>
#include <thread>
#include <tuple>
#include <sstream>
namespace omega {
namespace {
uint64_t mix(uint64_t x) {
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
uint64_t stone(int p,int c){return mix(uint64_t(4*p+c)+0x9e3779b97f4a7c15ULL);}
struct StateDeleter{void operator()(State* s) const{gh_free(s);}};

struct Node;
struct Edge {
    int move;
    float prior;
    std::unique_ptr<Node> child;
    float rawLogit=0; // B24 logit for an expanded child promoted to the root.
};
struct Node {
    std::unique_ptr<State,StateDeleter> state;
    Features f;
    std::array<uint64_t,8> hashes{};
    MoveMask allowed{~0ULL,~0ULL,~0ULL,~0ULL};
    std::vector<Edge> edges;
    std::array<uint8_t,225> legal{};
    int count=0,lo=-1,hi=1,witness=-1,source=0,visits=0,pending=0,sym=0,proofSym=0;
    uint64_t hash=0;
    double sum=0,estimate=0,mm=0;
    bool rootMixed=false;
    Node* parent=nullptr;
    ProofDag::Record* record=nullptr;
    bool probed=false,expanded=false,rootProbed=false,featuresReady=false;
    Node(State* s,Features features,Node* father):state(s),f(std::move(features)),parent(father){
        if(!s)throw std::invalid_argument("illegal position");
        if(parent)hashes=parent->hashes;
        for(int d=0;d<8;++d){
            const auto& map=symmetries()[d];
            if(parent)hashes[d]^=stone(map[f.last],f.cells[f.last]);
            else for(int p=0;p<225;++p)if(f.cells[p])hashes[d]^=stone(map[p],f.cells[p]);
            auto key=hashes[d]^mix(10000+(f.last<0?225:map[f.last])+256*(f.rule*2+f.ply%2));
            if(!d || key<hash){sym=d;hash=key;}
            if(hashes[d]<hashes[proofSym])proofSym=d;
        }
    }
    std::unique_ptr<Node> child(int move) {
        Features next=f; next.cells[move]=uint8_t(1+f.ply%2); next.ply++; next.last=move;next.myVcf=next.oppVcf=0;
        return std::make_unique<Node>(gh_child(state.get(),move),next,this);
    }
    bool permits(int move) const {
        return std::find(legal.begin(),legal.begin()+count,move)!=legal.begin()+count;
    }
    double mean() const { return omega::proofMean(sum,visits,estimate,lo,hi); }
    void expand(const Evaluation& e,float temperature,float value) {
        mm=estimate=std::clamp(value,float(lo),float(hi)); expanded=true;edges.reserve(count);
        const auto& map=symmetries()[sym]; float peak=-std::numeric_limits<float>::infinity();
        for(int i=0;i<count;i++) peak=std::max(peak,e.logits[map[legal[i]]]);
        double total=0;
        for(int i=0;i<count;i++) {
            float prior=std::exp((e.logits[map[legal[i]]]-peak)/temperature);
            edges.push_back({legal[i],prior,{},e.logits[map[legal[i]]]}); total+=prior;
        }
        for(auto& edge:edges) edge.prior=float(edge.prior/total);
        std::stable_sort(edges.begin(),edges.end(),[](auto& a,auto& b){return a.prior>b.prior;});
    }

    void absorb() {
        if(!record)return;
        if(record->lo>hi || record->hi<lo)throw std::logic_error("contradictory node and DAG");
        if(record->lo>lo || (record->lo==lo && witness<0)){
            if(record->witness>=0)witness=inverseMap(proofSym)[record->witness];
        }
        if(lo<hi && record->lo==record->hi)source=record->source;
        lo=std::max(lo,record->lo);hi=std::min(hi,record->hi);
        mm=std::clamp(mm,double(lo),double(hi));
    }
    void publish(ProofDag& dag) {
        dag.publish(record,lo,hi,witness<0?-1:symmetries()[proofSym][witness],source);
        absorb();
    }
    void refresh(ProofDag& dag){
        absorb();
        if(lo==hi || !expanded || edges.empty())return;
        int lower=-1,upper=-1,move=-1;
        double best=-2;
        for(auto& e:edges){
            auto* c=e.child.get();
            if(c)c->absorb();
            if(c && (c->expanded || c->lo==c->hi))best=std::max(best,-c->mm);
            int l=c?-c->hi:-1;
            if(l>lower){lower=l;move=e.move;}
            upper=std::max(upper,c?-c->lo:1);
        }
        if(lower>lo || (lower==lo && witness<0 && move>=0)){lo=lower;witness=move;}
        hi=std::min(hi,upper);
        if(lo>hi)throw std::logic_error("inconsistent minimax certificate");
        if(lo==hi)source=10;
        mm=std::clamp(best>=-1?best:estimate,double(lo),double(hi));
        publish(dag);
    }
};
struct Cached {
    uint64_t key=0;
    Features feature;
    int perspective=-1;
    bool occupied=false;
    Evaluation eval;
    bool matches(const Node& n,int requestedPerspective) const {
        if(!occupied || key!=n.hash || perspective!=requestedPerspective || feature.rule!=n.f.rule || feature.ply!=n.f.ply ||
           feature.myVcf!=n.f.myVcf || feature.oppVcf!=n.f.oppVcf) return false;
        const auto& map=symmetries()[n.sym];
        if(feature.last!=(n.f.last<0?-1:map[n.f.last])) return false;
        for(int p=0;p<225;p++) if(feature.cells[map[p]]!=n.f.cells[p]) return false;
        return true;
    }
    void save(const Node& n, const Evaluation& value,int requestedPerspective) {
        const auto& map=symmetries()[n.sym];
        for(int p=0;p<225;p++) feature.cells[map[p]]=n.f.cells[p];
        feature.rule=n.f.rule; feature.ply=n.f.ply;feature.last=n.f.last<0?-1:map[n.f.last];
        feature.myVcf=n.f.myVcf;feature.oppVcf=n.f.oppVcf;
        key=n.hash; eval=value; perspective=requestedPerspective;occupied=true;
    }
};
void reserve(Node* n,int delta){for(;n;n=n->parent)n->pending+=delta;}

void backup(ProofDag& dag,Node* n,double value){
    for(;n;n=n->parent){
        n->refresh(dag);
        value=std::clamp(value,double(n->lo),double(n->hi));
        ++n->visits;n->sum+=value;value=-value;
    }
}
const char* proofName(int source){
    static constexpr const char* names[]={"mcts","terminal","five","vcf","double_threat","forced_block","rzone",
        "f8_draw","no_legal","f10_draw","minimax","vct","f15","f17","f22","f31","renju_exhaustion","dfpn_vct"};
    return source>=0 && source<17?names[source]:"proof";
}
bool sameInput(const Node& a,const Node& b){
    if(a.hash!=b.hash || a.f.rule!=b.f.rule || a.f.ply!=b.f.ply ||
       a.f.myVcf!=b.f.myVcf || a.f.oppVcf!=b.f.oppVcf)return false;
    const auto& target=symmetries()[a.sym];
    const auto& inverse=inverseMap(b.sym);
    int lastA=a.f.last<0?-1:target[a.f.last];
    int lastB=b.f.last<0?-1:symmetries()[b.sym][b.f.last];
    if(lastA!=lastB)return false;
    for(int p=0;p<225;++p)if(a.f.cells[p]!=b.f.cells[inverse[target[p]]])return false;
    return true;
}
struct Flight {
    Slot* slot=nullptr;
    std::vector<Node*> leaves;
    std::vector<std::pair<size_t,Node*>> aliases;
    uint64_t order=0;
    bool share(Node& n){
        for(size_t i=0;i<leaves.size();++i)if(sameInput(n,*leaves[i])){
            reserve(&n,1);aliases.emplace_back(i,&n);return true;
        }
        return false;
    }
    void release(){
        for(auto* n:leaves)reserve(n,-1);
        for(auto [row,n]:aliases)reserve(n,-1);
    }
    void clear(){leaves.clear();aliases.clear();slot=nullptr;}
};
}

Options Options::environment(const fs::path& home){
    PlayingSettings settings(home);
    auto integer=[&](const char* k,int def,int lo,int hi){return settings.integer(k,def,lo,hi);};
    auto number=[&](const char* k,double def,double lo,double hi){return settings.number(k,def,lo,hi);};
    Options o;
    if(integer("OMEGA_BATCH",8,1,32)!=8)throw std::invalid_argument("APEX leaf batch must equal 8");
    o.rootWork=integer("OMEGA_ROOT_WORK",1200,0,16000);
    o.leafWork=integer("OMEGA_LEAF_WORK",72,0,4096);
    o.inputVcf=integer("OMEGA_INPUT_VCF",72,0,4096);
    o.cacheEntries=integer("OMEGA_CACHE",32768,0,131072);
    o.vctNodes=integer("OMEGA_VCT_NODES",1600,1,32000);
    o.advantageScore=integer("OMEGA_ADVANTAGE_SCORE",650,200,30000);
    o.pvAnchorPlies=integer("OMEGA_PV_ANCHOR_PLIES",0,0,6);
    o.replyConfirmMs=integer("OMEGA_REPLY_CONFIRM_MS",0,0,200);
    o.parallelVctMs=integer("OMEGA_PARALLEL_VCT_MS",0,0,30);
    o.parallelVctPlies=integer("OMEGA_PARALLEL_VCT_PLIES",31,15,63);
    o.parallelVctNodes=integer("OMEGA_PARALLEL_VCT_NODES",6400,1600,32000);
    o.drawPressureMs=integer("OMEGA_DRAW_PRESSURE_MS",0,0,15);
    o.replyConfirmScore=integer("OMEGA_REPLY_CONFIRM_SCORE",650,400,1500);
    o.finalReplyMs=integer("OMEGA_FINAL_REPLY_MS",0,0,220);
    o.replyBankFraction=number("OMEGA_REPLY_BANK_FRACTION",0.,0,.25);
    o.cpuPrior=number("OMEGA_CPU_PRIOR",.23,0,.9);
    o.alpha=number("OMEGA_ALPHA",.20,0,1);
    o.cpuct=number("OMEGA_CPUCT",1.35,.05,8);
    o.replyAt=number("OMEGA_REPLY_AT",.65,.50,.80);
    o.openingScale=number("OMEGA_OPENING_SCALE",1.,.35,1.5);
    o.midgameScale=number("OMEGA_MIDGAME_SCALE",1.,.5,2.);
    o.agreementAt=number("OMEGA_AGREEMENT_AT",.70,.35,.90);
    o.budgetScale=number("OMEGA_TIME_SCALE",1.,.2,4.);
    o.supportFraction=number("OMEGA_SUPPORT_FRACTION",0.,0,.8);
    o.adviceMargin=number("OMEGA_ADVICE_MARGIN",0.,0,.25);
    o.drawCondition=number("OMEGA_DRAW_CONDITION",0.,0,.75);
    o.disagreementExtension=number("OMEGA_DISAGREEMENT_EXTENSION",0.,0,.9);
    o.rootTacticsMs=number("OMEGA_ROOT_TACTICS_MS",.36,0,4.);
    o.candidateTacticsMs=number("OMEGA_CANDIDATE_TACTICS_MS",1.2,0,4.);
    o.frontload=integer("OMEGA_FRONTLOAD",1,0,1);
    o.shield=integer("OMEGA_SHIELD",1,0,1);
    o.streams=integer("OMEGA_GPU_STREAMS",1,1,2);
    o.parallelDfpn=integer("OMEGA_PARALLEL_DFPN",0,0,1);
    o.f50Order=integer("OMEGA_F50_ORDER",0,0,1);
    if(settings.flag("OMEGA_ROOT_ORBIT",false))throw std::invalid_argument("v5 requires OMEGA_ROOT_ORBIT=0");
    o.rootMix9=settings.flag("OMEGA_ROOT_MIX9",OMEGA_F68_ARM==2);
    if(o.rootMix9 && OMEGA_F68_ARM!=2)throw std::invalid_argument("RootMix9 requires F68 Arm 2");
    o.stdDrawContempt=number("OMEGA_STD_DRAW_CONTEMPT",0.,0.,std::numeric_limits<double>::max());
    o.profile=settings.describe();
    return o;
}
std::string Turn::json() const{
    std::ostringstream s;
    s<<"{\"reason\":\""<<reason<<"\"";
    s<<",\"move\":"<<move;
    s<<",\"lo\":"<<lo;
    s<<",\"hi\":"<<hi;
    s<<",\"value\":"<<value;
    s<<",\"mm\":"<<mm;
    s<<",\"visits\":"<<visits;
    s<<",\"reused\":"<<reused;
    s<<",\"gpu\":"<<gpu;
    s<<",\"cpu_evals\":"<<cpuEvals<<",\"mix9_root_calls\":"<<mix9RootCalls;
    s<<",\"mix9_internal_calls\":"<<mix9InternalCalls<<",\"mix9_us\":"<<mix9Us;
    s<<",\"mix9_promotions\":"<<mix9Promotions;
    s<<",\"slots\":"<<slots;
    s<<",\"hits\":"<<hits;
    s<<",\"input_last\":"<<inputLast;
    s<<",\"cpu_anchors\":"<<cpuAnchors;
    s<<",\"parallel_checks\":"<<parallelChecks;
    s<<",\"dfpn_checks\":"<<dfpnChecks<<",\"dfpn_wins\":"<<dfpnWins<<",\"dfpn_vetoes\":"<<dfpnVetoes;
    s<<",\"f50_sent\":"<<f50Sent;
    s<<",\"parallel_root_wins\":"<<parallelWins;
    s<<",\"parallel_refutations\":"<<parallelVetoes;
    s<<",\"endgame_pruned\":"<<endgamePruned;
    s<<",\"reserve_square\":"<<reserveSquare;
    s<<",\"draw_certificate\":"<<drawCertificate<<",\"draw_continued\":"<<drawContinued;
    s<<",\"draw_tests\":"<<drawTests<<",\"draw_original\":"<<drawOriginal<<",\"draw_pressure\":"<<drawPressure;
    s<<",\"reply_restarts\":"<<replyRestarts;
    s<<",\"final_reply_move\":"<<finalReplyMove<<",\"final_reply_depth\":"<<finalReplyDepth;
    s<<",\"final_reply_score\":"<<finalReplyScore<<",\"final_reply_mate\":"<<finalReplyMate;
    s<<",\"final_reply_ms\":"<<finalReplyWall;
    s<<",\"root_mate_move\":"<<rootMateMove;
    s<<",\"coalesced\":"<<coalesced;
    s<<",\"discarded\":"<<discarded;
    s<<",\"proof_hits\":"<<proofHits;
    s<<",\"dag_updates\":"<<dagUpdates;
    s<<",\"f22_pruned\":"<<f22Pruned;
    s<<",\"f31_pruned\":"<<f31Pruned;
    s<<",\"f31_wins\":"<<f31Wins;
    s<<",\"probes\":"<<probes;
    s<<",\"root_tactic\":"<<rootTactic;
    s<<",\"tactical_us\":"<<tacticalUs;
    s<<",\"candidate_checks\":"<<tacticalChecks;
    s<<",\"tactical_veto\":"<<tacticalVeto;
    s<<",\"cpu_move\":"<<cpuMove;
    s<<",\"cpu_depth\":"<<cpuDepth;
    s<<",\"cpu_score\":"<<cpuScore;
    s<<",\"cpu_mate\":"<<cpuMate;
    s<<",\"prior_move\":"<<priorMove;
    s<<",\"prior_depth\":"<<priorDepth;
    s<<",\"reply_move\":"<<replyMove;
    s<<",\"reply_mate\":"<<replyMate;
    s<<",\"reply_depth\":"<<replyDepth;
    s<<",\"reply_score\":"<<replyScore;
    s<<",\"reply_start_ms\":"<<replyStartMs;
    s<<",\"reply_request_ms\":"<<replyRequestMs;
    s<<",\"reply_ms\":"<<replyMs;
    s<<",\"resumed_root_at_ms\":"<<resumedRootAt;
    s<<",\"confirmation_ms\":"<<confirmationMs;
    s<<",\"budget_ms\":"<<budget;
    s<<",\"initial_budget_ms\":"<<initialBudget;
    s<<",\"elapsed_ms\":"<<elapsed;
    s<<",\"search_ms\":"<<searchMs;
    s<<",\"top\":[";
    for(size_t i=0;i<candidates.size();++i){
        if(i)s<<',';
        const auto& a=candidates[i];
        s<<'['<<a[0]<<','<<a[1]<<','<<a[2]<<','<<a[3]<<','<<a[4]<<','<<a[5]<<']';
    }
    s<<"]}";return s.str();
}
struct Search::Impl {
    fs::path home;
    Options cfg;
    Device device;
    std::unique_ptr<Kernel> single,batch;
    RootMix9* mixer=nullptr;
    std::unique_ptr<Shield> shield;
    std::vector<int> hist;
    ProofDag dag;
    WhiteEndgamePlan whitePlan;
    DrawDefencePlan drawPlan;
    std::unique_ptr<Node> root;
    std::vector<Cached> cache;
    int rule=1,diagramPly=0,neuralPerspective=-1;
    Impl(const fs::path& folder,const Options& opts,const fs::path& model):home(folder),cfg(opts),
        single(makeKernel(model,1)),batch(makeKernel(model,8)),cache(std::max(1,cfg.cacheEntries)){
        if(cfg.rootMix9)mixer=&RootMix9::resident(home);
        if(cfg.shield)shield=makeShield();
    }
    std::unique_ptr<Kernel> makeKernel(const fs::path& model,int batchSize) const {
        return std::make_unique<Kernel>(device.core.p,b24Model(home,batchSize,model),home/".cache",
                                        batchSize,batchSize==1?2:cfg.streams,batchSize==1?1:2,device.cpu);
    }
    std::unique_ptr<Shield> makeShield() const {
        return std::make_unique<Shield>(home,device.cpu?12:0,device.cpu?1:8,cfg.f50Order);
    }
    bool needsRootMix(const Node& n) const {
        return mixer && &n==root.get() && !n.rootMixed && n.lo<n.hi && n.count>1 &&
               !diagramPly && (rule==1 || rule==2);
    }
    void project(Node& n,std::array<float,225>& logits,Turn& t) {
        const auto tick=Clock::now();
        if(n.parent || &n!=root.get()) {
            ++t.mix9InternalCalls;
            throw std::logic_error("internal node requested root Mix9");
        }
        mixer->project(rule,hist,logits,symmetries()[n.sym]);
        ++t.mix9RootCalls;
        t.mix9Us+=1000.*milliseconds(Clock::now()-tick);
        n.rootMixed=true;
    }
    void projectPromotedRoot(Turn& t) {
        Node& n=*root;
        if(!n.expanded || !needsRootMix(n))return;
        std::array<float,225> logits{};
        const auto& map=symmetries()[n.sym];
        for(const auto& e:n.edges)logits[map[e.move]]=e.rawLogit;
        project(n,logits,t);
        ++t.mix9Promotions;
        float peak=-std::numeric_limits<float>::infinity();
        for(const auto& e:n.edges)peak=std::max(peak,logits[map[e.move]]);
        std::array<int,225> index{};
        for(int i=0;i<n.count;++i)index[n.legal[i]]=i;
        std::sort(n.edges.begin(),n.edges.end(),[&](const Edge& a,const Edge& b){return index[a.move]<index[b.move];});
        double total=0;
        for(auto& e:n.edges){e.prior=std::exp(logits[map[e.move]]-peak);total+=e.prior;}
        for(auto& e:n.edges)e.prior=float(e.prior/total);
        std::stable_sort(n.edges.begin(),n.edges.end(),[](const Edge& a,const Edge& b){return a.prior>b.prior;});
    }
    template<bool WithContempt>
    void deliverEvaluation(Node& n,const Evaluation& raw,Turn& t) {
        const float value=leafValue<WithContempt>(raw,n.lo,n.hi);
        if(n.lo<n.hi) {
            if(needsRootMix(n)) {
                auto projected=raw;
                project(n,projected.logits,t);
                n.expand(projected,1,value);
            } else n.expand(raw,1,value);
        }
        backup(dag,&n,value);
    }
    void attach(Node& n){
        if(n.record)return;
        n.record=dag.intern(n.hashes[n.proofSym],n.f,n.proofSym);
        if(n.parent)dag.link(n.parent->record,symmetries()[n.parent->proofSym][n.f.last],n.record);
        n.absorb();
    }
    static constexpr MoveMask all{~0ULL,~0ULL,~0ULL,~0ULL};
    void finishProbe(Node& n,bool asRoot){
        if(n.lo==n.hi){
            if(asRoot)n.count=omega_legal(n.state.get(),all.data(),n.legal.data());
        }else{
            n.count=omega_legal(n.state.get(),n.allowed.data(),n.legal.data());
            if(!n.count){
                if(n.lo>=0)throw std::logic_error("all certified defences lose at a nonloss node");
                n.lo=n.hi=-1;n.source=6;
                if(asRoot)n.count=omega_legal(n.state.get(),all.data(),n.legal.data());
            }else{
                dag.restrict(n.record,n.legal.data(),n.count,n.proofSym);
                if(n.expanded){
                    std::erase_if(n.edges,[&](const Edge& e){return !contains(n.allowed,e.move);});
                    double total=0;for(auto& e:n.edges)total+=e.prior;
                    if(total>0)for(auto& e:n.edges)e.prior=float(e.prior/total);
                }
            }
        }
        n.publish(dag);n.refresh(dag);
        if(asRoot && n.lo==0 && n.witness<0 && gh_terminal(n.state.get())==2){
            n.witness=gh_nonloss_move(n.state.get());n.publish(dag);
        }
    }
    void probe(Node& n,Turn& t,bool asRoot,Clock::time_point deadline){
        attach(n);n.absorb();
        if(n.probed && (!asRoot || n.rootProbed))return;
        ++t.probes;n.probed=true;n.rootProbed|=asRoot;
        if(rule==2 && n.f.ply>=110 && gh_terminal(n.state.get())==2 &&
           (n.lo<n.hi || (asRoot && n.source==16))){
            const bool white=n.f.ply%2==1;
            int move=asRoot && white?whitePlan.reply(n.f):-1;
            WhiteEndgamePlan fresh;
            if(move>=0 || proveWhiteEndgame(n.state.get(),n.f,fresh)){
                if(asRoot)t.reserveSquare=move>=0?whitePlan.hole:fresh.hole;
                int wdl=white?1:-1;
                if(wdl<n.lo || wdl>n.hi)throw std::logic_error("contradictory Renju endgame certificate");
                if(move<0){
                    move=fresh.first;
                    if(asRoot && white)whitePlan=fresh;
                }
                n.lo=n.hi=wdl;n.witness=move;n.source=16;
            }else if(asRoot && !white && endgameCandidate(n.state.get())){
                const auto until=std::min(deadline,Clock::now()+std::chrono::milliseconds(2));
                int count=omega_legal(n.state.get(),n.allowed.data(),n.legal.data());
                for(int i=0;i<count && Clock::now()<until;++i){
                    int p=n.legal[i];auto child=n.child(p);
                    if(proveWhiteEndgame(child->state.get(),child->f,fresh)){
                        n.allowed[p/64]&=~(1ULL<<(p%64));++t.endgamePruned;
                    }
                }
            }
        }
        if(n.lo==n.hi){finishProbe(n,asRoot);return;}
        if((rule==1 || rule==2) && n.f.ply>=5 && gh_terminal(n.state.get())==2){
            f17::Board b;
            f17::fromCells(n.f.cells.data(),b);
            auto rules=f17::Rule(rule);int side=n.f.ply%2;
            auto hard=hardThreats(b,side,rules);
            auto verdict=hard.defence;
            if(hard.attack.gain>=0){
                n.lo=n.hi=1;n.witness=hard.attack.gain;n.source=15;++t.f31Wins;
                if(n.parent)++t.f31Pruned;
            }else if(verdict.decision==f22::Decision::DefenderLoss){
                n.lo=n.hi=-1;n.source=14;
            }else if(verdict.decision==f22::Decision::DefenderWin){
                n.lo=n.hi=1;n.witness=verdict.winningMove;n.source=14;
            }else if(verdict.decision==f22::Decision::Restrict){
                MoveMask mask{};
                for(auto remaining=verdict.allowed;remaining.any();){
                    int p=remaining.pop();mask[p/64]|=1ULL<<(p%64);
                }
                int legalBefore=omega_legal(n.state.get(),n.allowed.data(),n.legal.data());
                for(int k=0;k<4;++k)n.allowed[k]&=mask[k];
                int legalAfter=omega_legal(n.state.get(),n.allowed.data(),n.legal.data());
                t.f22Pruned+=legalBefore-legalAfter;
            }
            // At internal nodes the same F31 test runs lazily on actual children.
            // At the root scan legal defences if a geometric fork can survive.
            if(asRoot && n.lo<n.hi && Clock::now()<deadline){
                bool fork=f17::detail::completions(b,1-side,f17::detail::exact(rules,1-side)).any();
                auto gains=f17::detail::fourGains(b,1-side,rules);
                while(!fork && gains.any()){
                    int m=gains.pop();
                    fork=f17::detail::anchoredFour(b.with(m,1-side),m,1-side,rules).count()>=2;
                }
                if(fork){
                    int count=omega_legal(n.state.get(),n.allowed.data(),n.legal.data());
                    for(int i=0;i<count && Clock::now()<deadline;++i){
                        int m=n.legal[i];
                        if(refuteInTwo(b,m,side,rules).gain<0)continue;
                        n.allowed[m/64]&=~(1ULL<<(m%64));++t.f31Pruned;
                    }
                }
            }
        }
        if(asRoot && n.lo<n.hi){
            int admissible=0;
            for(auto word:n.allowed)admissible+=std::popcount(word);
            if(admissible<=1){finishProbe(n,true);return;}
        }
        if(n.lo<n.hi){
            Verdict v{};
            gh_probe(n.state.get(),asRoot?15:7,asRoot?cfg.rootWork:cfg.leafWork,&v);
            n.lo=std::max(n.lo,v.lo);n.hi=std::min(n.hi,v.hi);
            if(n.lo>n.hi)throw std::logic_error("conflicting local proof");
            if(v.reason)n.source=v.reason;
            if(v.move>=0)n.witness=v.move;
            if(n.lo<n.hi)for(int k=0;k<4;++k)n.allowed[k]&=v.mask[k];
            if(n.lo<n.hi && cfg.inputVcf && v.reason!=5 && !n.featuresReady){
                NeuralVCF result{};
                omega_vcf_inputs(n.state.get(),cfg.inputVcf,&result);
                n.f.myVcf=uint8_t(result.mine);n.f.oppVcf=uint8_t(result.theirs);n.featuresReady=true;
                if(result.mine==1){n.witness=result.winningMove;n.lo=n.hi=1;n.source=3;}
                else if(result.theirs==1)for(int k=0;k<4;++k)n.allowed[k]&=result.zone[k];
            }
            if(asRoot && n.f.ply>=90 && n.lo<n.hi){
                auto left=std::chrono::duration_cast<std::chrono::microseconds>(deadline-Clock::now()).count();
                int m=left>0?omega_draw_bounded(n.state.get(),n.f.cells.data(),int(left)):-1;
                if(m>=0){n.witness=m;n.lo=n.hi=0;n.source=9;}
            }
        }
        finishProbe(n,asRoot);
    }

    double edgeValue(const Node& parent,const Edge& e,bool virtualLoss=false) const{
        const auto* c=e.child.get();
        if(!c)return parent.mean()-cfg.fpu;
        const double q=-c->mean(),mm=(c->expanded || c->lo==c->hi)?-c->mm:q;
        const double score=f27::blend(q,mm,cfg.alpha,{-double(c->hi),-double(c->lo)});
        if(!virtualLoss)return score;
        return omega::edgeMean(-score,c->visits,c->pending,c->lo,c->hi,parent.mean(),cfg.fpu);
    }
    Node* select(Node& n,const std::array<float,225>& priors,bool fused,int veto){
        n.absorb();
        if(n.lo==n.hi)return nullptr;
        if(!n.expanded)return n.pending?nullptr:&n;
        double explore=cfg.cpuct*std::sqrt(std::max(1,n.visits+n.pending));
        std::array<bool,225> tried{};
        for(;;){
            Edge* best=nullptr;double peak=-1e30;
            for(auto& e:n.edges){
                auto* c=e.child.get();
                if(c)c->absorb();
                if(tried[e.move] || (&n==root.get() && veto==e.move) ||
                   (c && (c->lo==c->hi || -c->lo<=n.lo || (!c->expanded && c->pending))))continue;
                double prior=(&n==root.get() && fused)?priors[e.move]:e.prior;
                double score=edgeValue(n,e,true)+explore*prior/(1+(c?c->visits+c->pending:0));
                if(score>peak){peak=score;best=&e;}
            }
            if(!best)return nullptr;
            if(!best->child)best->child=n.child(best->move);
            if(auto* leaf=select(*best->child,priors,fused,veto))return leaf;
            tried[best->move]=true;
        }
    }
    bool viable(int move) const{
        if(!root->permits(move))return false;
        for(const auto& e:root->edges)if(e.move==move && e.child)
            return -e.child->lo>=root->lo && (root->hi==-1 || e.child->lo<1);
        return true;
    }
    Edge* rootEdge(int move){
        for(auto& e:root->edges)if(e.move==move)return &e;
        return nullptr;
    }
    // Expand actual, legal PV edges through the normal B24/proof pipeline.
    // The shield's finite estimate never enters a proof or a neural backup.
    Node* pvFrontier(const Advice& a,int prefix,int plies,int veto){
        if(plies==0 || !a.pvLength || a.pv[0]!=a.move || a.depth<10)return nullptr;
        Node* n=root.get();
        for(int i=prefix<0?0:-1;i<std::min(plies,a.pvLength);++i){
            const int move=i<0?prefix:a.pv[i];
            if(n==root.get() && move==veto)return nullptr;
            if(n->lo==n->hi || !n->expanded)return nullptr;
            auto it=std::find_if(n->edges.begin(),n->edges.end(),[&](const Edge& e){return e.move==move;});
            if(it==n->edges.end())return nullptr;
            if(!it->child)it->child=n->child(move);
            Node* child=it->child.get();child->absorb();
            if(-child->lo<n->lo || child->lo==child->hi)return nullptr;
            if(!child->expanded)return child->pending?nullptr:child;
            n=child;
        }
        return nullptr;
    }
    void resetNeuralTree(){
        auto f=root->f;f.myVcf=f.oppVcf=0;
        // Allocate the replacement before transferring the existing board.
        root.reset(new Node(root->state.release(),f,nullptr));
    }
    std::vector<Edge*> ranking(int veto,const std::array<float,225>& priors,bool fused){
        std::vector<Edge*> order;
        int maxVisits=0;
        for(auto& e:root->edges){
            if(e.child)e.child->absorb();
            if(e.move==veto || (e.child && root->hi>-1 && (e.child->lo==1 || -e.child->lo<root->lo)))continue;
            order.push_back(&e);
            if(e.child)maxVisits=std::max(maxVisits,e.child->visits);
        }
        const int floor=std::max(1,int(std::ceil(cfg.supportFraction*maxVisits)));
        auto key=[&](const Edge* e){
            int visits=e->child?e->child->visits:0;
            return std::tuple(visits>=floor,visits>=floor?edgeValue(*root,*e):0.,visits,
                              fused?priors[e->move]:e->prior);
        };
        std::stable_sort(order.begin(),order.end(),[&](auto* a,auto* b){return key(a)>key(b);});
        return order;
    }
    int fallback() const{
        if(root->witness>=0 && root->permits(root->witness))return root->witness;
        int move=-1;double best=-1e30;
        int near=root->f.last<0?112:root->f.last;
        for(int i=0;i<root->count;++i){
            int m=root->legal[i];
            double score=-std::abs(m%15-near%15)-std::abs(m/15-near/15)
                         -.1*(std::abs(m%15-7)+std::abs(m/15-7));
            if(score>best){best=score;move=m;}
        }
        return move;
    }
    template<bool WithContempt>
    Turn run(double soft,double hard,const std::atomic<uint64_t>& stop,uint64_t seq){
        auto begin=Clock::now();
        auto at=[&](double ms){return begin+std::chrono::microseconds(int64_t(1000*ms));};
        auto now=[&]{return milliseconds(Clock::now()-begin);};
        auto stopped=[&]{return stop.load(std::memory_order_relaxed)>seq;};
        const int perspective=(WithContempt || cfg.drawCondition>0)?root->f.ply%2:-1;
        if(neuralPerspective!=perspective){
            if(neuralPerspective>=0)resetNeuralTree();
            neuralPerspective=perspective;
        }
        Turn t;t.initialBudget=t.budget=soft;t.reused=root->visits;t.inputLast=root->f.last;
        int hitsBefore=dag.hits,updatesBefore=dag.propagated;
        auto report=[&]{
            if(cfg.drawPressureMs && root->lo==0 && root->hi==0 && root->count>1 &&
               t.move>=0 && !stopped() && now()+8.<hard){
                auto chosen=chooseDrawAttack(root->state.get(),root->f,root->legal.data(),root->count,t.move,
                                             drawPlan,at(std::min(hard-6.,now()+cfg.drawPressureMs)));
                t.drawOriginal=t.move;t.drawTests=chosen.tests;t.drawCertificate=chosen.certified;
                t.drawContinued=chosen.continued;t.drawPressure=chosen.pressure;
                t.move=chosen.move;
                if(chosen.certified || chosen.continued)t.reason="certified_draw_attack";
            }
            t.visits=root->visits-t.reused;t.value=root->mean();t.mm=root->mm;
            t.lo=root->lo;t.hi=root->hi;t.elapsed=now();
            if(device.cpu){t.cpuEvals=t.gpu;t.gpu=0;}
            t.proofHits=dag.hits-hitsBefore;t.dagUpdates=dag.propagated-updatesBefore;
            if(t.move>=0 && !root->permits(t.move))throw std::logic_error("move outside admissible root");
            return t;
        };
        probe(*root,t,true,at(std::min({5.,.10*soft,hard-8.})));
        if(root->lo<root->hi && root->hi==1 && root->count>1 && !stopped()){
            auto started=Clock::now();
            auto win=forcingWin(root->f,std::min(at(hard-8.),started+
                 std::chrono::microseconds(std::max(0,int(cfg.rootTacticsMs*1000)-32))),cfg.vctNodes);
            t.tacticalUs=1000*milliseconds(Clock::now()-started);
            if(win.gain>=0 && root->permits(win.gain)){
                root->lo=root->hi=1;root->witness=win.gain;root->source=win.source;
                t.rootTactic=win.source;root->publish(dag);
            }
        }
        if(root->lo==root->hi || root->count<=1 || hard-now()<55. || stopped()){
            t.move=fallback();t.reason=root->lo==root->hi?proofName(root->source):
                root->count==1?"forced_block":"clock_fallback";
            return report();
        }
        const bool cpuEligible=shield && shield->available();
        bool cpuActive=false,replyPhase=false,replyWanted=false,replyStopped=false,resumedRoot=false;
        int rootMateMove=-1;bool early=false;
        Advice cpu,reply,prior;int veto=-1;
        std::array<float,225> fusedPriors{};bool fused=false;
        std::array<Flight,2> flights{};uint64_t issued=0;
        // This worker only reads a copied diagram. The search thread owns
        // every tree and DAG mutation, and joins the worker on its own clock.
        std::future<TacticalProof> forcing;
        std::array<bool,225> checked{};
        int forcingMove=-1;
        double nextForcingAt=0;
        auto collectForcing=[&](bool wait){
            if(!forcing.valid())return;
            if(!wait && forcing.wait_for(std::chrono::seconds(0))!=std::future_status::ready)return;
            auto proof=forcing.get();
            if(proof.gain<0)return;
            if(forcingMove<0){
                if(root->hi!=1)throw std::logic_error("forcing win conflicts with root upper bound");
                if(!root->permits(proof.gain))throw std::logic_error("forcing win outside root defences");
                root->lo=root->hi=1;root->witness=proof.gain;root->source=proof.source;
                root->publish(dag);++t.parallelWins;t.dfpnWins+=int(proof.source==17);return;
            }
            auto* edge=rootEdge(forcingMove);
            if(!edge)return;
            if(!edge->child)edge->child=root->child(forcingMove);
            Node& child=*edge->child;attach(child);
            if(child.hi!=1)throw std::logic_error("forcing reply conflicts with certified defence");
            child.lo=child.hi=1;child.witness=proof.gain;child.source=proof.source;
            child.publish(dag);root->refresh(dag);++t.parallelVetoes;t.dfpnVetoes+=int(proof.source==17);
        };
        auto seekForcing=[&](double elapsed){
            collectForcing(false);
            if(root->lo==root->hi || forcing.valid() || t.parallelChecks>=5 || elapsed<nextForcingAt)return;
            double end=std::min({elapsed+cfg.parallelVctMs,soft-10.,hard-40.});
            if(end<elapsed+3.)return;
            Features position=root->f;
            forcingMove=-1;
            if(t.parallelChecks>0){
                nextForcingAt=elapsed+std::max(10.,soft*.11);
                auto choices=ranking(veto,fusedPriors,fused);
                if(choices.empty())return;
                int move=choices.front()->move;
                if(checked[move])move=cpu.move;
                if(!viable(move) || move==veto || checked[move])return;
                checked[move]=true;forcingMove=move;
                position.cells[move]=uint8_t(1+position.ply%2);++position.ply;position.last=move;
            }else nextForcingAt=.23*soft;
            ++t.parallelChecks;
            const bool useDfpn=cfg.parallelDfpn && (position.rule==1 || position.rule==2);
            t.dfpnChecks+=int(useDfpn);
            forcing=std::async(std::launch::async,[position,deadline=at(end),nodes=std::max(cfg.parallelVctNodes,cfg.vctNodes),
                                                  plies=cfg.parallelVctPlies,useDfpn]{
                if(useDfpn){
                    f17::Board b;
                    if(!f17::fromCells(position.cells.data(),b))throw std::logic_error("invalid df-pn position");
                    auto proof=dfpn::prove(b,position.ply%2,f17::Rule(position.rule),deadline,1600);
                    if(proof && Clock::now()<deadline)return TacticalProof{proof->gain,17};
                    return TacticalProof{};
                }
                return forcingWin(position,deadline,nodes,plies,1800);
            });
        };
        auto note=[&](Advice a){
            if(replyPhase){
                if(a.hasScore){
                    reply=a;
                    if(a.mate>0)veto=t.replyMove;
                }
                if(a.complete){reply.complete=true;if(t.replyMs==0)t.replyMs=now()-t.replyStartMs;}
            }else{
                if(a.hasScore && (!resumedRoot || a.depth>=cpu.depth || a.mate>0))cpu=a;
                if(prior.move<0)prior=shield->openingPrior();
                if(cpu.mate>0 && cpu.move!=veto && root->hi==1 && viable(cpu.move))rootMateMove=cpu.move;
            }
        };
        projectPromotedRoot(t);
        auto fusePrior=[&]{
            if(fused || !root->expanded || prior.depth!=6 || !viable(prior.move))return;
            std::vector<double> mass;mass.reserve(root->edges.size());
            int index=-1;
            for(const auto& e:root->edges){
                if(e.move==prior.move)index=int(mass.size());
                mass.push_back(e.prior);
            }
            if(index<0 || !f20::fuse(int(mass.size()),index,cfg.cpuPrior,f20::Pool::kl,
                                     [&](int i)->double&{return mass[i];},true))return;
            for(size_t i=0;i<mass.size();++i)fusedPriors[root->edges[i].move]=float(mass[i]);
            fused=true;t.priorMove=prior.move;t.priorDepth=prior.depth;
        };
        auto consume=[&](Flight& flight){
            auto* slot=flight.slot;
            if(!slot->finishBy(at(std::min(hard-15.,soft+32.)))){
                t.discarded+=int(flight.leaves.size());
                flight.release();
                // Discarded device work must finish before the opponent's clock.
                do{slot->reclaim();if(slot->busy)std::this_thread::yield();}while(slot->busy);
            }else{
                auto deliver=[&](Node* node,const Evaluation& e){
                    reserve(node,-1);
                    node->absorb();
                    deliverEvaluation<WithContempt>(*node,e,t);
                };
                for(size_t i=0;i<flight.leaves.size();++i){
                    auto* node=flight.leaves[i];
                    auto e=slot->get<WithContempt>(int(i),cfg.stdDrawContempt,node->f.ply%2==perspective);
                    if(cfg.cacheEntries)cache[node->hash%cache.size()].save(*node,e,perspective);
                    deliver(node,e);
                    for(auto [row,other]:flight.aliases)if(row==i){deliver(other,e);++t.hits;++t.coalesced;}
                }
            }
            flight.clear();
        };
        int stableMove=-1,stableChecks=0,nextCheck=root->visits+24;
        bool consideredExtension=false;
        double searchStart=now(),probeLimit=0;
        const double bankWindow=hard>4*t.initialBudget?std::min(700.,cfg.replyBankFraction*hard):0.;
        double retryUntil=0.;
        auto extraReply=[&](double from){
            const double end=hard>2.5*t.initialBudget?hard-65.:soft-8.;
            const double ordinary=std::min(double(cfg.replyConfirmMs),.75*t.initialBudget);
            return std::min(end-from,std::max(ordinary,cpu.mate==0?bankWindow:0.));
        };
        auto finiteAlarm=[&]{
            return (cfg.replyConfirmMs || bankWindow>0) && reply.hasScore && !reply.mate &&
                   reply.depth>=7 && reply.score>=cfg.replyConfirmScore;
        };
        while(root->lo<root->hi && !stopped()){
            double elapsed=now();
            if(cfg.parallelVctMs){
                seekForcing(elapsed);
                if(root->lo==root->hi)break;
            }
            if(!cpuActive && cpuEligible && elapsed<std::max(25.,soft*.25)){
                const auto& stored=cache[root->hash%cache.size()];
                if(cfg.f50Order && cfg.cacheEntries && stored.matches(*root,perspective)){
                    auto foul=featureFouls(root->state.get(),root->f,root->legal.data(),root->count,root->allowed==all);
                    auto mass=f50::fullBoardPolicy(stored.eval.logits.data(),symmetries()[root->sym],[&](int p){
                        return !root->f.cells[p] && (root->f.rule!=2 || (root->f.ply%2) || !contains(foul,p));
                    });
                    cpuActive=shield->start(hist,int(soft*1.4),{},false,&mass);
                    t.f50Sent+=int(cpuActive);
                }else if(!cfg.f50Order || elapsed>=8. || root->expanded)
                    cpuActive=shield->start(hist,int(soft*1.4));
            }
            if(cpuActive){
                note(shield->poll());fusePrior();
                if(rootMateMove>=0)break;
                if(cfg.disagreementExtension>0 && !consideredExtension && !replyPhase &&
                   elapsed>=t.initialBudget*.52 && root->f.ply>=10 && root->f.ply<=52 &&
                   hard>4*t.initialBudget && cpu.depth>=10 && viable(cpu.move)){
                    consideredExtension=true;
                    auto choices=ranking(-1,fusedPriors,fused);
                    if(choices.size()>1 && choices.front()->move!=cpu.move &&
                       choices[0]->child && choices[1]->child &&
                       edgeValue(*root,*choices[0])-edgeValue(*root,*choices[1])<.12)
                        t.budget=soft=std::min(hard-55.,t.initialBudget*(1+cfg.disagreementExtension));
                }
                // STOP and the next board's idle acknowledgement took about
                // 30 ms in the screened rapid games. Start that handoff early,
                // then recheck the live leader when the child can take over.
                double replyTarget=soft*cfg.replyAt;
                double armAt=replyTarget-std::min(32.,.13*soft);
                double launchAt=replyTarget-(cfg.replyAt>.60?std::min(7.,.015*soft):0.);
                if(!replyPhase && !resumedRoot && elapsed>=armAt && cpu.depth>=6 && viable(cpu.move) && elapsed+12.<soft){
                    auto order=ranking(-1,fusedPriors,fused);
                    if(!order.empty() && order.front()->move!=cpu.move && !replyWanted){
                        replyWanted=true;t.replyRequestMs=now();
                    }
                    if(replyWanted && !cpu.complete)shield->requestStop();
                    if(replyWanted && cpu.complete && elapsed>=launchAt && !order.empty() && order.front()->move!=cpu.move){
                        int candidate=order.front()->move;
                        auto h=hist;h.push_back(candidate);
                        double window=std::min({80.,soft-elapsed-4.,hard-elapsed-30.});
                        if(window>=12. && shield->start(h,int(window+std::max(double(cfg.replyConfirmMs),bankWindow)))){
                            replyPhase=true;t.replyMove=candidate;t.replyStartMs=now();
                            probeLimit=t.replyStartMs+window;
                        }
                    }else if(replyWanted && cpu.complete && elapsed>=launchAt && !order.empty() &&
                             order.front()->move==cpu.move && elapsed+55.<soft && shield->start(hist,int(soft-elapsed))){
                        resumedRoot=true;replyWanted=false;t.resumedRootAt=now();
                    }
                }
                // A large finite reply score only buys time to search for mate.
                // The hard veto still requires a positive mate on this child.
                if(replyPhase && !replyStopped && !reply.complete && !t.confirmationMs && finiteAlarm()){
                    double extra=extraReply(probeLimit);
                    if(extra>=15.){
                        t.confirmationMs=extra;probeLimit+=extra;
                        soft=t.budget=std::max(soft,probeLimit+8.);
                    }
                }
                if(replyPhase && !replyStopped && (elapsed>=probeLimit || veto>=0)){
                    shield->requestStop();replyStopped=true;
                }
                // The deepest finite PV can arrive with the coordinate after STOP.
                // Re-open that exact child from the resident TT on our own clock.
                if(replyPhase && reply.complete && !t.confirmationMs && !retryUntil && veto<0 && finiteAlarm()){
                    double extra=extraReply(elapsed);
                    if(extra>=25.){
                        retryUntil=elapsed+extra;
                        soft=t.budget=std::max(soft,retryUntil+8.);
                    }
                }
                bool pendingRetry=replyPhase && reply.complete && !t.confirmationMs && veto<0 && retryUntil>=elapsed+15.;
                if(pendingRetry){
                    auto h=hist;h.push_back(t.replyMove);
                    if(shield->start(h,int(retryUntil-elapsed))){
                        t.confirmationMs=retryUntil-elapsed;++t.replyRestarts;t.replyMs=0;
                        reply.complete=false;replyStopped=false;probeLimit=retryUntil;
                    }
                }
                if(replyPhase && reply.complete && !pendingRetry && elapsed+55.<soft){
                    std::vector<int> choices;
                    if(veto>=0)for(auto& edge:root->edges)if(edge.move!=veto && viable(edge.move))choices.push_back(edge.move);
                    if((veto<0 || !choices.empty()) && shield->start(hist,int(soft-elapsed),choices,true)){
                        resumedRoot=true;replyPhase=false;t.resumedRootAt=now();
                    }
                }
            }
            if(elapsed>=soft || elapsed+48.>=hard)break;
            if(root->visits>=nextCheck && elapsed>=cfg.agreementAt*soft && !replyWanted && !replyPhase && cpu.depth>=8){
                nextCheck=root->visits+24;
                auto order=ranking(-1,fusedPriors,fused);
                if(!order.empty() && order.front()->child && cpu.move==order.front()->move &&
                   order.front()->child->visits>.78*std::max(1,root->visits-1)){
                    stableChecks=(stableMove==cpu.move)?stableChecks+1:1;stableMove=cpu.move;
                    if(stableChecks>=2){early=true;break;}
                }else stableChecks=0;
            }
            int free=flights[0].slot?(flights[1].slot?-1:1):0;
            if(free<0){consume(flights[flights[0].order<flights[1].order?0:1]);continue;}
            if(!root->expanded && flights[1-free].slot){consume(flights[1-free]);continue;}
            auto& flight=flights[free];
            auto* slot=root->expanded?batch->slots[free].get():single->slots[0].get();
            int progress=0;
            while(int(flight.leaves.size())<slot->batch && root->lo<root->hi && now()<soft && !stopped()){
                Node* n=nullptr;
                const int k=std::max(int(cfg.adviceMargin>0),cfg.pvAnchorPlies);
                if(k && t.cpuAnchors<std::max(4,3*k)){
                    if(t.replyMove>=0 && cfg.pvAnchorPlies)n=pvFrontier(reply,t.replyMove,cfg.pvAnchorPlies,veto);
                    if(!n)n=pvFrontier(cpu,-1,k,veto);
                    if(n)++t.cpuAnchors;
                }
                if(!n)n=select(*root,fusedPriors,fused,veto);
                if(!n)break;
                probe(*n,t,false,at(soft));++progress;
                if(n->lo==n->hi){backup(dag,n,double(n->lo));continue;}
                if(n->count==1 && n!=root.get()){
                    Evaluation forced{};forced.value=float(-n->parent->mean());
                    n->expand(forced,1,forced.value);continue;
                }
                auto& entry=cache[n->hash%cache.size()];
                if(cfg.cacheEntries && entry.matches(*n,perspective)){
                    deliverEvaluation<WithContempt>(*n,entry.eval,t);++t.hits;
                    if(n==root.get())break;
                    continue;
                }
                if(flight.share(*n) || flights[1-free].share(*n))continue;
                const auto fouls=featureFouls(n->state.get(),n->f,n->legal.data(),n->count,n->allowed==all);
                int row=int(flight.leaves.size());
                reserve(n,1);slot->fill(row,n->f,n->sym,fouls.data());
                // V101 global 13 is the utility of a draw for the side to play.
                // B24 still returns WDL and the zero-sum W-L backup stays unchanged.
                if(cfg.drawCondition>0)slot->storage[1][row*39+13]=float(
                    n->f.ply%2==perspective?-cfg.drawCondition:cfg.drawCondition);
                flight.leaves.push_back(n);
            }
            if(!flight.leaves.empty()){
                if(stopped() || root->lo==root->hi || now()+42.>=hard){
                    flight.release();flight.clear();break;
                }
                flight.slot=slot;flight.order=issued++;slot->start();
                t.gpu+=int(flight.leaves.size());t.slots+=slot->batch;
            }else if(flights[1-free].slot)consume(flights[1-free]);
            else if(!progress)break;
        }
        if(cpuActive)shield->requestStop();
        for(auto& f:flights)if(f.slot)consume(f);
        collectForcing(true);
        if(cpuActive || (cpuEligible && shield->recovering())){
            auto a=shield->stop(at(std::min(hard-7.,now()+22.)));
            if(cpuActive)note(a);
        }
        if(replyPhase && t.replyMs==0)t.replyMs=now()-t.replyStartMs;
        t.searchMs=now()-searchStart;
        t.cpuMove=cpu.move;t.cpuScore=cpu.score;t.cpuDepth=cpu.depth;t.cpuMate=cpu.mate;
        t.rootMateMove=rootMateMove;
        t.replyMate=reply.mate;t.replyScore=reply.score;t.replyDepth=reply.depth;
        root->refresh(dag);
        auto order=ranking(veto,fusedPriors,fused);
        for(size_t i=0;i<std::min<size_t>(order.size(),6);++i){
            auto& e=*order[i];auto* c=e.child.get();
            t.candidates.push_back({double(e.move),double(c?c->visits:0),c?-c->mean():root->mean(),
                    double(fused?fusedPriors[e.move]:e.prior),c?-c->mm:root->mean(),edgeValue(*root,e)});
        }
        if(root->lo==root->hi){t.move=fallback();t.reason=proofName(root->source);}
        else if(rootMateMove>=0 && root->hi==1 && viable(rootMateMove)){t.move=rootMateMove;t.reason="cpu_mate";}
        else if(root->lo==0 && root->witness>=0){
            t.move=root->witness;t.reason="nonloss";
            for(auto* edge:order){
                if(edge->move==root->witness)break;
                // The opponent's exact upper bound of zero guarantees at least
                // a draw. An open lower bound still permits a win on this line.
                if(edge->child && edge->child->hi==0 && edge->child->lo<0 && edgeValue(*root,*edge)>0){
                    t.move=edge->move;t.reason="attack_nonloss";break;
                }
            }
        }
        else{
            t.move=order.empty()?(viable(cpu.move)?cpu.move:fallback()):order.front()->move;
            if(veto>=0 && cpu.move!=veto && viable(cpu.move)){
                t.move=cpu.move;t.reason="tier1_veto";
            }else if(cpu.mate==0 && cpu.hasScore && cpu.depth>=12 && cpu.score>=cfg.advantageScore &&
                     root->hi==1 && cpu.move!=veto && viable(cpu.move)){
                t.move=cpu.move;t.reason="cpu_advantage";
            }else if(cfg.adviceMargin>0 && !order.empty() && t.move!=cpu.move && cpu.mate==0 &&
                     cpu.hasScore && cpu.depth>=12 && cpu.move!=veto && viable(cpu.move)){
                auto* proposed=rootEdge(cpu.move);
                if(proposed && proposed->child && proposed->child->visits &&
                   edgeValue(*root,*order.front())-edgeValue(*root,*proposed)<=cfg.adviceMargin){
                    t.move=cpu.move;t.reason="cpu_near_tie";
                }
            }else if(early && t.move==cpu.move)t.reason="agreement";
            if(now()<hard-6. && !stopped()){
                std::vector<int> candidates{t.move};
                if(viable(cpu.move) && cpu.move!=t.move && cpu.move!=veto)candidates.push_back(cpu.move);
                for(auto* e:order)if(std::find(candidates.begin(),candidates.end(),e->move)==candidates.end())
                    candidates.push_back(e->move);
                auto until=at(std::min(hard-5.,now()+3*cfg.candidateTacticsMs));
                for(int m:candidates){
                    if(m==veto)continue;
                    t.move=m;
                    if(Clock::now()>=until)break;
                    auto child=root->child(m);
                    if(gh_terminal(child->state.get())!=2)break;
                    auto proof=forcingWin(child->f,std::min(until,Clock::now()+
                        std::chrono::microseconds(int(cfg.candidateTacticsMs*1000))),cfg.vctNodes);
                    ++t.tacticalChecks;
                    if(proof.gain<0)break;
                    attach(*child);
                    child->lo=child->hi=1;child->witness=proof.gain;child->source=proof.source;
                    child->publish(dag);++t.tacticalVeto;t.reason="forcing_veto";
                }
                root->refresh(dag);
                if(root->lo==root->hi){t.move=fallback();t.reason=proofName(root->source);}
            }
        }
        // A later GPU leader can replace the child already checked at 65%.
        // Both finite scores below only select a position for the extra probe.
        if(cfg.finalReplyMs && cpuActive && shield->available() && !shield->deferred() &&
           root->lo==-1 && root->hi==1 && cpu.hasScore && !cpu.mate && cpu.score<=250 &&
           veto<0 && reply.hasScore && !reply.mate && reply.depth>=7 && reply.score>=180 &&
           t.replyMove!=t.move && viable(t.replyMove) && viable(t.move) && !stopped() && hard-now()>70.){
            auto h=hist;h.push_back(t.move);
            const double beginProbe=now();
            double base=std::min(double(cfg.finalReplyMs),hard-beginProbe-40.);
            double extra=std::min({260.,bankWindow,std::max(0.,hard-beginProbe-base-55.)});
            bool active=false;
            while(!active && now()<beginProbe+12. && !stopped()){
                active=shield->start(h,int(base+extra));
                if(!active)std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            if(active){
                const double started=now();
                double end=std::min(hard-30.,started+base);
                Advice latest;
                bool mated=false;
                auto inspect=[&](const Advice& sample){
                    if(!sample.hasScore)return;
                    if(!mated || sample.mate>0)latest=sample;
                    mated|=sample.mate>0;
                    if(sample.depth>=7 && !sample.mate && sample.score>=cfg.replyConfirmScore)
                        end=std::min(hard-30.,started+base+extra);
                };
                while(now()<end && !stopped()){
                    auto sample=shield->poll();inspect(sample);
                    if(mated || sample.complete)break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                inspect(shield->stop(at(std::min(hard-7.,now()+22.))));
                t.finalReplyMove=t.move;t.finalReplyDepth=latest.depth;t.finalReplyScore=latest.score;
                t.finalReplyMate=mated?1:latest.mate;t.finalReplyWall=now()-started;
                if(mated){t.move=t.replyMove;t.reason="final_tier1_veto";}
            }
        }
        return report();
    }
};
Search::Search(const fs::path& home,const Options& o,const fs::path& model)
    :p(std::make_unique<Impl>(home,o,model)){reset(1);}
Search::~Search()=default;
void Search::reset(int rule){
    p->rule=rule;p->root.reset();p->hist.clear();p->dag.clear();p->neuralPerspective=-1;p->whitePlan={};p->drawPlan={};
    for(auto& c:p->cache)c.occupied=false;
    set({});
    if(p->shield && !p->shield->available())p->shield=p->makeShield();
    if(p->shield)p->shield->reset(rule);
}
void Search::set(const std::vector<int>& history,bool knownLast) {
    const int last=history.empty() || !knownLast?-1:history.back();
    if(p->root && p->hist==history && p->root->f.last==last && (!knownLast || !p->diagramPly))return;
    if(knownLast && !p->diagramPly && extend(history))return;
    Features f;f.rule=p->rule;f.ply=int(history.size());f.last=history.empty()||!knownLast?-1:history.back();
    for(size_t i=0;i<history.size();i++){
        int m=history[i];if(m<0||m>=225||f.cells[m])throw std::invalid_argument("invalid BOARD");
        f.cells[m]=uint8_t(1+i%2);
    }
    State* state=nullptr;
    if(knownLast){std::vector<uint8_t> moves(history.begin(),history.end());state=gh_root(f.rule,moves.data(),f.ply);}
    else state=omega_diagram(f.rule,f.cells.data());
    auto tree=std::make_unique<Node>(state,f,nullptr);p->hist=history;p->root=std::move(tree);
    p->diagramPly=knownLast?0:f.ply;
}
bool Search::extend(const std::vector<int>& history){
    if(!p->root || p->hist.size()>history.size() || history.size()-p->hist.size()>2 ||
       !std::equal(p->hist.begin(),p->hist.end(),history.begin()))return false;
    // Validate both stones before committing either to the resident position.
    const State* prior=p->root->state.get();
    std::unique_ptr<State,StateDeleter> trial;
    for(size_t i=p->hist.size();i<history.size();++i){
        trial.reset(gh_child(prior,history[i]));prior=trial.get();
        if(!prior)return false;
    }
    for(size_t i=p->hist.size();i<history.size();++i)advance(history[i]);
    return true;
}
void Search::advance(int move) {
    if(move<0 || move>=225 || p->root->f.cells[move]) throw std::invalid_argument("invalid move");
    std::unique_ptr<Node> child;
    for(auto& edge:p->root->edges) if(edge.move==move && edge.child){child=std::move(edge.child);break;}
    if(!child) child=p->root->child(move);
    child->parent=nullptr;p->root=std::move(child);p->hist.push_back(move);
}
void Search::takeBack(int move){
    if(p->hist.empty() || p->hist.back()!=move || int(p->hist.size())<=p->diagramPly)
        throw std::invalid_argument("TAKEBACK requires a known last move");
    auto history=p->hist;history.pop_back();
    if(!p->diagramPly){set(history);return;}
    Features f=p->root->f;f.cells[move]=0;--f.ply;f.myVcf=f.oppVcf=0;
    f.last=f.ply>p->diagramPly?history.back():-1;
    auto node=std::make_unique<Node>(omega_diagram(f.rule,f.cells.data()),f,nullptr);
    p->root=std::move(node);p->hist=std::move(history);
}
void Search::setRootMix9(bool enabled){
    if(enabled==p->cfg.rootMix9)return;
    if(enabled && OMEGA_F68_ARM!=2)throw std::invalid_argument("RootMix9 requires F68 Arm 2");
    auto* mixer=enabled?&RootMix9::resident(p->home):nullptr;
    p->resetNeuralTree(); // Existing visits and priors were accumulated under the old policy.
    p->mixer=mixer;
    p->cfg.rootMix9=enabled;
}
void Search::setB24Model(const fs::path& model){
    // Both batches must compile, bind their named tensors and finish warm-up before commit.
    auto single=p->makeKernel(model,1);
    auto batch=p->makeKernel(model,8);
    p->resetNeuralTree();
    for(auto& entry:p->cache)entry.occupied=false;
    p->single.swap(single);
    p->batch.swap(batch);
}
void Search::clearCache(){
    p->resetNeuralTree();
    p->dag.clear();p->whitePlan={};p->drawPlan={};
    for(auto& c:p->cache)c.occupied=false;
    if(p->shield && p->shield->available())p->shield->reset(p->rule);
}
const std::vector<int>& Search::history() const{return p->hist;}
const std::string& Search::device() const{return p->device.name;}
Turn Search::think(double soft,double hard,const std::atomic<uint64_t>& stop,uint64_t seq){
    if(useDrawContempt(p->rule,p->cfg.stdDrawContempt))return p->run<true>(soft,hard,stop,seq);
    return p->run<false>(soft,hard,stop,seq);
}
}
