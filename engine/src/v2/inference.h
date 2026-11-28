// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <openvino/c/openvino.h>
#include "model_paths.h"
#include "safe_wdl.h"
#undef BOOLEAN
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace omega {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
inline double milliseconds(Clock::duration t) {
    return std::chrono::duration<double,std::milli>(t).count();
}
inline void check(ov_status_e s) {
    if (s == OK) return;
    const char* detail = ov_get_last_err_msg();
    throw std::runtime_error(detail ? detail : ov_get_error_info(s));
}
template<class T, void(*release)(T*)> struct Ov {
    T* p = nullptr;
    Ov() = default;
    Ov(const Ov&) = delete;
    ~Ov() { if(p) release(p); }
};

struct Features {
    std::array<uint8_t,225> cells{}; // zero empty, one black, two white
    int rule=1, ply=0, last=-1;
    uint8_t myVcf=0,oppVcf=0;
};
using Map = std::array<uint8_t,225>;
inline const std::array<Map,8>& symmetries() {
    static const auto maps=[] {
        std::array<Map,8> result{};
        for(int d=0;d<8;d++) for(int p=0;p<225;p++) {
            int x=p%15, y=p/15;
            if(d&4) std::swap(x,y);
            if(d&1) x=14-x;
            if(d&2) y=14-y;
            result[d][p]=uint8_t(x+15*y);
        }
        return result;
    }();
    return maps;
}
inline void encode(const Features& board, int symmetry, float* spatial, float* global) {
    std::fill_n(spatial,22*225,0.0f);
    std::fill_n(spatial,225,1.0f);
    std::fill_n(global,39,0.0f);
    int color=1+board.ply%2;
    const auto& map=symmetries()[symmetry];
    for(int p=0;p<225;p++) if(board.cells[p])
        spatial[(board.cells[p]==color?225:450)+map[p]]=1;
    if(board.last>=0) {
        global[1]=1;
        spatial[6*225+map[board.last]]=1;
    }
    global[3]=board.rule==1;
    global[4]=board.rule==2;
    global[5]=board.rule==2 ? (board.ply%2?1.f:-1.f) : 0.f;
    if(board.myVcf)global[6+board.myVcf]=1;
    if(board.oppVcf)global[9+board.oppVcf]=1;
}
struct Evaluation {
    std::array<float,225> logits{};
    float value=0, contemptCandidate=0;
};
template<bool WithContempt=false>
inline Evaluation readEvaluation(const float* policy,const float* wdl,double kappa=0,bool rootToMove=true) {
    Evaluation result;
    std::copy_n(policy,225,result.logits.begin());
    float maximum=std::max({wdl[0],wdl[1],wdl[2]});
    float w=std::exp(wdl[0]-maximum),l=std::exp(wdl[1]-maximum),d=std::exp(wdl[2]-maximum);
    result.value=(w-l)/(w+l+d);
    if constexpr (WithContempt) {
        const double mass=double(w)+l+d;
        // Gate on the searching player's loss probability. Return a side-to-move
        // value so alternating negamax backups keep the draw penalty's sign.
        result.contemptCandidate=rootToMove
            ? drawContemptCandidate(result.value,w/mass,l/mass,d/mass,kappa)
            : -drawContemptCandidate(-result.value,l/mass,w/mass,d/mass,kappa);
    }
    if(!std::isfinite(result.value) || !std::all_of(result.logits.begin(),result.logits.end(),
                                                  [](float f){return std::isfinite(f);}))
        throw std::runtime_error("nonfinite neural network output");
    return result;
}
struct Slot {
    int batch;
    std::array<std::vector<float>,4> storage;
    std::array<Ov<ov_tensor_t,ov_tensor_free>,4> tensors;
    Ov<ov_infer_request_t,ov_infer_request_free> request;
    bool busy=false,discarded=false;
    explicit Slot(ov_compiled_model_t* model,int b):batch(b) {
        check(ov_compiled_model_create_infer_request(model,&request.p));
        const char* names[]={"input_spatial","input_global","out_policy","out_value"};
        std::vector<std::vector<int64_t>> shapes={{b,22,15,15},{b,39},{b,4,226},{b,3}};
        for(int i=0;i<4;i++) {
            size_t size=1;
            for(auto dim:shapes[i]) size*=dim;
            storage[i].resize(size);
            ov_shape_t shape{};
            check(ov_shape_create(shapes[i].size(),shapes[i].data(),&shape));
            auto status=ov_tensor_create_from_host_ptr(F32,shape,storage[i].data(),&tensors[i].p);
            ov_shape_free(&shape);
            check(status);
            check(ov_infer_request_set_tensor(request.p,names[i],tensors[i].p));
        }
        for(int i=0;i<b;i++) fill(i,Features{},0);
    }
    void fill(int row,const Features& board,int symmetry,const uint64_t* blackFouls=nullptr) {
        encode(board,symmetry,storage[0].data()+row*4950,storage[1].data()+row*39);
        if(blackFouls && board.rule==2){
            storage[1][row*39+6]=1;
            float* plane=storage[0].data()+row*4950+(3+board.ply%2)*225;
            const auto& map=symmetries()[symmetry];
            for(int k=0;k<4;k++)for(auto word=blackFouls[k];word;word&=word-1)
                plane[map[64*k+std::countr_zero(word)]]=1;
        }
    }
    void start() { check(ov_infer_request_start_async(request.p)); busy=true; }
    void wait() { if(busy) { check(ov_infer_request_wait(request.p)); busy=false; } }
    bool finishBy(Clock::time_point deadline) {
        auto ms=std::chrono::duration_cast<std::chrono::milliseconds>(deadline-Clock::now()).count();
        auto status=ov_infer_request_wait_for(request.p,std::max<int64_t>(0,ms));
        if(status==OK){busy=false;return true;}
        if(status!=RESULT_NOT_READY)check(status);
        // Sever all tree references on timeout. The slot owns its tensors until
        // the plugin acknowledges cancellation or completes the discarded job.
        discarded=true;
        ov_infer_request_cancel(request.p);
        return false;
    }
    void reclaim() {
        if(!discarded)return;
        auto status=ov_infer_request_wait_for(request.p,0);
        if(status==RESULT_NOT_READY)return;
        if(status!=OK && status!=INFER_CANCELLED) {
            const char* why=ov_get_last_err_msg();
            if(!why || std::string(why).find("cancel")==std::string::npos)check(status);
        }
        busy=false;discarded=false;
    }
    template<bool WithContempt=false>
    Evaluation get(int row,double kappa=0,bool rootToMove=true) const {
        return readEvaluation<WithContempt>(storage[2].data()+row*904,storage[3].data()+row*3,kappa,rootToMove);
    }
    ~Slot(){ if(busy) ov_infer_request_wait(request.p); }
};
struct Kernel {
    Ov<ov_compiled_model_t,ov_compiled_model_free> compiled;
    std::vector<std::unique_ptr<Slot>> slots;
    const bool mixedPrecision;
    Kernel(ov_core_t* core,const fs::path& path,const fs::path& cache,int b,int streams,int requests,bool cpu)
        :mixedPrecision(path.stem().wstring().ends_with(L"_mixed")) {
        Ov<ov_model_t,ov_model_free> model;
        check(ov_core_read_model_unicode(core,path.c_str(),nullptr,&model.p));
        const char* names[]={"input_spatial","input_global"};
        int64_t spatial[]={b,22,15,15}, global[]={b,39};
        ov_partial_shape_t shapes[2]{};
        check(ov_partial_shape_create_static(4,spatial,&shapes[0]));
        check(ov_partial_shape_create_static(2,global,&shapes[1]));
        auto status=ov_model_reshape(model.p,names,shapes,2);
        for(auto& shape:shapes) ov_partial_shape_free(&shape);
        check(status);
        std::string n=std::to_string(streams);
        fs::create_directories(cache);
        if(cpu) {
            check(ov_core_compile_model(core,model.p,"CPU",12,&compiled.p,
                "NUM_STREAMS","1","INFERENCE_NUM_THREADS","1",
                "ENABLE_CPU_PINNING","NO","INFERENCE_PRECISION_HINT","f32","PERFORMANCE_HINT","LATENCY",
                "CACHE_DIR",cache.string().c_str()));
        } else check(ov_core_compile_model(core,model.p,"GPU",10,&compiled.p,
            "NUM_STREAMS",n.c_str(),"INFERENCE_PRECISION_HINT",mixedPrecision?"dynamic":"f16","PERFORMANCE_HINT","LATENCY",
            "COMPILATION_NUM_THREADS","2","CACHE_DIR",cache.string().c_str()));
        for(int i=0;i<requests;i++) {
            auto s=std::make_unique<Slot>(compiled.p,b);
            s->start(); s->wait(); s->get(0);
            slots.push_back(std::move(s));
        }
    }
};
struct Device {
    Ov<ov_core_t,ov_core_free> core;
    std::string name;
    const bool cpu=cpuDevice();
    Device() {
        check(ov_core_create(&core.p));
        char* value=nullptr;
        check(ov_core_get_property(core.p,cpu?"CPU":"GPU","FULL_DEVICE_NAME",&value));
        name=value;
        ov_free(value);
        if (!cpu && name.find("B390")==std::string::npos) throw std::runtime_error("Arc B390 required for GPU mode");
    }
};
// Fixed legal, alternating positions shared by both backend benchmarks.
inline Features benchmarkPosition(int i) {
    constexpr int moves[]={112,113,97,127,81,111,129,99,98,80,114,96};
    Features f;
    f.ply=6+i%7; f.rule=1+(i/7)%2;
    for(int j=0;j<f.ply;j++) f.cells[moves[j]]=uint8_t(1+j%2);
    f.last=moves[f.ply-1];
    return f;
}
} // namespace omega
