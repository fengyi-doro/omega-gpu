// SPDX-License-Identifier: GPL-3.0-or-later
#include "shield.h"
#include "research/omega_shield_prior.hpp"
#define NOMINMAX
#include <windows.h>
#include <processsnapshot.h>
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <thread>
namespace omega {
using Time=std::chrono::steady_clock;
namespace {
struct Handle {
    HANDLE h=nullptr;
    void close(){ if(h && h!=INVALID_HANDLE_VALUE) CloseHandle(h); h=nullptr; }
    ~Handle(){close();}
};
void require(BOOL ok,const char* what) {
    if(!ok) throw std::runtime_error(std::string(what)+" Win32 "+std::to_string(GetLastError()));
}
int coordinate(std::string_view s) {
    int x=-1,y=-1;
    auto a=std::from_chars(s.data(),s.data()+s.size(),x);
    if(a.ec!=std::errc{} || a.ptr==s.data()+s.size() || *a.ptr!=',') return -1;
    auto b=std::from_chars(a.ptr+1,s.data()+s.size(),y);
    if(b.ec!=std::errc{} || x<0 || x>14 || y<0 || y>14) return -1;
    return x+15*y;
}
int pickCore() {
    ULONG bytes=0;
    GetSystemCpuSetInformation(nullptr,0,&bytes,nullptr,0);
    std::vector<uint8_t> buf(bytes);
    if(!bytes || !GetSystemCpuSetInformation((PSYSTEM_CPU_SET_INFORMATION)buf.data(),bytes,&bytes,nullptr,0)) return 0;
    int efficiency=-1, chosen=0;
    for(size_t i=0;i<bytes;) {
        auto info=(PSYSTEM_CPU_SET_INFORMATION)(buf.data()+i);
        if(!info->Size) break;
        if(info->Type==CpuSetInformation && info->CpuSet.Group==0 && info->CpuSet.EfficiencyClass>=efficiency) {
            efficiency=info->CpuSet.EfficiencyClass;
            chosen=info->CpuSet.LogicalProcessorIndex;
        }
        i+=info->Size;
    }
    return chosen;
}
std::wstring quote(const std::filesystem::path& path){return L"\""+path.wstring()+L"\"";}
}
struct Shield::Impl {
    Handle input,output,process,job;
    std::string partial;
    Advice latest,detail,reported,shallow;
    std::vector<Advice> scores;
    std::vector<int> requested,board;
    int selectedCore, threadCount, rule=-1;
    bool active=false,acked=false,started=false,settled=false,hashFence=false,positionKnown=false,stopRequested=false;
    bool checking=false,restricted=false;
    bool deferred=false;
    std::vector<HANDLE> pausedThreads;
    std::filesystem::path directory;
    int pvIndex=0;
    Time::time_point retry{};
    std::ofstream trace;
    bool f50Order;
    explicit Impl(int core,int threads,bool order):selectedCore(core<0?pickCore():core),threadCount(threads),f50Order(order){
        if(const char* file=std::getenv("OMEGA_CPU_TRACE")) trace.open(file,std::ios::app);
    }
    void record(const char* dir,std::string_view msg){
        if(trace.is_open())trace<<Time::now().time_since_epoch().count()<<' '<<dir<<' '<<msg<<std::endl;
    }
    void shut() {
        if(process.h && WaitForSingleObject(process.h,0)==WAIT_TIMEOUT) TerminateProcess(process.h,0);
        for(HANDLE thread:pausedThreads)CloseHandle(thread);
        pausedThreads.clear();deferred=false;
        job.close(); process.close(); output.close(); input.close(); active=false; started=false;
    }
    ~Impl(){shut();}
    void boot(const std::filesystem::path& home) {
        directory=home;
        auto root=home.parent_path();
        auto exe=root/(f50Order?"v4_shield_f50.exe":"pbrain-rapfi-plus-v4.exe");
        if(std::filesystem::exists(home/"cpu"/exe.filename()))exe=home/"cpu"/exe.filename();
        if(const char* path=std::getenv("OMEGA_CPU")) exe=std::filesystem::absolute(path);
        root=exe.parent_path();
        SECURITY_ATTRIBUTES sa{sizeof(sa),nullptr,TRUE};
        Handle read,write,thread;
        require(CreatePipe(&read.h,&input.h,&sa,65536),"stdin pipe");
        require(CreatePipe(&output.h,&write.h,&sa,65536),"stdout pipe");
        require(SetHandleInformation(input.h,HANDLE_FLAG_INHERIT,0),"stdin access");
        require(SetHandleInformation(output.h,HANDLE_FLAG_INHERIT,0),"stdout access");
        STARTUPINFOW si{sizeof(si)};
        si.dwFlags=STARTF_USESTDHANDLES; si.hStdInput=read.h; si.hStdOutput=write.h; si.hStdError=write.h;
        PROCESS_INFORMATION pi{};
        std::wstring command=quote(exe)+L" --config "+quote(root/"config.toml");
        require(CreateProcessW(exe.c_str(),command.data(),nullptr,nullptr,TRUE,CREATE_NO_WINDOW|CREATE_SUSPENDED,
                               nullptr,root.c_str(),&si,&pi),"start Rapfi v4");
        process.h=pi.hProcess; thread.h=pi.hThread;
        job.h=CreateJobObjectW(nullptr,nullptr);
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
        limits.BasicLimitInformation.LimitFlags=JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        require(job.h && SetInformationJobObject(job.h,JobObjectExtendedLimitInformation,&limits,sizeof(limits)) &&
                AssignProcessToJobObject(job.h,process.h),"shield lifetime");
        DWORD_PTR actual=0,system=0,parentMask=0;
        require(GetProcessAffinityMask(GetCurrentProcess(),&parentMask,&system),"engine affinity");
        const bool offline=selectedCore==12 && threadCount==1;
        if(!offline && (threadCount!=8 || selectedCore!=0))throw std::runtime_error("unsupported shield placement");
        require(parentMask==(offline?0x3000:0xf00),"verify controller placement");
        const DWORD_PTR mask=offline?0x3000:0xff;
        require(SetProcessAffinityMask(process.h,mask),"shield affinity");
        if(offline)require(SetPriorityClass(process.h,IDLE_PRIORITY_CLASS),"shield idle priority");
        require(GetProcessAffinityMask(process.h,&actual,&system) && actual==mask,"verify shield affinity");
        require(ResumeThread(thread.h)!=DWORD(-1),"resume shield");
        read.close(); write.close();
        sync("START 15\nINFO thread_num "+std::to_string(threadCount)+"\nINFO hash_size 8192\nINFO pondering 0\nINFO max_node 0\nINFO show_detail 2\n");
        started=true;
    }
    void send(const std::string& cmd) {
        DWORD written;
        record(">",cmd);
        require(input.h && WriteFile(input.h,cmd.data(),DWORD(cmd.size()),&written,nullptr) && written==cmd.size(),"write shield");
    }
    static void parseScore(std::string_view s,Advice& a) {
        if(s.size()>2 && (s[0]=='+' || s[0]=='-') && s[1]=='M') {
            a.hasScore=true; a.mate=s[0]=='+'?1:-1; a.score=a.mate*30000;
        } else {
            if(s.starts_with('+'))s.remove_prefix(1);
            int score=0; auto r=std::from_chars(s.data(),s.data()+s.size(),score);
            if(r.ec==std::errc{}) {a.hasScore=true;a.mate=0;a.score=score;}
        }
    }
    void line(const std::string& s) {
        record("<",s);
        if(hashFence?s.starts_with("MESSAGE Transposition table full:"):s.find("author=")!=std::string::npos) acked=true;
        if(s.starts_with("ERROR")) throw std::runtime_error("Rapfi v4: "+s);
        if(!active) return;
        if(s.starts_with("INFO PV ") && s!="INFO PV DONE"){detail={};pvIndex=std::atoi(s.c_str()+8);}
        else if(s.starts_with("INFO EVAL ")) parseScore(std::string_view(s).substr(10),detail);
        else if(s.starts_with("INFO DEPTH ")) detail.depth=std::atoi(s.c_str()+11);
        else if(s.starts_with("INFO BESTLINE ")) {
            auto rest=std::string_view(s).substr(14);detail.pvLength=0;
            while(!rest.empty() && detail.pvLength<int(detail.pv.size())) {
                auto end=rest.find(' ');int move=coordinate(rest.substr(0,end));
                if(move<0)break;
                detail.pv[detail.pvLength++]=move;
                if(end==std::string_view::npos)break;
                rest.remove_prefix(end+1);
            }
            detail.move=detail.pvLength?detail.pv[0]:-1;
        }
        else if(s=="INFO PV DONE" && detail.move>=0 && detail.hasScore) {
            if(pvIndex==0){
                latest=detail;
                if(detail.depth==6 && shallow.move<0)shallow=detail;
            }
            if(restricted){
                auto it=std::find_if(scores.begin(),scores.end(),[&](const Advice& a){return a.move==detail.move;});
                if(it!=scores.end())*it=detail;else scores.push_back(detail);
            }
        }
        else if(s.starts_with("MESSAGE Speed ")) {
            auto eval=s.find(" | Eval "),depth=s.find(" | Depth ");
            if(eval!=std::string::npos) parseScore(std::string_view(s).substr(eval+8),reported);
            if(depth!=std::string::npos) reported.depth=std::atoi(s.c_str()+depth+9);
        }
        else if(int move=coordinate(s); move>=0) {
            auto it=std::find_if(scores.begin(),scores.end(),[&](const Advice& a){return a.move==move;});
            if(it!=scores.end())latest=*it;
            else if(detail.hasScore && detail.move==move)latest=detail;
            if(move!=latest.move && !reported.hasScore)latest={};
            if(reported.hasScore){
                latest.score=reported.score;latest.mate=reported.mate;latest.depth=reported.depth;latest.hasScore=true;
            }
            if(!latest.pvLength || move!=latest.pv[0]){latest.pv[0]=move;latest.pvLength=1;}
            latest.move=move; latest.complete=true; active=false;
            board=requested;board.push_back(move);positionKnown=true;
        }
    }
    void drain() {
        for(;;) {
            DWORD avail=0; require(PeekNamedPipe(output.h,nullptr,0,nullptr,&avail,nullptr),"read shield");
            if(!avail) break;
            std::array<char,8192> buf{};
            DWORD n;require(ReadFile(output.h,buf.data(),std::min<DWORD>(avail,buf.size()),&n,nullptr),"shield output");
            partial.append(buf.data(),n);
            size_t i=0,j;
            while((j=partial.find('\n',i))!=std::string::npos) {
                auto end=j; if(end>i && partial[end-1]=='\r') end--;
                line(partial.substr(i,end-i)); i=j+1;
            }
            partial.erase(0,i);
        }
    }
    bool idle(bool acceptCoordinate=false) {
        if(settled)return true;
        if(!checking){hashFence=!hashFence;acked=false;checking=true;retry=Time::now();}
        drain();
        if(acked){settled=true;checking=false;return true;}
        // The coordinate is sufficient to end this turn. Rapfi clears its
        // thinking flag just after it writes the coordinate. Require an actual
        // idle acknowledgement before sending the following board or search.
        if(acceptCoordinate && !active && latest.complete)return true;
        if(Time::now()>=retry){
            send(hashFence?"YXSHOWHASHUSAGE\n":"ABOUT\n");retry=Time::now()+std::chrono::milliseconds(4);
        }
        return false;
    }
    void pauseLateSearch() {
        if(!pausedThreads.empty())return;
        HPSS snapshot=nullptr;HPSSWALK marker=nullptr;
        DWORD status=PssCaptureSnapshot(process.h,PSS_CAPTURE_THREADS,0,&snapshot);
        if(status==ERROR_SUCCESS)status=PssWalkMarkerCreate(nullptr,&marker);
        PSS_THREAD_ENTRY entry{};
        while(status==ERROR_SUCCESS){
            status=PssWalkSnapshot(snapshot,PSS_WALK_THREADS,marker,&entry,sizeof(entry));
            if(status!=ERROR_SUCCESS)break;
            if(entry.Flags&PSS_THREAD_FLAGS_TERMINATED)continue;
            HANDLE thread=OpenThread(THREAD_SUSPEND_RESUME,FALSE,entry.ThreadId);
            if(!thread && GetLastError()==ERROR_INVALID_PARAMETER)continue;
            if(!thread){status=GetLastError();break;}
            if(SuspendThread(thread)==DWORD(-1)){status=GetLastError();CloseHandle(thread);break;}
            pausedThreads.push_back(thread);
        }
        if(marker)PssWalkMarkerFree(marker);
        if(snapshot)PssFreeSnapshot(GetCurrentProcess(),snapshot);
        if(status!=ERROR_NO_MORE_ITEMS || pausedThreads.empty()){shut();return;}
        deferred=true;
    }
    bool finishDeferred() {
        if(!deferred)return true;
        for(HANDLE thread:pausedThreads){
            if(ResumeThread(thread)==DWORD(-1)){shut();return false;}
        }
        for(HANDLE thread:pausedThreads)CloseHandle(thread);
        pausedThreads.clear();
        if(!idle())return false;
        active=false;deferred=false;return true;
    }
    void sync(std::string command) {
        hashFence=false;acked=false;settled=false;checking=false;
        send(command+"ABOUT\n");
        auto deadline=Time::now()+std::chrono::seconds(20);
        while(!acked) {
            drain();
            if(Time::now()>=deadline) throw std::runtime_error("Rapfi initialization timeout");
            if(!acked)std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        settled=true;
    }
};
Shield::Shield(const std::filesystem::path& home,int core,int threads,bool order):p(std::make_unique<Impl>(core,threads,order)) {p->boot(home);}
Shield::~Shield()=default;
bool Shield::available() const{return p->started;}
bool Shield::deferred() const{return p->deferred;}
bool Shield::recovering() const{return p->deferred && p->pausedThreads.empty();}
int Shield::core() const{return p->selectedCore;}
void Shield::reset(int rule) {
    if(!available()) return;
    if(p->deferred){
        auto limit=Time::now()+std::chrono::seconds(1);
        while(p->started && !p->finishDeferred() && Time::now()<limit)Sleep(1);
        if(!p->started || p->deferred){
            auto folder=p->directory;int core=p->selectedCore,threads=p->threadCount;p->shut();
            bool order=p->f50Order;p=std::make_unique<Impl>(core,threads,order);p->boot(folder);
        }
    }
    std::string cmd="STOP\nINFO rule "+std::to_string(rule==2?4:rule)+"\nRESTART\n";
    if(rule!=p->rule) {
        cmd+="YXBOARD\n7,7,2\n8,7,1\n10,6,2\n6,8,1\n8,6,2\nDONE\nTRACESEARCH\nRESTART\n";
        p->rule=rule;
    }
    p->sync(cmd+"YXBLOCKRESET\nYXHASHCLEAR\n");
    p->positionKnown=false;p->restricted=false;
}
bool Shield::start(const std::vector<int>& hist,int ms,const std::vector<int>& choices,bool singlePv,
                   const std::array<float,225>* prior) {
    if(!available() || !p->finishDeferred() || p->active || !p->idle())return false;
    p->latest={};p->detail={};p->reported={};p->shallow={};p->scores.clear();p->pvIndex=0;
    std::ostringstream cmd;
    cmd<<"INFO timeout_match 0\nINFO timeout_turn "<<std::max(35,ms+25)<<'\n';
    if(p->restricted)cmd<<"YXBLOCKRESET\n";
    p->restricted=!choices.empty();
    bool same=p->positionKnown && p->board==hist;
    bool turn=!p->restricted && p->positionKnown && hist.size()==p->board.size()+1 &&
              std::equal(p->board.begin(),p->board.end(),hist.begin());
    bool undo=p->positionKnown && hist.size()+1==p->board.size() &&
              std::equal(hist.begin(),hist.end(),p->board.begin());
    if(undo)cmd<<"TAKEBACK "<<p->board.back()%15<<','<<p->board.back()/15<<'\n';
    else if(!same && !turn){
        cmd<<"YXBOARD\n";
        for(size_t i=0;i<hist.size();i++) cmd<<hist[i]%15<<','<<hist[i]/15<<','<<(i%2==hist.size()%2?1:2)<<'\n';
        cmd<<"DONE\n";
    }
    if(p->restricted){
        std::array<bool,225> keep{};
        for(int m:hist)keep[m]=true;
        for(int m:choices)keep[m]=true;
        cmd<<"YXBLOCK\n";
        for(int m=0;m<225;m++)if(!keep[m])cmd<<m%15<<','<<m/15<<'\n';
        cmd<<"DONE\n";
    }
    if(prior && p->f50Order)f50::writeShieldPrior(cmd,p->rule,hist,*prior);
    if(turn)cmd<<"TURN "<<hist.back()%15<<','<<hist.back()/15<<'\n';
    else cmd<<"YXNBEST "<<(singlePv?1:std::max<size_t>(choices.size(),1))<<'\n';
    p->requested=hist;p->active=true;p->settled=false;p->checking=false;p->positionKnown=false;p->stopRequested=false;p->send(cmd.str());return true;
}
Advice Shield::poll(){if(available()) p->drain(); return p->latest;}
Advice Shield::openingPrior() const{return p->shallow;}
const std::vector<Advice>& Shield::alternatives() const{return p->scores;}
void Shield::requestStop(){
    if(available() && p->active && !p->stopRequested){p->send("STOP\n");p->stopRequested=true;}
}
Advice Shield::stop(Time::time_point deadline) {
    if(available() && !p->settled) {
        requestStop();
        while(!p->idle(true)){
            if(Time::now()>=deadline){p->pauseLateSearch();return p->latest;}
            SwitchToThread();
        }
        p->active=false;p->deferred=false;
    }
    return p->latest;
}
}
