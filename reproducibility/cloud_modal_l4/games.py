"""One externally adjudicated game per L4 container input."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import selectors
import signal
import subprocess
import sys
import tempfile
import time

import psutil
from experiment import conditions, protocol_id

LETTERS="ABCDEFGHJKLMNOP"
COORD=re.compile(r"(-?\d+),(-?\d+)$")


def gtp_point(p):
    return LETTERS[p%15]+str(15-p//15)


def undo_gtp(value):
    m=re.fullmatch(r"([A-HJ-P])([1-9]|1[0-5])",value.upper())
    if not m: return -1
    return LETTERS.index(m[1])+15*(15-int(m[2]))


def diagram(moves):
    return "\n".join(["YXBOARD",*[f"{p%15},{p//15},{1 if i%2==len(moves)%2 else 2}" for i,p in enumerate(moves)],"DONE"])


class Pipe:
    def __init__(self,argv,home,env):
        self.proc=subprocess.Popen(list(map(str,argv)),cwd=home,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT,bufsize=0,start_new_session=True)
        self.selector=selectors.DefaultSelector()
        self.selector.register(self.proc.stdout,selectors.EVENT_READ)
        self.buffer=b""
        self.identifier=0
        self.recent=[]

    def close(self):
        try:
            os.killpg(self.proc.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.proc.wait(timeout=3)
        self.proc.stdin.close();self.proc.stdout.close();self.selector.close()

    def send(self,command):
        data=(command+"\n").encode("ascii")
        start=time.monotonic_ns()
        self.proc.stdin.write(data)
        return start

    def collect(self,start,limit,done):
        lines=[]
        while True:
            while b"\n" in self.buffer:
                line,self.buffer=self.buffer.split(b"\n",1)
                value=line.decode(errors="replace").rstrip("\r")
                now=time.monotonic_ns()
                self.recent=(self.recent+[value])[-15:]
                if value.startswith(("ERROR","?")):raise RuntimeError("Engine error: "+str(self.recent))
                lines.append(value)
                if done(value):return lines,now-start
            left=(start+limit-time.monotonic_ns())/1e9
            if left<=0 or not self.selector.select(left):raise TimeoutError(str(self.recent))
            raw=os.read(self.proc.stdout.fileno(),65536)
            if not raw:raise RuntimeError("Engine exited: "+str(self.recent))
            self.buffer+=raw

    def omega(self,cmd):
        start=self.send(cmd+"\nABOUT")
        return self.collect(start,45_000_000_000,lambda line:"author=" in line)[0]

    def request_gtp(self,commands):
        lines=[]
        for c in commands:
            self.identifier+=1
            lines.append(f"{self.identifier} {c}")
        identifier=self.identifier
        return self.send("\n".join(lines)),lambda line:re.match(r"^="+str(identifier)+r"(?:\s|$)",line)

    def gtp(self,*cmd):
        start,done=self.request_gtp(cmd)
        return self.collect(start,50_000_000_000,done)[0]


def psq(game):
    times=[0]*game["opening_plies"]+[t["wall_ns"]//1_000_000 for t in game["turns"] if t.get("placed")]
    return "\n".join(["Piskvorky 15x15, 0:0, 0",
                      *[f"{p%15+1},{p//15+1},{ms}" for p,ms in zip(game["moves"],times,strict=True)],
                      game["black"]+" - "+game["white"],f"{game['winner'] or 'draw'} ({game['reason']})"])+"\n"


def play(cache,assets,detail,progress=None):
    import onnxruntime
    sys.path.insert(0,str(cache/"scripts"))
    from arena import adjudicate
    from rules import BITS,bits,forbidden,valid_history
    row,arm,leg=detail["opening"],detail["arm"],detail["leg"]
    gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,driver_version,memory.total","--format=csv,noheader"],text=True).strip()
    if "NVIDIA L4," not in gpu or "\n" in gpu:raise RuntimeError(gpu)
    hist=row["moves"].copy();rule=row["rule"];n=len(hist)
    if not valid_history(hist,rule):raise ValueError("Invalid book opening")
    policy=conditions(arm)
    omega_clock=policy["omega_clock"]
    kata_clock=policy["kata_clock"]
    initial,increment=policy["initial_ns"],policy["increment_ns"]
    names=["omega","kata"] if leg==0 else ["kata","omega"]
    banks=[initial,initial]
    capi=Path(onnxruntime.__file__).parent/"capi"
    soname=capi/"libonnxruntime.so.1"
    if not soname.exists():
        soname.symlink_to(next(capi.glob("libonnxruntime.so.1.*")))
    env=dict(os.environ,LD_LIBRARY_PATH=str(capi)+":"+os.environ.get("LD_LIBRARY_PATH",""),
             KATAGOMO_CUDA_GRAPH=str(cache/"play/kata-cuda-fp16.onnx"))
    env.pop("OMEGA_MAX_ROOT_VISITS",None)
    if policy["omega_total_cap"] is not None:
        env["OMEGA_MAX_ROOT_VISITS"]=str(policy["omega_total_cap"])
    settings=dict(rules='{"basicrule":"'+("STANDARD" if rule==1 else "RENJU")+'"}',numSearchThreads=policy["kata_threads"],
                  nnMaxBatchSize=8,maxVisits=policy["kata_visits"],rootNumSymmetriesToSample=policy["root_symmetries"],
                  nnCacheSizePowerOfTwo=18,ogsChatToStderr="true",lagBuffer=policy["lag_buffer_s"])
    cfg=(cache/"gpu_hybrid/upstream/arc.cfg").read_text()
    for k,v in settings.items():
        pat=r"(?m)^"+k+r"\s*=.*$"
        if re.search(pat,cfg):cfg=re.sub(pat,k+" = "+str(v),cfg)
        else:cfg+="\n"+k+" = "+str(v)+"\n"
    turns=[];stones=list(bits(hist));winner=reason=None
    proof=json.loads((cache/"freeze.json").read_bytes())
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        conf=Path(tmp)/"katagomo.cfg";conf.write_text(cfg)
        folder=cache/"play"
        omega=Pipe([folder/"omega-cuda"],folder,env);stack.callback(omega.close)
        omega.omega(f"INFO rule {1 if rule==1 else 4}\nSTART 15")
        profile=next(json.loads(s.split("APEX_SETTINGS ",1)[1]) for s in omega.omega("YXAPEXPROFILE") if "APEX_SETTINGS " in s)
        if not profile["packaged"] or any(profile["values"].get(k)!=float(v) for k,v in proof["profile"].items()):
            raise RuntimeError("Frozen playing profile mismatch")
        shields=[p for p in psutil.Process(omega.proc.pid).children() if Path(p.exe()).name=="pbrain-rapfi-plus-v4"]
        if len(shields)!=1 or shields[0].num_threads()<8:raise RuntimeError("8-worker Rapfi child missing")
        shield_threads=shields[0].num_threads()
        warm=[0,224,14,210,112]
        omega.omega("INFO timeout_turn 160\n"+diagram(warm))
        warm_start=omega.send("YXNBEST 1")
        omega.collect(warm_start,10_000_000_000,COORD.fullmatch)
        omega.omega("RESTART\nYXHASHCLEAR")
        omega_tc=(f"INFO timeout_match {initial//1_000_000}\nINFO timeout_turn 0\nINFO time_increment {increment//1_000_000}"
                  if omega_clock else "INFO timeout_match 0\nINFO timeout_turn 15000\nINFO time_increment 0")
        omega.omega(omega_tc+"\n"+diagram(hist))
        kata=Pipe([folder/"katagomo-cuda","gtp","-model",Path("/vol")/assets["original.onnx"]["key"],"-config",conf],tmp,env)
        stack.callback(kata.close)
        startup=kata.gtp("boardsize 15","kata-get-rules")
        actual_threads=[int(m[1]) for line in startup if (m:=re.search(r"Using (\d+) CPU thread\(s\) for search",line))]
        if actual_threads!=[settings["numSearchThreads"]]:raise RuntimeError(f"Kata search thread count {actual_threads}")
        rule_reply=startup[-1]
        if ("standard" if rule==1 else "renju") not in rule_reply.lower():raise RuntimeError(rule_reply)
        kata.gtp("kata-set-param maxVisits 24",*["play "+"BW"[i%2]+" "+gtp_point(p) for i,p in enumerate(warm)],
                 "genmove W","clear_board","clear_cache","kata-set-param maxVisits "+str(settings["maxVisits"]))
        kata_tc=f"kata-time_settings fischer {initial/1e9:g} {increment/1e9:g}" if kata_clock else "kata-time_settings none"
        kata.gtp(kata_tc,*["play "+"BW"[i%2]+" "+gtp_point(p) for i,p in enumerate(hist)])
        started=time.time()
        audit=dict(omega=profile,kata=cfg,gtp_rules=rule_reply,kata_threads=actual_threads[0],shield_pid=shields[0].pid,shield_threads=shield_threads,
                   cuda_graphs=json.loads((cache/"build.json").read_bytes())["sha256"],
                   conditions=policy,protocol_id=protocol_id(arm),omega_tc=omega_tc,kata_tc=kata_tc,
                   omega_max_root_visits_env=env.get("OMEGA_MAX_ROOT_VISITS"))
        if progress is not None:
            progress.update(arm=arm,opening=row["id"],leg=leg,mother=row["mother"],rule=rule,opening_plies=n,
                            black=names[0],white=names[1],moves=hist,turns=turns,started=started,device=gpu,audit=audit)
        while reason is None:
            side=len(hist)%2
            name=names[side]
            live=omega_clock if name=="omega" else kata_clock
            limit=banks[side] if live else (90_000_000_000 if name=="omega" else policy["kata_watchdog_ns"])
            meta={}
            if name=="omega":
                cmd="YXNBEST 1" if len(hist)==n else f"TURN {hist[-1]%15},{hist[-1]//15}"
                if live:cmd=f"INFO time_left {banks[side]//1_000_000}\n"+cmd
                start=omega.send(cmd);engine=omega;done=COORD.fullmatch
            else:
                cmd=[]
                if len(hist)>n:cmd.append("play "+"BW"[1-side]+" "+gtp_point(hist[-1]))
                if live:cmd.append(f"time_left {'BW'[side]} {banks[side]/1e9:.9f} 0")
                cmd.append("genmove "+"BW"[side])
                start,done=kata.request_gtp(cmd);engine=kata
            t=dict(ply=len(hist)+1,color=side,engine=name,command=cmd,sent_ns=start,limit_ns=limit,placed=False)
            if live:t["before_ns"]=banks[side]
            turns.append(t)
            try:
                lines,ns=engine.collect(start,limit,done)
            except TimeoutError:
                if not live:raise RuntimeError(f"{name} watchdog expired on ply {t['ply']}")
                ns=time.monotonic_ns()-start
                t.update(wall_ns=ns,received_ns=None,after_ns=0)
                winner,reason=names[1-side],"time"
                break
            t.update(wall_ns=ns,received_ns=start+ns,response=lines[-1])
            if live and ns>limit:
                t["after_ns"]=0;winner,reason=names[1-side],"time";break
            if name=="omega":
                x,y=map(int,lines[-1].split(","))
                p=x+y*15 if 0<=x<15 and 0<=y<15 else -1
                meta=next(json.loads(s[14:]) for s in lines if s.startswith("MESSAGE OMEGA "))
                if p!=meta["move"]:raise RuntimeError("Omega protocol mismatch")
                cap=policy["omega_total_cap"]
                if cap is not None and meta["visits"]+meta["reused"]>cap:raise RuntimeError("Omega exceeded the ablation cap")
            else:
                p=undo_gtp(lines[-1].split(" ",1)[1])
                counts=[int(m[1]) for line in lines if (m:=re.search(r"CHAT:Visits (\d+)",line))]
                meta=dict(root_visits=counts[-1] if counts else None)
                chat=next((s for s in reversed(lines) if "CHAT:Visits" in s),None)
                if chat:meta["gtp_chat"]=chat
                if not live and meta["root_visits"]!=1800:raise ValueError(f"Kata root visits {counts} on ply {len(hist)+1}: {lines[-8:]}")
            t.update(move=p,search=meta)
            if len(turns)<=2 or len(turns)%20==0:
                print(arm,row["id"],leg,"ply",t["ply"],name,"ms",round(ns/1e6),"root",
                      meta.get("root_visits",meta.get("visits",0)+meta.get("reused",0)),flush=True)
            if live:
                banks[side]+=increment-ns;t["after_ns"]=banks[side]
            if not 0<=p<225 or (stones[0]|stones[1])&BITS[p]:
                winner,reason=names[1-side],"illegal_coordinate";break
            reason=adjudicate(stones,p,side,rule)
            hist.append(p);stones[side]|=BITS[p];t["placed"]=True
            if reason:winner=names[1-side] if reason.startswith("forbidden") else name
            elif len(hist)==225:reason="full_board"
            elif rule==2 and side==1 and not any(not forbidden(stones[0],stones[1],m,2,0) for m in range(225)
                                                  if not (stones[0]|stones[1])&BITS[m]):
                winner,reason=names[1],"no_legal_black"
            if detail.get("smoke") and len(turns)>=2:
                if reason or not all(t.get("placed") for t in turns):raise ValueError("Protocol smoke failed")
                reason="protocol_smoke"
    game=dict(arm=arm,opening=row["id"],mother=row["mother"],rule=rule,leg=leg,opening_plies=n,
              black=names[0],white=names[1],initial_ns=initial if omega_clock else None,increment_ns=increment if omega_clock else None,
              moves=hist,turns=turns,winner=winner,reason=reason,audit=audit,device=gpu,
              started=started,ended=time.time(),task=os.getenv("MODAL_TASK_ID"))
    return dict(game=game,psq=psq(game))
