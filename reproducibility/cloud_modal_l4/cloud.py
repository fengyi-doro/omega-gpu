"""Ephemeral, budgeted Modal entry points. Invoke the Windows client with run.ps1."""
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
import traceback

import modal

HERE = Path(__file__).resolve().parent
RESULTS = HERE/"results"
app = modal.App("omega-katagomo-l4-reuse-fischer")
volume = modal.Volume.from_name("omega-gomoku-b24-l4-v1")
image = (modal.Image.from_registry("nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04", add_python="3.11")
         .apt_install("g++","cmake","ninja-build","zlib1g-dev","libzip-dev","curl","ca-certificates")
         .pip_install("numpy==1.26.4","onnx==1.18.0","onnxruntime-gpu==1.24.4","psutil==6.1.1")
         .add_local_dir(Path(tempfile.gettempdir())/"rapfi-hybrid-deps-v1/ort-include",remote_path="/opt/ort-include",
                        ignore=["*.lib","DirectML.h","*dml_provider*"])
         .add_local_dir(HERE, remote_path="/job", ignore=["results", "results/**", "paper_figures", "paper_figures/**", "__pycache__", "**/*.pyc", "*.md","*.ps1","*.log"]))
common = dict(image=image, volumes={"/vol":volume}, retries=0, min_containers=0, buffer_containers=0,
              scaledown_window=2, cpu=(8,8), memory=(16384,16384))
CPU_RATE = (8*.04730 + 16*.00800) / 3600
GPU_RATE = CPU_RATE + .80000 / 3600
ROUND = "full_reuse_fischer"
ROUND_CAP_USD = 14.0
GAME_LIMIT_S = {"B_fixed": 2200, "A_fair": 200}
GAME_WORKERS = 4
STARTUP_ALLOWANCE_S = 135


def dump(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    temp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def build_key(manifest):
    h=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode())
    for name in ("build_linux.py","shield_io.hpp","cuda_slots.hpp"):
        h.update((HERE/name).read_bytes())
    h.update(b"ORT-1.24.4-api24-cuda12.6.3-cudnn-ubuntu22.04")
    return h.hexdigest()


def perform(stage, key, assets, detail=None):
    sys.path.insert(0,"/job")
    start=time.time()
    cache=Path("/vol")/"builds"/key
    progress={}
    try:
        if stage=="build":
            from build_linux import build
            data=read(cache/"build.json") if (cache/"build.json").exists() else build(cache,assets)
            volume.commit()
        elif stage=="single":
            from singleton import probe
            data=probe(cache,assets)
            dump(cache/"singleton/probe.json",data)
            volume.commit()
        elif stage=="gate":
            from gate import evaluate
            raw=cache/"numeric.json"
            data=read(raw) if raw.exists() else evaluate(cache,assets)
            if not raw.exists():
                dump(raw,data)
                volume.commit()
            if data["passed"]:
                from games import play
                matches=read(cache/"book.json")
                data["protocol"]={}
                for arm,rule in (("A",1),("B",2)):
                    row=next(r for r in matches if r["rule"]==rule)
                    smoke=play(cache,assets,dict(arm=arm,leg=0,opening=row,smoke=True))["game"]
                    data["protocol"][arm]=dict(plies=[dict(engine=t["engine"],wall_ns=t["wall_ns"],search=t["search"]) for t in smoke["turns"]],
                                               shield_threads=smoke["audit"]["shield_threads"],rule=rule,device=smoke["device"])
            dump(cache/"gate.json",data)
            volume.commit()
        else:
            from games import play
            proof=read(cache/"gate.json")
            if not proof.get("passed"):raise RuntimeError("B24 CUDA precision gate is closed")
            from experiment import protocol_id
            if detail["protocol_id"]!=protocol_id(detail["arm"]):raise RuntimeError("Playing protocol differs")
            dest=cache/"games"/detail["arm"]/detail["protocol_id"]/(detail["opening"]["id"]+"-"+str(detail["leg"])+".json")
            volume.reload()
            if dest.exists():
                data=read(dest)
            else:
                data=play(cache,assets,detail,progress)
                dump(dest,data)
                volume.commit()
        return dict(ok=True,data=data,started=start,ended=time.time(),task=os.getenv("MODAL_TASK_ID"))
    except Exception:
        result=dict(ok=False,error=traceback.format_exc(),started=start,ended=time.time(),task=os.getenv("MODAL_TASK_ID"))
        if progress:
            result["partial"]=progress
            dump(cache/"partial"/detail["arm"]/(progress["opening"]+"-"+str(progress["leg"])+"-"+str(int(start))+".json"),result)
            volume.commit()
        return result


@app.function(**common,timeout=900,max_containers=1)
def compile_cpu(key,assets):
    return perform("build",key,assets)


@app.function(**common,gpu="L4",timeout=900,max_containers=1)
def validate_l4(key,assets):
    return bounded(170,"gate",key,assets)


@app.function(**dict(common,memory=(4096,16384)),gpu="L4",timeout=900,max_containers=1)
def singleton_l4(key,assets):
    return bounded(95,"single",key,assets)


@app.function(**dict(common,memory=(4096,16384)),gpu="L4",timeout=GAME_LIMIT_S["B_fixed"]+50,startup_timeout=75,
              max_containers=GAME_WORKERS,single_use_containers=True)
def game_l4(key,assets,detail):
    return bounded(detail["limit_s"],"game",key,assets,detail)


@app.function(**dict(common,memory=(4096,16384)),gpu="L4",timeout=GAME_LIMIT_S["A_fair"]+50,startup_timeout=75,
              max_containers=GAME_WORKERS,single_use_containers=True)
def fair_game_l4(key,assets,detail):
    return bounded(detail["limit_s"],"game",key,assets,detail)


def bounded(seconds,*args):
    def interrupt(*_):
        raise RuntimeError("Reserved container wall-time exhausted before a complete result")
    signal.signal(signal.SIGALRM,interrupt)
    signal.alarm(seconds)
    try:
        return perform(*args)
    finally:
        signal.alarm(0)


def initialize_budget():
    path=RESULTS/"budget.json"
    ledger=read(path)
    if "round" not in ledger:
        ledger["round"] = dict(id=ROUND, cap_usd=ROUND_CAP_USD, overhead_reserve_usd=0.35,
                               historical_call_count=len(ledger["calls"]), historical_cap_usd=ledger["cap_usd"])
        ledger["cap_usd"] += ledger["round"]["cap_usd"]
        dump(path,ledger)
    rnd = ledger["round"]
    if rnd["id"] != ROUND or rnd["cap_usd"] not in (6.0, 10.0, ROUND_CAP_USD):
        raise ValueError("Unexpected budget round")
    if rnd["cap_usd"] != ROUND_CAP_USD:
        ledger["cap_usd"] += ROUND_CAP_USD - rnd["cap_usd"]
        rnd["cap_usd"] = ROUND_CAP_USD
        dump(path,ledger)
    return ledger


def available():
    ledger=initialize_budget()
    rnd=ledger["round"]
    total=ledger["setup_and_transfer_reserve_usd"]+sum(r["reserved_usd"] for r in ledger["calls"])
    charged=sum(r["reserved_usd"] for r in ledger["calls"] if r.get("round")==ROUND)
    cycle = read(RESULTS/"billing_corrected.json")["workspace_cycle"]
    # Count all reservations on top of the workspace meter, including costs
    # already visible there. This is a conservative monthly credit check.
    return min(ledger["cap_usd"]-total, rnd["cap_usd"]-charged,
               30.0-float(cycle["metered_usd"])-charged)-rnd["overhead_reserve_usd"]


def cost_for(sec,rate):
    return (sec+STARTUP_ALLOWANCE_S)*rate


def reserve(stage, sec, rate, *, app_id=None):
    path=RESULTS/"budget.json"
    remaining=available()
    ledger=read(path)
    amount=cost_for(sec,rate)
    if amount>remaining:
        raise RuntimeError(f"Budget admission denied: available {remaining:.4f}, new {amount:.4f}")
    row=dict(stage=stage,app=app_id or app.app_id,round=ROUND,client_start=time.time(),rate=rate,limit_s=sec,reserved_usd=amount)
    ledger["calls"].append(row)
    dump(path,ledger)
    return len(ledger["calls"])-1


def settle(index,receipt):
    path=RESULTS/"budget.json"
    ledger=read(path)
    row=ledger["calls"][index]
    elapsed=receipt["ended"]-receipt["started"]
    row.update(seconds=elapsed,task=receipt.get("task"),client_end=time.time(),ok=receipt["ok"],
               reserved_usd=cost_for(elapsed,row["rate"]))
    dump(path,ledger)


@app.local_entrypoint()
def main(stage:str="build"):
    import psutil
    p=psutil.Process()
    if p.cpu_affinity()!=[15] or p.nice()!=psutil.IDLE_PRIORITY_CLASS:raise RuntimeError("Run with run.ps1")
    assets=read(RESULTS/"assets.json")
    key=build_key(assets)
    if stage in ("series","a","b","pilot-a","pilot-b"):
        from controller import run_track
        arms=["B_fixed","A_fair"] if stage=="series" else ["B_fixed" if stage.endswith("b") else "A_fair"]
        for arm in arms:
            fn = fair_game_l4 if arm == "A_fair" else game_l4
            run_track(key,assets,fn,reserve,settle,arm,pilot_only=stage.startswith("pilot-"))
        return
    stages=dict(build=(compile_cpu,900,CPU_RATE),gate=(validate_l4,170,GPU_RATE),single=(singleton_l4,95,GPU_RATE))
    if stage not in stages:raise ValueError("Unexpected stage")
    fn,limit,price=stages[stage]
    index=reserve(stage,limit,price)
    result=fn.remote(key,assets)
    settle(index,result)
    path=RESULTS/(stage+("-failed-"+str(index) if not result["ok"] else "")+".json")
    dump(path,dict(build_key=key,app=app.app_id,**result))
    if not result["ok"]:raise RuntimeError(result["error"])
    print(stage,"completed",path.name,flush=True)
