"""Independent local coordinate-rule and external-clock replay of cloud JSON and PSQ."""
import hashlib
import json
from pathlib import Path
import re
import sys
from experiment import SCHEMES,conditions,protocol_id

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RESULTS=HERE/"results"
sys.path.insert(0,str(ROOT/"scripts"))
from replay import cell,referee_fixtures,verdict


def get(p):
    return json.loads(p.read_bytes())


def require(ok,why):
    if not ok:raise ValueError(why)


def chosen():
    book=ROOT/"data/v3/balanced_official_100.json"
    cases=[]
    for rule in (1,2):
        seen=set()
        for r in get(book):
            if rule==r["rule"] and r["mother"] not in seen:
                seen.add(r["mother"]);cases.append(r)
                if len(seen)==4:break
    return cases,hashlib.sha256(book.read_bytes()).hexdigest()


def no_black_reply(grid):
    for y in range(15):
        for x in range(15):
            xy=(x,y)
            if xy in grid:continue
            grid[xy]=0
            terminal=verdict(grid,xy,0,2)
            del grid[xy]
            if terminal in (None,"five"):return False
    return True


def replay_game(path,base,key):
    g=get(path)
    arm,leg,rule=g["arm"],g["leg"],g["rule"]
    names=("omega","kata") if leg==0 else ("kata","omega")
    expected_dir={"A_raw_katatimeout":"A","B_ablated_totalcap300":"B"}.get(path.parent.name,path.parent.name)
    require(g["build_key"]==key and arm==expected_dir and (g["black"],g["white"])==names and
            path.stem==f'{base["id"]}-{leg}' and rule==base["rule"] and g["mother"]==base["mother"],"Fixture identity")
    require("NVIDIA L4," in g["device"] and g["audit"]["shield_threads"]>=8,"Device and shield evidence")
    release="40212d82b9bd278eeed474cad2c26424ec46ee3c9f0c0f9f3bad5f7ec7c0a3c2"
    frozen=get(ROOT/"omega_gpu/v4/versions"/release/"freeze.json")
    actual=g["audit"]["omega"]
    require(actual["packaged"] and all(actual["values"].get(k)==float(v) for k,v in frozen["profile"].items()),"Omega profile")
    cfg=dict(line.split("=",1) for line in g["audit"]["kata"].splitlines() if "=" in line and not line.startswith("#"))
    cfg={k.strip():v.strip() for k,v in cfg.items()}
    rules_word={1:"STANDARD",2:"RENJU"}[rule]
    require(json.loads(cfg["rules"])["basicrule"]==rules_word and
            json.loads(g["audit"]["gtp_rules"].split(" ",1)[1])["basicrule"]==rules_word,"Kata rules")
    policy=conditions(arm)
    require(cfg["rootNumSymmetriesToSample"]=="8" and cfg["ponderingEnabled"]=="false" and
            cfg["nnMaxBatchSize"]=="8" and int(cfg["numSearchThreads"])==g["audit"]["kata_threads"]==policy["kata_threads"] and
            int(cfg["maxVisits"])==policy["kata_visits"] and float(cfg["lagBuffer"])==policy["lag_buffer_s"],"Kata GPU configuration")
    if arm in SCHEMES:
        audit=g["audit"];init=policy["initial_ns"];inc=policy["increment_ns"]
        require(audit["conditions"]==policy and audit["protocol_id"]==protocol_id(arm) and
                audit["omega_max_root_visits_env"] is None,"Corrected playing protocol")
        require(audit["omega_tc"]==f"INFO timeout_match {init//1_000_000}\nINFO timeout_turn 0\nINFO time_increment {inc//1_000_000}" and
                audit["kata_tc"]==(f"kata-time_settings fischer {init/1e9:g} {inc/1e9:g}" if policy["kata_clock"] else "kata-time_settings none"),"Engine clock initialization")
    require(g["audit"]["cuda_graphs"]==get(RESULTS/"build.json")["data"]["sha256"],"Cloud playing artifacts")
    hist=base["moves"][:];grid={};timed=[0]*len(hist)
    code=lambda p:(p%15,p//15)
    require(g["opening_plies"]==len(hist) and g["moves"][:len(hist)]==hist,"Book prefix")
    for i,p in enumerate(hist):
        xy=code(p);require(cell(*xy)==xy and xy not in grid,"Opening coordinate")
        grid[xy]=i%2;require(verdict(grid,xy,i%2,rule) is None,"Terminal opening")
    banks=[policy["initial_ns"]]*2;inc=policy["increment_ns"]
    require((g["initial_ns"],g["increment_ns"])==((banks[0],inc) if policy["omega_clock"] else (None,None)),"Time control")
    prev=0;reason=winner=None
    for t in g["turns"]:
        side=len(hist)%2
        require(reason is None and t["ply"]==len(hist)+1 and t["color"]==side and t["engine"]==names[side],"Turn order")
        if arm in SCHEMES:
            first = len(hist) == g["opening_plies"]
            if t["engine"] == "omega":
                action = "YXNBEST 1" if first else f"TURN {hist[-1]%15},{hist[-1]//15}"
                command = [f"INFO time_left {banks[side]//1_000_000}", action]
                require(t["command"].splitlines() == command, "Omega board update and clock command")
            else:
                command = []
                if not first:
                    opp = hist[-1]
                    point = "ABCDEFGHJKLMNOP"[opp%15] + str(15-opp//15)
                    command.append(f"play {'BW'[1-side]} {point}")
                if policy["kata_clock"]:
                    command.append(f"time_left {'BW'[side]} {banks[side]/1e9:.9f} 0")
                command.append(f"genmove {'BW'[side]}")
                require(t["command"] == command, "Kata board update and clock command")
        ns=t["wall_ns"];start=t["sent_ns"];receipt=t["received_ns"]
        require(ns>0 and start>=prev and (receipt is None or receipt==start+ns),"Timestamp")
        prev=start+ns
        live=policy["omega_clock"] if t["engine"]=="omega" else policy["kata_clock"]
        if live:
            require(banks[side]==t["before_ns"]==t["limit_ns"],"Clock before move")
            if t["engine"]=="omega":
                require(t["command"].splitlines()[0]==f"INFO time_left {banks[side]//1_000_000}","Omega protocol clock")
            else:
                clockline=next(l for l in t["command"] if l.startswith("time_left ")).split()
                require(clockline[1]=="BW"[side] and abs(round(float(clockline[2])*1e9)-banks[side])<=1,"GTP protocol clock")
            if receipt is None or ns>banks[side]:
                require(ns>=banks[side] and not t["placed"] and t["after_ns"]==0,"Time flag")
                reason,winner="time",names[1-side];continue
            banks[side]+=inc-ns
            require(banks[side]==t["after_ns"],"Fischer increment")
        else:
            require(receipt is not None and ns<=t["limit_ns"],"Infrastructure watchdog")
            require("before_ns" not in t and "after_ns" not in t,"Unexpected Fischer clock")
            if t["engine"]=="omega":require(0<=t["search"]["visits"]+t["search"]["reused"]<=300,"Archived Omega root visit cap")
            else:require(t["search"]["root_visits"]==1800 and t["limit_ns"]==policy["kata_watchdog_ns"],"Kata root visits / watchdog")
        p=t["move"]
        raw=t["response"]
        if t["engine"]=="omega":
            x,y=map(int,raw.split(","))
            received=15*y+x if cell(x,y) is not None else -1
            require(received==t["search"]["move"],"Omega search response")
        else:
            m=re.fullmatch(r"=\d+\s+([A-HJ-P])([1-9]|1[0-5])",raw.upper())
            received=("ABCDEFGHJKLMNOP".index(m[1])+15*(15-int(m[2]))) if m else -1
        require(p==received,"Native coordinate conversion")
        if not 0<=p<225 or code(p) in grid:
            require(not t["placed"],"Illegal move recorded as stone")
            reason,winner="illegal_coordinate",names[1-side];continue
        require(t["placed"],"Missing stone")
        xy=code(p);grid[xy]=side;hist.append(p);timed.append(ns//1_000_000)
        reason=verdict(grid,xy,side,rule)
        if reason:winner=names[1-side] if reason.startswith("forbidden") else names[side]
        elif len(hist)==225:reason="full_board"
        elif rule==2 and side==1 and no_black_reply(grid):reason,winner="no_legal_black",names[1]
    require(reason and (winner,reason,hist)==(g["winner"],g["reason"],g["moves"]),"Independent terminal verdict")
    psq=path.with_suffix(".psq")
    expected=["Piskvorky 15x15, 0:0, 0"]
    expected.extend(f"{p%15+1},{p//15+1},{ms}" for p,ms in zip(hist,timed,strict=True))
    expected.extend([f"{names[0]} - {names[1]}",f"{winner or 'draw'} ({reason})"])
    require(psq.read_text(encoding="utf8").splitlines()==expected,"PSQ mismatch")
    require(0 < g["started"] <= g["ended"], "Game wall-clock interval")
    record = dict(arm=arm,game=path.stem,rule=rule,leg=leg,winner=winner,reason=reason,plies=len(hist),
                  started=g["started"],ended=g["ended"],task=g["task"],
                  json_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),psq_sha256=hashlib.sha256(psq.read_bytes()).hexdigest())
    if reason in ("illegal_coordinate","time") or reason.startswith("forbidden"):
        last = g["turns"][-1]
        raw = last.get("response")
        action = "gtp_pass" if last["engine"]=="kata" and re.fullmatch(r"=\d+\s+pass", raw or "", re.I) else reason
        record["terminal_event"] = dict(engine=last["engine"],ply=last["ply"],action=action,response=raw,
            placed=last["placed"],empty_squares=225-len(hist),elapsed_ns=last["wall_ns"],limit_ns=last["limit_ns"])
        if action == "gtp_pass":
            side = last["color"]
            legal = 0
            for y in range(15):
                for x in range(15):
                    xy = (x,y)
                    if xy in grid:
                        continue
                    grid[xy] = side
                    result = verdict(grid,xy,side,rule)
                    del grid[xy]
                    legal += result is None or not result.startswith("forbidden")
            record["terminal_event"]["legal_placements"] = legal
    return record


def replay_prefix(path,byid):
    data=get(path)["partial"]
    base=byid[data["opening"]]
    hist=base["moves"][:]
    require(data["arm"]=="B" and data["rule"]==base["rule"] and data["mother"]==base["mother"],"Prefix identity")
    grid={}
    for i,p in enumerate(hist):
        xy=(p%15,p//15)
        require(xy not in grid,"Duplicate book stone")
        grid[xy]=i%2;require(verdict(grid,xy,i%2,base["rule"]) is None,"Terminal opening")
    checked=0
    for i,t in enumerate(data["turns"]):
        side=len(hist)%2
        require(t["ply"]==len(hist)+1 and t["color"]==side and
                t["engine"]==(data["white"] if side else data["black"]),"Partial turn order")
        if not t.get("placed"):
            require(i==len(data["turns"])-1,"Missing interior turn")
            break
        p=t["move"];xy=(p%15,p//15)
        require(0<=p<225 and xy not in grid and t["received_ns"]-t["sent_ns"]==t["wall_ns"]>0,"Partial coordinate/timing")
        if t["engine"]=="omega":
            require(t["search"]["visits"]+t["search"]["reused"]<=300 and t["response"]==f"{xy[0]},{xy[1]}","Partial Omega response")
        else:
            raw="ABCDEFGHJKLMNOP"[xy[0]]+str(15-xy[1])
            require(t["search"]["root_visits"]==1800 and re.fullmatch(r"=\d+ "+raw,t["response"].upper()),"Partial Kata response")
        grid[xy]=side
        require(verdict(grid,xy,side,base["rule"]) is None,"Unreported terminal stone in prefix")
        hist.append(p);checked+=1
    require(hist==data["moves"],"Prefix move list")
    return dict(file=path.name,opening=base["id"],leg=data["leg"],placed_turns=checked,plies=len(hist),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    import psutil
    proc=psutil.Process()
    require(proc.cpu_affinity()==[15] and proc.nice()==psutil.IDLE_PRIORITY_CLASS,"Local replay placement")
    require(__debug__, "Rule fixtures require active assertions")
    fixtures=referee_fixtures()
    cases,book=chosen()
    key=get(RESULTS/"build.json")["build_key"] if (RESULTS/"build.json").exists() else None
    byid={r["id"]:r for r in cases}
    if (RESULTS/"design.json").exists():
        d=get(RESULTS/"design.json");require(d["openings"]==cases and d["book_sha256"]==book and d["build_key"]==key,"Cloud design")
    games=[];errors=[]
    archives=get(RESULTS/"archived_sha256.json")
    require(len(archives)==44 and all(hashlib.sha256((RESULTS/f).read_bytes()).hexdigest()==h
                                      for f,h in archives.items()),"Archived bytes differ")
    checkpoint = RESULTS/"old_queue_cleanup.json"
    preserved = get(checkpoint)["preserved_files"] if checkpoint.exists() else {}
    for name, digest in preserved.items():
        require(hashlib.sha256((RESULTS/"B_fixed"/name).read_bytes()).hexdigest()==digest,
                f"Continuation changed {name}")
    restart_file = RESULTS/"restart_games_sha256.json"
    restart_files = get(restart_file) if restart_file.exists() else {}
    for name, digest in restart_files.items():
        require(hashlib.sha256((RESULTS/name).read_bytes()).hexdigest() == digest,
                f"Restart changed {name}")
    for arm in ("A_raw_katatimeout","B_ablated_totalcap300","A_fair","B_fixed"):
        for path in sorted((RESULTS/arm).glob("*.json")):
            try:games.append(replay_game(path,byid[get(path)["opening"]],key))
            except Exception as e:errors.append(dict(game=path.relative_to(RESULTS).as_posix(),error=str(e)))
    partials=[]
    for path in sorted((RESULTS/"failures").glob("B-*.json")):
        if "partial" in get(path):
            try:partials.append(replay_prefix(path,byid))
            except Exception as e:errors.append(dict(game=str(path.relative_to(RESULTS)),error=str(e)))
    clocks=sum(g["reason"]=="time" for g in games)
    fouls=sum(g["reason"].startswith("forbidden") for g in games)
    result=dict(placement=dict(logical_cpus=proc.cpu_affinity(),priority="Idle"),rule_fixtures=fixtures,book_sha256=book,
                referee_sha256=hashlib.sha256((ROOT/"scripts/replay.py").read_bytes()).hexdigest(),games=games,partials=partials,errors=errors,
                checked=len(games),timeouts=clocks,forbidden=fouls,illegal=sum(g["reason"]=="illegal_coordinate" for g in games),
                complete=not errors and all({g["game"] for g in games if g["arm"]==a}==
                         {f'{r["id"]}-{leg}' for r in cases for leg in (0,1)} for a in SCHEMES))
    corrected=[g for g in games if g["arm"] in SCHEMES]
    result["corrected"]=dict(checked=len(corrected),timeouts=sum(g["reason"]=="time" for g in corrected),
        forbidden=sum(g["reason"].startswith("forbidden") for g in corrected),
        illegal=sum(g["reason"]=="illegal_coordinate" for g in corrected),
        discrepancies=sum(e["game"].split("/")[0] in SCHEMES for e in errors),
        board_plies=sum(g["plies"] for g in corrected), preserved_checkpoint_files=len(preserved),
        preserved_restart_files=len(restart_files))
    audit = result["corrected"]
    audit["gtp_passes"] = sum(g.get("terminal_event",{}).get("action")=="gtp_pass" for g in corrected)
    audit["illegal_stones_placed"] = sum(g.get("terminal_event",{}).get("placed",False)
        for g in corrected if g["reason"]=="illegal_coordinate" or g["reason"].startswith("forbidden"))
    audit["by_track"] = {
        arm: dict(games=sum(g["arm"]==arm for g in corrected),
                  standard=sum(g["arm"]==arm and g["rule"]==1 for g in corrected),
                  renju=sum(g["arm"]==arm and g["rule"]==2 for g in corrected))
        for arm in SCHEMES}
    audit["all_32_clean"] = bool(result["complete"] and len(corrected)==32 and
                                 not any(audit[k] for k in ("timeouts","illegal","forbidden","discrepancies")))
    if audit["by_track"]["A_fair"]["games"]:
        last_b = max(g["ended"] for g in corrected if g["arm"]=="B_fixed")
        first_a = min(g["started"] for g in corrected if g["arm"]=="A_fair")
        require(audit["by_track"]["B_fixed"]["games"]==16 and first_a>=last_b, "Track execution order")
        audit["phase_gap_seconds"] = first_a-last_b
    # A completed replay already excludes a board win or foul before its terminal turn.
    renju = [g for g in corrected if g["rule"]==2]
    alternative = [g for g in renju if g["plies"]>200 or
                   (g["plies"]==200 and g.get("terminal_event",{}).get("placed") is False)]
    result["gomocup_renju_200"] = dict(checked=len(renju), early_draws=[
        dict(arm=g["arm"],game=g["game"],frozen_plies=g["plies"],frozen_winner=g["winner"],
             frozen_reason=g["reason"],tournament_plies=200,tournament_winner=None) for g in alternative])
    from controller import save
    save(RESULTS/"replay_corrected.json",result)
    print(f'{len(fixtures)} rule fixtures, {len(games)} games, {len(errors)} replay discrepancies')
    if errors:raise ValueError(errors)


if __name__=="__main__":
    main()
