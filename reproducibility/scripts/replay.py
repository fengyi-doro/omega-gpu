"""Second, coordinate-based referee. Replays both clocks and all archived games."""
import argparse
import json
from pathlib import Path
from datasets import DATA, ROOT, dump, sha
from arena import INITIAL, INCREMENT, adjudicate
from rules import BITS, bits, replay, replies_in_tree

DIRECTIONS = ((1,0),(0,1),(1,1),(1,-1))


def cell(x, y):
    return (x,y) if 0 <= x < 15 and 0 <= y < 15 else None


def lines_through(grid, pos, color):
    lengths = []
    for dx,dy in DIRECTIONS:
        length = 1
        for sign in (1,-1):
            x,y = pos
            while True:
                x,y = x+sign*dx, y+sign*dy
                if grid.get((x,y)) != color:
                    break
                length += 1
        lengths.append(length)
    return lengths


def verdict(grid, pos, color, rule):
    lengths = lines_through(grid,pos,color)
    if 5 in lengths or (rule == 0 or (rule == 2 and color == 1)) and max(lengths) >= 5:
        return "five_or_more" if rule == 2 and color == 1 and max(lengths) >= 6 else "five"
    if color != 0 or rule != 2:
        return None
    if max(lengths) > 5:
        return "forbidden_overline"
    fours, threes = set(), {}
    for dx,dy in DIRECTIONS:
        x,y = pos
        at = lambda k:cell(x+dx*k,y+dy*k)
        for length in (4,5):
            for start in range(1-length,1):
                window = [at(k) for k in range(start,start+length)]
                if None in window or any(grid.get(p) == 1 for p in window):
                    continue
                empty = [p for p in window if p not in grid]
                if len(empty) != 1:
                    continue
                stones = frozenset(p for p in window if p in grid)
                left, right = at(start-1), at(start+length)
                if length == 5:
                    if grid.get(left) != 0 and grid.get(right) != 0:
                        fours.add(stones)
                elif left and right and left not in grid and right not in grid:
                    if grid.get(at(start-2)) != 0 and grid.get(at(start+length+1)) != 0:
                        threes.setdefault(stones,set()).add(empty[0])
    if len(fours) >= 2:
        return "forbidden_double_four"
    if len(threes) >= 2:
        live = 0
        for extensions in threes.values():
            for ext in extensions:
                grid[ext] = 0
                value = verdict(grid,ext,0,2)
                del grid[ext]
                if value is None:
                    live += 1
                    break
            if live >= 2:
                return "forbidden_double_three"
    return None


def referee_fixtures():
    xy=(7,7)
    horizontal=lambda xs:{(x,7) for x in xs}
    vertical=lambda ys:{(7,y) for y in ys}
    both=horizontal([6,8]) | vertical([6,8])
    templates=[
        ("standard_five",1,0,horizontal(range(3,7)),"five"),
        ("standard_overline",1,0,horizontal([4,5,6,8,9]),None),
        ("white_overline",2,1,horizontal([4,5,6,8,9]),"five_or_more"),
        ("black_overline",2,0,horizontal([4,5,6,8,9]),"forbidden_overline"),
        ("exact_five_priority",2,0,horizontal(range(3,7))|vertical(range(2,7)),"five"),
        ("two_threes",2,0,both,"forbidden_double_three"),
        ("two_fours",2,0,horizontal([4,5,6])|vertical([4,5,6]),"forbidden_double_four"),
        ("two_collinear_fours",2,0,horizontal([3,5,6,9]),"forbidden_double_four"),
        ("two_ends_of_one_four",2,0,horizontal([4,5,6]),None)]
    result=[]
    def both_oracles(name, grid, pos, side, rule, expected):
        stones=[0,0]
        for (x,y),color in grid.items():
            stones[color] |= BITS[15*y+x]
        label=adjudicate(stones,pos[1]*15+pos[0],side,rule)
        grid[pos]=side
        assert verdict(grid,pos,side,rule)==label==expected,name
        result.append(name)
    for name,rule,side,pieces,expected in templates:
        both_oracles(name,{p:side for p in pieces},xy,side,rule,expected)
    fixture=json.loads((DATA/"recursive_foul.json").read_bytes())
    grid={(p%15,p//15):i%2 for i,p in enumerate(fixture["moves"])}
    a=fixture["black_attack"]
    target=(a%15,a//15)
    both_oracles("recursive_false_three",grid.copy(),target,0,2,None)
    w=fixture["extra_white"]
    grid[(w%15,w//15)]=1
    both_oracles("recursive_true_three",grid,target,0,2,"forbidden_double_three")
    return result


def early_verdict(grid, game, names):
    reason, evidence = game["reason"], game["adjudication"]
    next_side = len(grid)%2
    if reason == "forced_vcf":
        last=1-next_side
        assert game["turns"][-1]["eval"].startswith("+M") and evidence["color"]==last
        steps=evidence["steps"]
        assert steps and steps[0][0]==game["moves"][-1]
        stones=bits(game["moves"][:-1])
        assert replay(stones[last],stones[next_side],last,game["rule"],steps)
        replies_in_tree(stones[last],stones[next_side],last,game["rule"],steps)
        return names[last],reason
    if reason == "mutual_paired_draw":
        assert game["rule"]==1 and len(grid)>=120 and len(game["turns"])>=4
        assert all(t["eval"]=="0" for t in game["turns"][-4:])
        certificates=evidence["pairs"]
        assert [c["attacker"] for c in certificates]==[0,1]
        for c in certificates:
            attacker,pre=c["attacker"],c["preplay"]
            pairs=c["pairs"]
            endpoints=[p for pair in pairs for p in pair]
            assert all(len(pair)==2 for pair in pairs) and len(endpoints)==len(set(endpoints))
            assert pre is None or (1-attacker==next_side and pre not in endpoints)
            for p in endpoints+([] if pre is None else [pre]):
                assert 0<=p<225 and (p%15,p//15) not in grid
            for x in range(15):
                for y in range(15):
                    for dx,dy in DIRECTIONS:
                        if not cell(x+4*dx,y+4*dy): continue
                        window=[(x+i*dx,y+i*dy) for i in range(5)]
                        if any(grid.get(q)==1-attacker for q in window): continue
                        if any(grid.get((x+i*dx,y+i*dy))==attacker for i in (-1,5)): continue
                        holes={u+15*v for u,v in window if (u,v) not in grid}
                        assert pre in holes or any(a in holes and b in holes for a,b in pairs)
        return None,reason
    if reason == "mutual_draw_offer":
        assert len(game["turns"]) >= 2 and all(t["draw_offer"] for t in game["turns"][-2:])
        assert evidence["plies"] == [len(grid)-1, len(grid)]
        return None, reason
    if reason == "mutual_certified_draw":
        assert len(grid)>=120 and len(game["turns"])>=4 and all(t["eval"]=="0" for t in game["turns"][-4:])
        assert evidence["scores"] == ["0"]*4 and evidence["plies"] == list(range(len(grid)-3,len(grid)+1))
        for x in range(15):
            for y in range(15):
                for dx,dy in DIRECTIONS:
                    if cell(x+4*dx,y+4*dy):
                        segment={grid.get((x+i*dx,y+i*dy)) for i in range(5)}
                        assert 0 in segment and 1 in segment
        return None, reason
    assert reason in ("forced_five","forced_double_five")
    winner = next_side if reason=="forced_five" else 1-next_side
    def completions(color):
        wins=set()
        for p in range(225):
            xy=p%15,p//15
            if xy in grid: continue
            lengths=lines_through(grid,xy,color)
            if 5 in lengths or (game["rule"]==2 and color==1 and max(lengths)>=5):
                wins.add(p)
        return wins
    points=set(evidence["points"])
    assert evidence["color"]==winner and points<=completions(winner)
    if reason=="forced_double_five":
        assert len(points)==2 and not completions(next_side)
    else:
        assert len(points)==1
    return names[winner],reason


def verify_katagomo(directory, design, book, fixtures):
    plan_path=ROOT/"omega_gpu/opening_plan.json"
    book=book or DATA/"v3/cloud_openings.json"
    plan=json.loads(plan_path.read_bytes())
    assert sha(plan_path)==design["plan_sha256"]
    assert sha(book)==plan["book_sha256"]==design["book"]
    apex=design.get("format")=="omega-gpu-v3"
    challenger="omega" if apex else "kata"
    bundle=ROOT/("omega_gpu/v3" if apex else "omega_katagomo_ov")
    assert sha(ROOT/"pbrain-rapfi-orig.exe")==design["orig"]
    runtime=json.loads((DATA/"runtime_files.json").read_bytes())
    assert runtime==design["orig_weights"]
    assert all(sha(ROOT/name)==digest for name,digest in runtime.items())
    if apex:
        assert design["orig"]=="4a7df75375d2a5993ea8f55457c16c237f0627c2c4326eed3837461f5de22462"
        assert design["plan_sha256"]=="7280358d28a5a53a40a13fce8639dcdbe1f12b7887ba95cf81b1288dcdadb6b6"
        assert design["variant"]=="shield" and design["shield_threads"]==8 and design["pondering"] is False
        assert design["omega_cpus"]==list(range(8,12)) and design["shield_cpus"]==list(range(8))
        assert design["orig_threads"]==1 and design["orig_cpus"]==[1]
        assert design["profile"]["OMEGA_BATCH"]=="8"
        archive=bundle/"versions"/design["omega"][:16]
        assert sha(archive/"pbrain-omega-gpu-v3.exe")==design["omega"]
        assert sha(archive/"build_manifest.json")==design["manifest_sha256"]
        built=json.loads((archive/"build_manifest.json").read_bytes())
        assert (built["binary"],built["original"],built["model"],built["shield"],built["plan"])==(
            design["omega"],design["orig"],design["model"],design["shield"],design["plan_sha256"])
        assert built["runtime"]==runtime
        assert all(sha(bundle/"bin/cpu"/name)==h for name,h in runtime.items())
        assert all(sha(bundle/"bin"/name)==h for name,h in built["libraries"].items())
        assert built["model_file"]=="b24_rotary.onnx" and sha(archive/built["model_file"])==design["model"]
    else:
        assert any(sha(path)==design["kata"] for path in (bundle/"bin").glob("katagomo-openvino*.exe"))
    profile=design.get("profile") or {}
    if profile.get("engine_sha256"):
        assert profile["engine_sha256"]==design["kata"]
    if profile.get("model_file"):
        name=profile["model_file"]
        assert Path(name).name==name
        assert sha(bundle/"models"/name)==profile["model_sha256"]==design["model"]
    elif not apex:
        assert any(sha(path)==design["model"] for path in (bundle/"models").glob("*.onnx"))
    if design["variant"]=="shield":
        assert sha(bundle/"bin/cpu/pbrain-rapfi-plus-v4.exe")==design["shield"]
    assert design["games"] in (40,100) and design["split"]==("screen" if design["games"]==40 else "cert")
    if apex and design["split"]=="cert":
        label=design["qualified_screen"]
        assert isinstance(label,str) and label and all(c.isascii() and (c.isalnum() or c in "_-") for c in label)
        screen=bundle/"runs"/label
        original_design=screen/"design.json"
        assert sha(original_design)==design["screen_sha256"]
        qualified=json.loads(original_design.read_bytes())
        assert qualified["split"]=="screen" and qualified["games"]==40
        fields=("format","orig","omega","model","shield","manifest_sha256","plan_sha256","profile",
                "initial_ms","increment_ms","orig_threads","shield_threads","pondering",
                "omega_cpus","shield_cpus","orig_cpus","controller_cpus")
        assert all(qualified[k]==design[k] for k in fields)
        assert design["screen_game_hashes"]=={p.name:sha(p) for p in screen.glob("*-[01].json")}
        paired,audit=verify_katagomo(screen,qualified,book,fixtures)
        assert all(audit[k]==0 for k in ("hard_flags","illegal_moves","referee_mismatches","json_psq_mismatches"))
        wins=sum(g["winner"]==challenger for g in paired)
        draws=sum(g["winner"] is None for g in paired)
        assert len(paired)==40 and wins>=36 and (wins+.5*draws)/40>=.9
    registered=plan["splits"][design["split"]]
    all_rows={o["id"]:o for o in json.loads(book.read_bytes())}
    assert not ({r["id"] for r in plan["splits"]["screen"]} & {r["id"] for r in plan["splits"]["cert"]})
    assert len(registered)*2==design["games"] and [r["id"] for r in registered]==design["openings"]
    assert len(set(design["openings"]))==len(registered)
    assert all(sum(r["rule"]==rule for r in registered)*4==design["games"] for rule in (1,2))
    assert all(all(all_rows[r["id"]][k]==r[k] for k in ("rule","mother","source")) for r in registered)
    return replay_fischer_pairs(directory, design, book, fixtures, registered, all_rows,
                                challenger, sha(plan_path), runtime)


def verify_omega_v4(directory, design, book, fixtures):
    import re
    release = design["release"]
    assert re.fullmatch("[0-9a-f]{64}", release)
    home = ROOT / "omega_gpu/v4/versions" / release
    assert sha(home / "freeze.json") == release
    frozen = json.loads((home / "freeze.json").read_bytes())
    assert frozen["format"] == "omega-v4-freeze-1"
    assert book and sha(book) == design["book"] == frozen["book_sha256"]
    assert (design["initial_ms"],design["increment_ms"]) in [(5000,150),(3000,100),(2000,80)]
    assert [design["initial_ms"],design["increment_ms"]] in frozen["clocks"]
    assert frozen["referee_sha256"] == sha(Path(__file__))
    assert sha(home / "pbrain-omega-gpu-v4.exe") == design["omega"] == frozen["omega"]
    assert sha(home / "build_manifest.json") == design["manifest_sha256"] == frozen["build_sha256"]
    build = json.loads((home / "build_manifest.json").read_bytes())
    assert build["binary"] == design["omega"] and build["model"] == design["model"]
    assert sha(home / "b24_rotary.onnx") == design["model"] == frozen["model"]
    assert design["profile"] == frozen["profile"] and design["profile"]["OMEGA_BATCH"] == "8"
    assert design["profile"]["OMEGA_SHIELD"] == "1" and design["profile"]["OMEGA_F50_ORDER"] in ("0","1")
    assert sha(home / "apex_profile.cfg") == frozen["profile_sha256"]
    assert (home / "apex_profile.cfg").read_text().splitlines() == [f"{k}={v}" for k,v in sorted(design["profile"].items())]
    guided = design["profile"]["OMEGA_F50_ORDER"] == "1"
    shield_file = "v4_shield_f50.exe" if guided else "pbrain-rapfi-plus-v4.exe"
    assert sha(home / "cpu" / shield_file) == design["shield"] == frozen["shield"] == build["order_shield" if guided else "stock_shield"]
    assert sha(ROOT / "pbrain-rapfi-orig.exe") == design["orig"] == frozen["orig"] == build["original"] == "4a7df75375d2a5993ea8f55457c16c237f0627c2c4326eed3837461f5de22462"
    runtime = json.loads((DATA / "runtime_files.json").read_bytes())
    assert runtime == design["orig_weights"] == build["runtime"]
    assert all(sha(ROOT/k) == sha(home/"cpu"/k) == v for k,v in runtime.items())
    assert all(sha(home/k) == v for k,v in build["libraries"].items())
    assert {p.name:sha(p) for p in (home/".cache").glob("*.blob")} == frozen["gpu_blobs"]
    assert design["variant"]=="shield" and design["orig_threads"]==1 and design["shield_threads"]==8
    assert design["pondering"] is False and design["orig_hash_kib"]==design["shield_hash_kib"]==8192
    assert design["controller_cpus"]==design["omega_cpus"]==list(range(8,12))
    assert design["orig_cpus"]==[1] and design["shield_cpus"]==list(range(8))
    rows = json.loads(book.read_bytes())
    assert all(re.fullmatch("[a-zA-Z0-9_]+",r["id"]) for r in rows)
    all_rows = {r["id"]:r for r in rows}
    assert len(rows)==len(all_rows)==50 and design["games"]==100
    assert [r["id"] for r in rows]==design["openings"]
    assert all(sum(r["rule"]==rule for r in rows)==25 for rule in (1,2))
    assert all(r["mother"] is not None and r["source"] for r in rows)
    return replay_fischer_pairs(directory, design, book, fixtures, rows, all_rows,
                                "omega", release, runtime)


def replay_fischer_pairs(directory, design, book, fixtures, registered, all_rows, challenger, plan_hash, runtime):
    expected_files={f"{r['id']}-{leg}.json" for r in registered for leg in (0,1)}
    assert {p.name for p in directory.glob("*-[01].json")}==expected_files
    assert {p.name for p in (directory/"psq").glob("*.psq")}=={f.replace("-","_").replace(".json",".psq") for f in expected_files}
    initial=design["initial_ms"]*1_000_000
    inc=design["increment_ms"]*1_000_000
    assert initial>0 and inc>=0
    placements={k:design[k+"_cpus"] for k in ("controller",challenger,"orig")}
    if design["shield_cpus"]: placements["shield"]=design["shield_cpus"]
    assert all(group and set(group)<=set(range(12)) for group in placements.values())
    elapsed,free,games=[],[],[]
    board_moves=flags=illegal=0
    previous_receipt=0
    for opening in registered:
        o=all_rows[opening["id"]]
        for leg in (0,1):
            game=json.loads((directory/f"{o['id']}-{leg}.json").read_bytes())
            names=(challenger,"orig") if leg==0 else ("orig",challenger)
            assert (game["black"],game["white"])==names
            assert (game["opening"],game["leg"],game["rule"])==(o["id"],leg,o["rule"])
            assert game["affinity_before"]==game["affinity_after"]==placements
            assert (game["initial_ns"],game["increment_ns"])==(initial,inc)
            record=o["moves"].copy()
            n=len(record)
            assert game["opening_plies"]==n and game["moves"][:n]==record
            grid={}
            for i,p in enumerate(record):
                xy=cell(p%15,p//15)
                assert xy is not None and xy not in grid
                grid[xy]=i%2
                assert verdict(grid,xy,i%2,o["rule"]) is None
            bank=[initial]*2
            reason=winner=None
            for i,turn in enumerate(game["turns"],n):
                assert reason is None, (o["id"],leg,i,"moves after terminal position")
                side=i%2
                assert turn["player"]==names[side] and turn["color"]==side
                expected_command="YXNBEST 1" if i==n else f"TURN {record[-1]%15},{record[-1]//15}"
                assert turn["command"]==expected_command
                assert turn["before_ns"]==bank[side] and turn["info_time_left_ms"]==bank[side]//1_000_000
                ns=turn["wall_ns"]
                assert ns>0 and turn["sent_ns"]>=previous_receipt
                elapsed.append(ns)
                if turn["receipt_ns"] is None:
                    assert turn["x"] is None and turn["y"] is None and ns>=bank[side] and turn["after_ns"]==0
                    assert turn["deadline_observed_ns"]-turn["sent_ns"]==ns
                    previous_receipt=turn["deadline_observed_ns"]
                    reason,winner="time",names[1-side]
                    flags+=1
                    continue
                previous_receipt=turn["receipt_ns"]
                assert previous_receipt-turn["sent_ns"]==ns and ns<=bank[side]
                free.append(bank[side]-ns)
                bank[side]+=inc-ns
                assert turn["after_ns"]==bank[side]
                x,y=turn["x"],turn["y"]
                assert turn["move"]==15*y+x
                xy=cell(x,y)
                if xy is None or xy in grid:
                    reason,winner="illegal_coordinate",names[1-side]
                    illegal+=1
                    continue
                grid[xy]=side
                result=verdict(grid,xy,side,o["rule"])
                if result and result.startswith("forbidden"):
                    reason,winner="black_foul",names[1-side]
                    illegal+=1
                    continue
                record.append(15*y+x)
                board_moves+=1
                if result in ("five","five_or_more"):
                    reason,winner="five",names[side]
                elif len(grid)==225:
                    reason="full_board"
                elif o["rule"]==2 and side==1:
                    # The next black turn may have no legal placement. Independently
                    # try empty coordinates and apply the recursive foul oracle.
                    for p in range(225):
                        probe=p%15,p//15
                        if probe in grid: continue
                        grid[probe]=0
                        result=verdict(grid,probe,0,2)
                        del grid[probe]
                        if result in (None,"five"): break
                    else: reason,winner="no_legal_black",names[1]
            assert reason is not None and (record,winner,reason)==(game["moves"],game["winner"],game["reason"]), (o["id"],leg)
            times=[0]*n+[t["wall_ns"]//1_000_000 for t in game["turns"]]
            expected=["Piskvorky 15x15, 0:0, 0",*[f"{p%15+1},{p//15+1},{ms}" for p,ms in zip(record,times)],
                      f"{names[0]} - {names[1]}",f"{winner or 'draw'} ({reason})"]
            assert (directory/"psq"/f"{o['id']}_{leg}.psq").read_text().splitlines()==expected
            games.append(game)
    result=dict(games=len(games),pairs=len(registered),timed_turns=len(elapsed),board_moves_replayed=board_moves,
                hard_flags=flags,illegal_moves=illegal,referee_mismatches=0,json_psq_mismatches=0,
                min_unused_bank_ns=min(free,default=None),longest_move_ns=max(elapsed,default=None),
                rule_fixtures=fixtures,plan_sha256=plan_hash,book_sha256=sha(book),max_simultaneous_pairs=1,
                verified_sha256={k:design[k] for k in (challenger,"orig","model","shield")},verified_orig_runtime_files=len(runtime))
    dump(directory/"replay.json",result)
    return games,result

def verify(directory, book=None):
    if not __debug__:
        raise RuntimeError("Replay verification needs Python assertions enabled")
    fixtures=referee_fixtures()
    design=json.loads((directory/"design.json").read_bytes())
    if design.get("format")=="omega-gpu-v4-official":
        return verify_omega_v4(directory,design,book,fixtures)
    if design.get("format") in ("katagomo-arc-v1","omega-gpu-v3"):
        return verify_katagomo(directory,design,book,fixtures)
    v2=design.get("stage")==2
    fast="opening_ids" in design
    book=book or (DATA/"v3"/design["book"] if fast and design["book"]!="openings.json" else
                  DATA/("v2/openings.json" if v2 or fast else "openings.json"))
    assert sha(book)==design["book_sha256"]
    openings = {r["id"]:r for r in json.loads(book.read_bytes())}
    if fast:
        openings={k:openings[k] for k in design["opening_ids"]}
    games = [json.loads(p.read_bytes()) for p in sorted((directory/"games").glob("*.json"))]
    assert len(games) == (2*len(openings) if fast else 600 if v2 else 200) and {(g["opening"],g["leg"]) for g in games} == {
        (o,i) for o in openings for i in (0,1)}
    elapsed, headroom, spent = [], [], {}
    diagram_moves = 0
    no_legal_black_reply = []
    for game in games:
        opening = openings[game["opening"]]
        rule = game["rule"]
        n = len(opening["moves"])
        assert game["opening_plies"] == n and game["moves"][:n] == opening["moves"] and rule == opening["rule"]
        grid = {}
        for i,p in enumerate(opening["moves"]):
            xy = p%15,p//15
            assert xy not in grid
            grid[xy] = i%2
            assert verdict(grid,xy,i%2,rule) is None
        initial,increment=design["initial_ns"],design["increment_ns"]
        assert (game["initial_ns"],game["increment_ns"])==(initial,increment)
        bank = [initial,initial]
        names = game["black"],game["white"]
        if fast:
            assert set(names) == set(design["players"])
            assert set(game["cores"].values()) == set(design["lanes"][game["lane"]]["cpus"])
        for name in names:
            expected=1<<game["cores"][name]
            for key in ("affinity_before","affinity_after"):
                assert game[key][name] and all((meta==[game["cores"][name]] if isinstance(meta,list) else
                                                   meta["effective_mask"]==expected and meta["group"]==0)
                                               for meta in game[key][name].values())
        reason,winner = None,None
        record = opening["moves"].copy()
        for i,turn in enumerate(game["turns"],n):
            assert reason is None
            side = i%2
            ns = turn["wall_ns"]
            assert ns > 0 and turn["engine"] == names[side] and turn["color"] == side
            assert bank[side] == turn["before_ns"] and bank[side]//1_000_000 == turn["info_time_left_ms"]
            elapsed.append(ns)
            if turn.get("no_coordinate") or ns > bank[side]:
                if turn.get("no_coordinate"):
                    assert ns>=bank[side] and turn["x"] is None and turn["y"] is None
                assert turn["after_ns"] == 0
                reason,winner = "time",names[1-side]
                continue
            headroom.append(bank[side]-ns)
            bank[side] += increment-ns
            assert bank[side] == turn["after_ns"]
            xy = cell(turn["x"],turn["y"])
            if xy is None or xy in grid:
                reason,winner = "illegal_coordinate",names[1-side]
                continue
            grid[xy] = side
            record.append(xy[0]+15*xy[1])
            diagram_moves += 1
            reason = verdict(grid,xy,side,rule)
            if reason:
                winner = names[1-side] if reason.startswith("forbidden") else names[side]
                if fast and reason.startswith("forbidden"):
                    del grid[xy]
                    available = False
                    for p in range(225):
                        choice = p%15, p//15
                        if choice in grid: continue
                        grid[choice] = 0
                        outcome = verdict(grid,choice,0,2)
                        del grid[choice]
                        if outcome is None or outcome == "five":
                            available = True
                            break
                    grid[xy] = 0
                    if not available:
                        no_legal_black_reply.append(dict(opening=game["opening"],leg=game["leg"],
                                                         black=names[0],ply=len(grid)))
        if reason is None and fast and game.get("adjudication"):
            assert design["adjudication"]
            winner,reason=early_verdict(grid,game,names)
        if reason is None:
            assert len(grid) == 225
            reason = "full_board"
        assert record == game["moves"] and (winner,reason) == (game["winner"],game["reason"]), game["opening"]
        timed = [0]*n + [t["wall_ns"]//1_000_000 for t in game["turns"]]
        psq = (directory/"psq"/f"{game['opening']}_{game['leg']}.psq").read_text().splitlines()
        expected_psq = ["Piskvorky 15x15, 0:0, 0"]
        expected_psq.extend(f"{p%15+1},{p//15+1},{ms}" for p,ms in zip(record,timed))
        expected_psq.extend([f"{names[0]} - {names[1]}", f"{winner or 'draw'} ({reason})"])
        assert psq == expected_psq, game["opening"]
    for opening in openings:
        pair = [g for g in games if g["opening"] == opening]
        assert pair[0]["black"] == pair[1]["white"] and pair[0]["white"] == pair[1]["black"]
        a,b=design.get("players",("orig","plus"))
        assert pair[0]["cores"][a]==pair[1]["cores"][b] and pair[0]["cores"][b]==pair[1]["cores"][a]
        assert all(g["cores"][a]!=g["cores"][b] for g in pair)
    hardware=json.loads((directory/"hardware.json").read_bytes())
    topology={c["logical"]:c for c in hardware["cores"] if c["group"]==0 or hardware["os"].startswith("Linux")}
    highest=max(c["efficiency"] for c in topology.values())
    hybrid=len({c["efficiency"] for c in topology.values()})>1
    live,events={},[]
    for game in games:
        key=game["opening"],game["leg"]
        assert game["ended_qpc_ns"]>game["started_qpc_ns"]
        logical=list(game["cores"].values())
        if fast:
            assert not set(logical).intersection(design["exclude"])
            assert len({topology[c]["efficiency"] for c in logical})==1
            if hybrid and all("last_level_cache" in topology[c] for c in logical):
                assert len({topology[c]["last_level_cache"] for c in logical})==1
        else:
            assert all(topology[c]["efficiency"]==highest for c in logical)
        physical={(topology[c]["group"],topology[c]["physical"]) for c in logical}
        assert len(physical)==2
        events.extend([(game["boot_time"],game["started_qpc_ns"],1,key,physical),
                       (game["boot_time"],game["ended_qpc_ns"],0,key,physical)])
    maximum=0
    for _,_,start,key,physical in sorted(events):
        if start:
            assert all(physical.isdisjoint(others) for others in live.values())
            live[key]=physical
            maximum=max(maximum,len(live))
        else:
            assert live.pop(key)==physical
    if fast:
        assert not live and maximum<=len(design["lanes"])<=5
    else:
        assert not live and maximum<=design["lanes"]<=len(hardware["performance"])//2
    result = dict(games=len(games),pairs=len(openings),timed_turns=len(elapsed),board_moves_replayed=diagram_moves,
                  hard_flags=sum(g["reason"]=="time" for g in games),min_unused_bank_ns=min(headroom),
                  longest_move_ns=max(elapsed),json_psq_mismatches=0,referee_mismatches=0,rule_fixtures=fixtures,
                  max_simultaneous_pairs=maximum,overlapping_physical_core_assignments=0)
    result["illegal_moves"]=sum(g["reason"]=="illegal_coordinate" or g["reason"].startswith("forbidden") for g in games)
    if fast:
        result["no_legal_black_reply"]=no_legal_black_reply
    dump(directory/"replay.json",result)
    return games,result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--match-dir", type=Path, default=ROOT/"match")
    parser.add_argument("--book",type=Path,help="use the opening file supplied to the arena")
    args=parser.parse_args()
    print(verify(args.match_dir,args.book)[1])
