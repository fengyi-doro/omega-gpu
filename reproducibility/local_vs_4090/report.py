"""Render the audited scores, paired uncertainty and concrete positions in Chinese."""
import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys

import psutil

from game_analysis import coord, half_points, moves_summary, paired_interval, position_evidence, split_results
from verify import ARMS, HERE, ROOT, digest, expect, read


def num(v, digits=1):
    return "—" if v is None else f"{v:.{digits}f}"


def pct(v):
    return f"{100*v:.1f}%"


def elo(v):
    if isinstance(v, str):
        return "+∞" if v == "+inf" else "−∞"
    return f"{v:+.0f}" if abs(v) >= .5 else "0"


def span(bounds, fmt):
    return " ～ ".join(map(fmt, bounds))


def wdl(s):
    return f"{s['w']} 胜 {s['d']} 和 {s['l']} 负"


def result(g):
    return {2: "胜", 1: "和", 0: "负"}[half_points(g)]


def point(e):
    return f"第 {e['ply']} 手 {coord(e['move'])}"


def compared(one, two):
    out = []
    for a, b in zip(one, two, strict=True):
        expect((a["opening"], a["leg"], a["black"]) == (b["opening"], b["leg"], b["black"]), "Color alignment")
        divergence = next((i for i, pair in enumerate(zip(a["moves"], b["moves"])) if pair[0] != pair[1]), None)
        change = None if divergence is None else dict(ply=divergence+1, player=a["black" if divergence%2 == 0 else "white"],
                                                     moves=[a["moves"][divergence], b["moves"][divergence]])
        out.append(dict(opening=a["opening"], leg=a["leg"], points=[half_points(a)/2, half_points(b)/2],
                        first_divergence=change))
    return out


def evidence_line(g, ev):
    parts = []
    if g["winner"] == "omega":
        proof = ev["first_win_proof"]
        shield = ev["first_shield_mate"]
        if proof:
            parts.append(f"{point(proof)} 首次报根胜界，来源 `{proof['reason']}`")
        if shield and (not proof or shield["ply"] != proof["ply"]):
            parts.append(f"{point(shield)} 按护盾杀分落子，深度 {shield['cpu_depth']}")
    elif g["winner"] == "kata":
        if ev["first_loss_proof"]:
            loss = ev["first_loss_proof"]
            parts.append(f"{point(loss)} Omega 已报根负界，来源 `{loss['reason']}`")
    else:
        draw = ev["first_draw_proof"]
        if draw:
            parts.append(f"{point(draw)} 首次报和棋上下界")
        if ev["locked_at"]:
            parts.append(f"第 {ev['locked_at']} 手后，双方已无可成五窗口")
    if ev["foul_blocks"]:
        f = ev["foul_blocks"][0]
        parts.append(f"{point(f)} 后白方唯一的一步成五点 {coord(f['sole_threat'])} 对黑方构成 {f['forbidden']}")
    elif ev["forks"]:
        f = ev["forks"][0]
        squares = "、".join(map(coord, f["winning_squares"]))
        parts.append(f"{point(f)} 后有 {squares} 等 {len(f['winning_squares'])} 个一步胜点，对手当下无一步胜")
    if ev["exhausted_black_squares"]:
        empty = ev["exhausted_black_squares"]
        examples = "、".join(f"{coord(s['move'])} ({s['forbidden']})" for s in empty[:3])
        parts.append(f"终盘尚余 {len(empty)} 个空点，黑方逐点落子均犯禁，包括 {examples}")
    vcf = ev["independent_vcf"]
    if vcf and vcf["max_plies"] >= 5:
        parts.append(f"{point(vcf)} 可独立证明至多 {vcf['max_plies']} 个半手内取胜")
    if not parts and ev["winning_segment"]:
        parts.append("终局成线 " + "–".join(ev["winning_segment"]))
    return "。".join(parts) or "依据完整棋谱判定"


def render(out):
    psutil.Process().cpu_affinity(list(range(12)))
    base = HERE if out == HERE / "measured" else out
    report = base / "REPORT.md"
    def link(label, path):
        return f"[{label}]({Path(os.path.relpath(path, base)).as_posix()})"
    audit = read(out / "independent_replay.json")
    plan = read(out / "design.json")
    expect(audit["total"]["games"] == 32 and digest(out / "design.json") == audit["design_sha256"], "Unverified series")
    for path, h in audit["files"].items():
        expect(digest(out / path) == h, f"Modified game: {path}")
    arms, data = {}, {}
    for arm in ARMS:
        games = [read(out / arm / f"{r['id']}-{leg}.json") for r in plan["openings"] for leg in (0, 1)]
        arms[arm] = games
        data[arm] = dict(results=split_results(games), moves=moves_summary(games), games={
            f"{g['opening']}-{g['leg']}": dict(moves=moves_summary([g]), position=position_evidence(g),
                outcome=result(g), terminal=g["reason"], plies=len(g["moves"])) for g in games})
        data[arm]["moves_by_rule"] = {
            label: moves_summary([g for g in games if g["rule"] == rule])
            for rule, label in ((1, "Standard"), (2, "Renju"))}
    low, high = list(ARMS)
    aligned = compared(arms[low], arms[high])
    delta_values = [half_points(b)-half_points(a) for a, b in zip(arms[low], arms[high], strict=True)]
    difference = sum(delta_values)/(2*len(delta_values))
    delta_ci = paired_interval(arms[low], delta_values)
    summary = dict(arms=data, matched_openings=aligned, score_change=difference, paired_change_95=delta_ci,
                   replay_sha256=digest(out / "independent_replay.json"),
                   analysis_sources={n: digest(HERE/n) for n in ("game_analysis.py", "report.py", "supervise.py", "reproduce.ps1")})
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf8")
    lines = []
    def para(s):
        lines.extend((s, ""))
    def table(headers, rows):
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("|" + "|".join("---" for _ in headers) + "|")
        for row in rows:
            lines.append("| " + " | ".join(map(str, row)) + " |")
        lines.append("")
    def game_link(arm, g, ext="json"):
        stem = f"{g['opening']}-{g['leg']}"
        if ext == "psq":
            return link("PSQ", out/arm/"psq"/f"{g['opening']}_{g['leg']}.psq")
        return link(stem, out/arm/(stem+".json"))
    totals = [data[a]["results"]["全部"] for a in ARMS]
    a, b = totals
    para("# Omega-GPU v4 对 KataGomo B24 的 32 局实测")
    for arm, s in zip(ARMS, totals, strict=True):
        standing = "领先" if s["score"] > .5 else "持平" if s["score"] == .5 else "落后"
        points = s["w"] + .5 * s["d"]
        setting = "B390 同卡 400 根访问组" if arm == low else "B390 上模拟 4090 搜索预算的 1,800 根访问组"
        uncertainty = ("区间覆盖 0 Elo，样本仍容许双方等强。"
                       if s["score_ci"][0] <= .5 <= s["score_ci"][1] and s["score"] != .5 else "")
        para(f"**{setting}，Omega 总分{standing}。** {wdl(s)}，{points:g}/{s['n']} 分，得分率 {pct(s['score'])}。"
             f"Omega 相对 KataGomo 的 Elo 估算为 {elo(s['elo'])}，配对 95% CI 为 {span(s['elo_ci'], elo)}。{uncertainty}")
    para("两档均在本机 Intel Arc B390 上实测。组名 `vs_rtx4090_v1800` 中的 4090 表示预设的搜索预算，"
         "KataGomo 每手搜到 1,800 次根访问。")
    checkpoints = sorted(n for n in audit["attempt_sha256"] if n.startswith("checkpoint-before-resume-"))
    if checkpoints:
        latest = read(out / checkpoints[-1])
        archived = latest["files_sha256"]
        resumed = [g for arm, games in arms.items() for g in games
                   if f"{arm}/{g['opening']}-{g['leg']}.json" not in archived]
        scores = Counter(g["winner"] for g in resumed)
        fixtures = "、".join(f"{g['opening']}-{g['leg']}" for g in resumed)
        para(f"本次续跑补齐 **{len(resumed)} 局**，Omega 新增 **{scores['omega']} 胜 {scores[None]} 和 "
             f"{scores['kata']} 负**。重启前的 {latest['archived_games']} 局已保留，"
             f"{len(archived)} 个原始 JSON、PSQ 文件的 SHA-256 逐个吻合。补跑局号为 {fixtures}。"
             + link("本次续跑前的文件清单", out / checkpoints[-1]))
    para("## 两轮比分与每手搜索量")
    para("比分均从 Omega 视角计算。得分率为 (W + 0.5D)/N。两个 visits/手栏统计各方实际行棋时新增的访问，"
         "Omega 用时从发出行棋指令计至收到坐标。根访问总量含继承的搜索，另见下表。")
    records = []
    for arm in ARMS:
        groups = {"全部": data[arm]["moves"], **data[arm]["moves_by_rule"]}
        for label, m in groups.items():
            s = data[arm]["results"][label]
            records.append([f"{ARMS[arm]:,}", label, s["n"], f"{s['w']}–{s['d']}–{s['l']}",
                pct(s["win"]), f"{s['w'] + .5*s['d']:g}/{s['n']}", f"{pct(s['score'])} [{span(s['score_ci'], pct)}]",
                num(m["omega_new"]), num(m["kata_new"]), num(m["omega_wall_ms"]),
                f"{elo(s['elo'])} [{span(s['elo_ci'], elo)}]"])
    table(["Kata 根预算", "规则", "局数", "胜–和–负", "实胜率 W/N", "得分/满分", "得分率 [95% CI]",
           "Omega visits/手", "Kata visits/手", "Omega ms/手", "相对 Elo [95% CI]"], records)
    all_a = audit["total"]
    games = [g for group in arms.values() for g in group]
    deadlines_missed = Counter(t["player"] for g in games for t in g["turns"]
                               if t["receipt_ns"] is None or t["wall_ns"] > t["limit_ns"])
    expect(deadlines_missed["omega"] == all_a["omega_timeouts"], "Omega deadline count disagrees with replay")
    endings = Counter(g["reason"] for g in games)
    natural = {"five": "成五", "five_or_more": "白方长连胜", "full_board": "满盘和", "no_legal_black": "黑方无合法着"}
    breakdown = "，".join(f"{label} {endings[key]} 局" for key, label in natural.items() if endings[key])
    other = sum(count for key, count in endings.items() if key not in natural)
    para(f"比赛使用位棋盘裁判，赛后由独立坐标裁判重演 **{all_a['games']} 局、{all_a['plies_including_openings']:,} 手**（含母开局）。"
         f"非法着 **{all_a['illegal_moves']}**（含连珠禁手 {all_a['renju_fouls']}），"
         f"超时 **{deadlines_missed.total()}**（Omega {deadlines_missed['omega']}，Kata {deadlines_missed['kata']}），"
         f"异常终局 **{other}**。自然终局中，{breakdown}。终局判定分歧 {all_a['game_result_disagreements']}，"
         f"JSON 与 PSQ 分歧 {all_a['psq_mismatches']}，Kata 根访问偏离目标 {all_a['kata_visit_cap_failures']}。"
         +link("独立回放及逐文件 SHA-256", out/"independent_replay.json")+" · "+link("机读汇总", out/"summary.json"))
    para("## 双方实际搜了多少")
    table(["Kata 预算", "Omega / Kata 行棋数", "Omega 新增 / 根总 visits", "Kata 新增 / 根总 visits",
           "Omega / Kata 新神经行", "Omega / Kata 实钟 ms/手", "有深度回报的护盾均深（手数）"],
          [[ARMS[arm], f"{m['omega_turns']} / {m['kata_turns']}", f"{num(m['omega_new'])} / {num(m['omega_root'])}",
            f"{num(m['kata_new'])} / {num(m['kata_root'])}", f"{num(m['omega_rows'])} / {num(m['kata_rows'])}",
            f"{num(m['omega_wall_ms'])} / {num(m['kata_wall_ms'])}", f"{num(m['shield_depth'])} ({m['shield_depth_n']})"]
           for arm in ARMS for m in [data[arm]["moves"]]])
    para("各均值按该方实际行棋手数加权，包含强制着、证明着和晚期残局。Omega 的新增 visits 来自根访问增量，"
         "根总量另加复用的 visits。Omega 新神经行取已提交的有效行减丢弃行，Kata 取五头评估器的实际行数。"
         "Kata 的八对称冷根初始化本身可贡献一个根访问。护盾均深只取本手返回正深度的记录。")
    for arm in ARMS:
        m = data[arm]["moves"]
        u = audit["arms"][arm]
        para(f"**{ARMS[arm]} 档。** {u['kata_turns']} 次 Kata 出着均精确达到 {ARMS[arm]} 个根访问，"
             f"其中 {u['kata_turns_with_more_than_one_initial_visit']} 手在新增 playout 之前已有两个或更多访问。"
             f"裁判收到 Omega 坐标时，最小的加秒前余额为 {num(u['min_omega_margin_ns']/1e6)} ms。"
             f"Omega 有 {m['omega_zero_visits']}/{m['omega_turns']} 手新增 visits 为零。"
             f"实际提交过 GPU 行的 {m['omega_gpu_active']} 手，平均完成 {num(m['omega_active_rows'])} 行。"
             f"按全局每方每手均值相除，Kata/Omega 新增访问为 {num(m['fresh_ratio'],2)}×，根总量为 "
             f"{num(m['root_ratio'],2)}×，神经评估行为 {num(m['nn_ratio'],2)}×。")
    para("## 规则与执色")
    table(["预算", "Omega 分组", "局数", "胜–和–负", "实胜率 [95% CI]", "得分率 [95% CI]", "Elo [95% CI]"],
          [[ARMS[arm], label, s["n"], f"{s['w']}–{s['d']}–{s['l']}", f"{pct(s['win'])} [{span(s['win_ci'],pct)}]",
            f"{pct(s['score'])} [{span(s['score_ci'],pct)}]", f"{elo(s['elo'])} [{span(s['elo_ci'],elo)}]"]
           for arm in ARMS for label, s in data[arm]["results"].items() if label != "全部"])
    para("## 逐局棋谱")
    para("局号末尾 0 表示 Omega 执黑，1 表示执白。总手数含指定开局，计时、访问和神经行均只统计实际行棋。"
         "JSON 含双边逐手时间戳、完整搜索遥测和执色，PSQ 含逐手坐标与毫秒。")
    for arm in ARMS:
        para(f"### `{arm}`")
        records = []
        for g in arms[arm]:
            m = data[arm]["games"][f"{g['opening']}-{g['leg']}"]["moves"]
            records.append([game_link(arm,g)+" · "+game_link(arm,g,"psq"), "Standard" if g["rule"] == 1 else "Renju",
                "黑" if g["black"] == "omega" else "白", f"{result(g)} / {len(g['moves'])} / {g['reason']}",
                f"{num(m['omega_new'])} / {num(m['omega_root'])}", num(m["omega_wall_ms"]),
                f"{num(m['kata_new'])} / {num(m['kata_root'])}", f"{num(m['omega_rows'])} / {num(m['kata_rows'])}"])
        table(["局号", "规则", "Omega 执色", "局果 / 总手数 / 终局", "Omega 新增 / 根总", "Omega ms/手",
               "Kata 新增 / 根总", "Omega / Kata 神经行"], records)
    exhausted = next((g for g in arms[low] if g["reason"] == "no_legal_black"), None)
    if exhausted:
        g = exhausted
        e = data[low]["games"][f"{g['opening']}-{g['leg']}"]["position"]["exhausted_black_squares"]
        examples = "、".join(f"{coord(v['move'])}（{v['forbidden']}）" for v in e[:4])
        para(f"400 档的 {g['opening']}-{g['leg']} 在第 {len(g['moves'])} 手 {coord(g['moves'][-1])} 后结束。"
             f"尚余 {len(e)} 个空点，逐点试放黑棋均为禁手，包括 {examples}。独立裁判计白胜，实际落子的禁手违规数为零。"
             +game_link(low,g))
    para("## 1,800 访问组的关键局面")
    para("坐标 A1 对应协议 (0,0)，列按 A 至 O 连续排列。根上下界与护盾杀分来自 Omega 当手日志。"
         "成五窗口、一步双胜点、黑方防点禁手均由赛后棋盘检查。下表中的 Kata 估分取 Omega 胜概率加一半和棋概率，"
         "相邻两个 Kata 根隔着双方各一手，估分变化包含这两手。")
    table(["1,800 档棋局", "Omega 局果", "Kata/Omega 新增 visits", "棋谱或引擎当手证据", "Kata 估分变化最大的一段¹"],
          [[game_link(high,g), result(g), num(h["moves"]["fresh_ratio"],2)+"×", evidence_line(g, ev),
            (f"{swing[0]['ply']}→{swing[1]['ply']} 手，{pct(swing[0]['omega_estimate'])}→{pct(swing[1]['omega_estimate'])}"
             if swing else "—")] for g in arms[high]
           for h in [data[high]["games"][f"{g['opening']}-{g['leg']}"]] for ev in [h["position"]]
           for swing in [ev["best_rise"] if g["winner"] == "omega" else ev["worst_fall"]]])
    para("¹ Omega 胜局列最大上升，负局与和局列最大回落。逐盘数值用于定位复盘手数。")
    add_cases(para, arms[high], data[high], lambda g: game_link(high,g))
    m = data[high]["moves"]["features"]
    para(f"在高预算组的 Omega 日志中，F14 命中 {m['f14_hits']:,} 次，F15、F17 的根部直接证明分别为 "
         f"{m['f15_root']}、{m['f17_root']} 手，F20 实际融合护盾浅层先验 {m['f20_fused']} 手。"
         f"F22、F31 分别记录 {m['f22_pruned']:,}、{m['f31_pruned']:,} 次剪枝，F31 在根或内层节点记录 "
         f"{m['f31_wins']:,} 次胜证。F48 执行 {m['f48_checks']:,} 次检查，返回 {m['f48_wins']} 次根胜证、"
         f"{m['f48_defenses']} 次候选反证。护盾 `cpu_mate` 最终选着 {m['shield_mate_moves']} 手。"
         "F27 的 minimax 混合在搜索源码中可核对，当前遥测没有单独的 F27 贡献值。单个模块对胜率的因果增益仍需消融对照。"
         +link("冻结搜索实现", ROOT/"omega_gpu/v4/versions"/plan["release"]/"sources/omega_gpu/v4/search.cpp"))
    para("## 同开局、同执色改变对手预算")
    changes = Counter(1 if x>0 else -1 if x<0 else 0 for x in delta_values)
    para(f"将 Kata 的根预算从 400 提到 1,800，同开局同执色的 16 个对照中，Omega 有 {changes[1]} 局提高得分，"
         f"{changes[-1]} 局降低得分，{changes[0]} 局持平。平均得分变化 {100*difference:+.1f} 个百分点，"
         f"配对 95% 区间 {100*delta_ci[0]:+.1f} ～ {100*delta_ci[1]:+.1f} 个百分点。")
    table(["局号", "400 / 1,800 局果", "两谱首次分叉（400 / 1,800）"], [
        [f"{r['opening']}-{r['leg']}", f"{result(x)} / {result(y)}",
         (f"第 {v['ply']} 手 {v['player']}，{coord(v['moves'][0])} / {coord(v['moves'][1])}" if v else "相同落子序列")]
        for r,x,y in zip(aligned,arms[low],arms[high],strict=True) for v in [r["first_divergence"]]])
    kata_splits = [(r, x, y) for r, x, y in zip(aligned, arms[low], arms[high], strict=True)
                   if r["first_divergence"] and r["first_divergence"]["player"] == "kata"]
    if kata_splits:
        r, x, y = min(kata_splits, key=lambda pair: half_points(pair[2])-half_points(pair[1]))
        v = r["first_divergence"]
        t, u = [next(turn for turn in game["turns"] if turn["ply"] == v["ply"]) for game in (x, y)]
        para(f"{len(kata_splits)}/16 组同谱首先在 Kata 的回合分叉。以 {r['opening']}-{r['leg']} 为例，"
             f"第 {v['ply']} 手前两盘棋子及落子顺序完全相同。400 根访问时新增 {t['search']['visits']}、"
             f"选 {coord(t['move'])}，1,800 根访问时新增 {u['search']['visits']}、选 {coord(u['move'])}。"
             f"Omega 最终分别为{result(x)}、{result(y)}。两盘在分叉以后的搜索树和实钟着法会继续分化。"
             +game_link(low,x)+" · "+game_link(high,y))
    para("## 赛制、外推与复现")
    machine = read(out/"machine.json")
    gpu = next(a for a in machine["adapters"] if "B390" in a["Name"])
    zone = timezone(timedelta(hours=8))
    start = datetime.fromisoformat(arms[low][0]["started_utc"]).astimezone(zone)
    end = datetime.fromisoformat(arms[high][-1]["ended_utc"]).astimezone(zone)
    para(f"比赛记录起止为 {start:%Y-%m-%d %H:%M:%S} 至 {end:%Y-%m-%d %H:%M:%S}（UTC+8，含礼让等待）。"
         f"硬件为 {machine['cpu'][0]['Name']}、{gpu['Name']}，驱动 {gpu['DriverVersion']}，"
         f"Windows 构建 {machine['os']['BuildNumber']}。进程仅使用逻辑核 0–11。Omega 主进程使用冻结版指定的 "
         "8–11，护盾八线程使用 0–7，Kata 与控制器掩码为 4095。双方在 START 时顺序预热，每盘使用新进程。"
         "全场共用 Windows GPU 互斥量，出着按完整坐标收讫逐手串行，双方关闭思考对手时间的功能。"
         "冻结版 Omega 在返回坐标前等待已丢弃的设备请求结束，Kata 的整根搜索在工作线程结束后才返回。"
         "进程准入只读取后台优先级，遇到外部非 Idle 同名引擎时等待，检查间隔 15 秒。"
         "每盘核验两端 B390 启动回报、进程身份、掩码、冻结配置及护盾子进程。"
         +link("真机记录",out/"machine.json")+" · "+link("启动准入记录",out/"admission.jsonl"))
    if (out/"interruptions_before_supervisor.json").is_file():
        para("正式首局之前的一次启动检查在行棋前退出。S901 换色局的首次运行在第 16 手后失去控制进程，"
             "随后前序 v4 的 3 秒系列占用 B390。该系列释放后，S901 换色重赛完成。S902 首次启动在第二端预热和第一手之前退出，"
             "接下来前序 v4 的 5 秒系列占用 B390。已完成的棋局全部保留，未终局的尝试单列。"
             +link("两次中断清单",out/"interruptions_before_supervisor.json")+" · "+link("首次中断进度",out/"interrupted-S901-1.json"))
    failures = []
    for path in sorted((out / "attempts").glob("*/exit.json")):
        event = read(path)
        fixture = event["fixture"]
        last = event["last_confirmed_progress"]
        error_log = path.parent / "stderr.log"
        detail = error_log.read_text(encoding="utf8", errors="replace")
        reason = (f"Windows 拒绝替换进度文件（退出码 {event['exit_code']}）"
                  if "PermissionError: [WinError 5]" in detail and "progress.json.tmp" in detail
                  else f"控制进程退出（退出码 {event['exit_code']}）")
        evidence = link("退出记录", path)
        if detail.strip():
            evidence += " · " + link("错误日志", error_log)
        pending = path.parent / "uncommitted-progress.json"
        if pending.is_file():
            evidence += " · " + link(f"第 {read(pending)['ply']} 手临时摘要", pending)
        failures.append([f"{fixture[0]} / {fixture[1]}-{fixture[2]}" if fixture else "启动阶段",
                         last["ply"] if last else "—", event["completed_games"], reason, evidence])
    if failures:
        para("下列尝试在归档终局前中断。每次恢复均保留已有的终局棋谱，积分只计入完成的对局。")
        table(["中断对局", "最后已保存手数", "当时已完成局数", "中断原因", "记录"], failures)
    for name in checkpoints:
        checkpoint = read(out / name)
        last = checkpoint["last_incomplete_progress"]
        resumed_at = datetime.fromisoformat(checkpoint["utc"]).astimezone(zone)
        para(f"{resumed_at:%Y-%m-%d %H:%M:%S}（UTC+8）的恢复记录已有 {checkpoint['archived_games']} 局终局棋谱。"
             f"{last['arm']} 的 {last['opening']}-{last['leg']} 留有第 {last['ply']} 手的进度摘要，"
             "该局从原定开局按原执色重赛。"+link("该次断点与原始文件哈希", out/name))
    para("开局按原书顺序，在 Standard 和 Renju 各取前四个不同的 `mother` 值，逐个交换黑白。"
         "R904 重复了 R901 的母局 14，所以第四个 Renju 母开局取 R905（母局 21）。两档使用完全相同的开局和执色。"
         "Standard 双方恰五胜。Renju 白方五个及以上胜，黑方恰五优先，长连、四四和递归判定的真三三为禁手。"
         "当前 Gomocup 协议要求落子，依既有赛规在连珠黑方无合法落点时判白胜。另查满盘、坐标与重着。只以自然终局或真实超时决定战果。"
         f"离线裁判先通过 {len(audit['fixtures'])} 个规则夹具，涵盖递归真假三与共线双四，再重建每个棋盘及 Fischer 余额。"
         +link("开局原书",ROOT/"data/v3/balanced_official_100.json")+" · "+link("坐标裁判",ROOT/"scripts/replay.py")+
         " · [RIF 胜负与递归禁手条款 9.1–9.3](https://www.renju.net/rifrules/)")
    standard, renju = ([r for r in plan["openings"] if r["rule"] == rule] for rule in (1, 2))
    table(["Standard 局号 / 母局编号", "开局手序", "Renju 局号 / 母局编号", "开局手序"],
          [[f"{s['id']} / {s['mother']}", " ".join(map(coord, s["moves"])),
            f"{r['id']} / {r['mother']}", " ".join(map(coord, r["moves"]))] for s, r in zip(standard, renju, strict=True)])
    para("Omega 外钟从发送行棋指令前计至收到完整坐标，以单调高精度计时器计纳秒。初始 5,000 ms，每手合法回报后加 150 ms，"
         "编译、重置和 INFO 同步在钟外。Kata 使用上游 Graph-MCTS 的本地 OpenVINO 移植，带本地协议、连珠合法性和批处理适配。"
         "所要求的 `subtreeReuse=true` 由该端口内建的 `Search::makeMove` 实现，双方走子后均提升可用子树，局间清表。"
         "使用已有纯搜索档的八对称根、B8、双请求、FP16、cpuct 1.0 和 uncertainty 0.25，关闭根噪音，早晚选着温度均为零。"
         "为消除并行线程越过根访问上限的现象，搜索线程由配置的 16 改为 1，推理请求仍允许八对称根批处理。"
         "这确定了本场纯搜索对手，所有参数组合中的最强配置尚无对照试验结论。"
         "900 秒外部看门狗和约 899.92 秒内部搜索上限只用于察觉故障，逐手从遥测核准预算。"
         +link("纯搜索配置",ROOT/"omega_katagomo_ov/results/arc02-profile.json")+" · "
         +link("本地协议实现",ROOT/"omega_katagomo_ov/src/protocol.cpp")+" · "
         +link("上游子树提升与访问计数",ROOT/"omega_katagomo_ov/upstream/cpp/search/search.cpp"))
    para(f"冻结清单 SHA-256 为 `{plan['release']}`。B24 原始 ONNX 的 SHA-256 为 "
         "`92ec1e7cf101e41c128ec8b0093f6eec893ee5fa757730edeb619e5334c8147c`，与上游发布附件的 SHA-256 逐字相同。两方源自同一 "
         "gomoku20261004 检查点。Omega 使用自己的策略/价值图，Kata 使用完整五头图。运行清单保存了双方实际图、"
         "二进制、护盾、运行库和搜索参数的哈希。该版上游发布说明给出与前代的相对速度，未列同模型 4090 完整搜索的绝对 visits/s。"
         +link("比赛输入清单",out/"design.json")+" · "+link("原权重到策略/价值图的哈希",ROOT/"gpu_hybrid/results/cloud_model.json")+
         " · "+link("Omega 旋转位置编码转换",ROOT/"omega_gpu/v3/prepare_rope.py")+" · "+
         link("Kata 五头图转换",ROOT/"omega_katagomo_ov/prepare_models.py")+
         " · [上游附件哈希](https://github.com/hzyhhzy/KataGomo/releases/expanded_assets/gomoku20261004)"
         " · [上游版本说明](https://github.com/hzyhhzy/KataGomo/releases/tag/gomoku20261004)")
    high_new = data[high]["moves"]["kata_new"]
    para(f"若假设 4090 每秒可完成 8,000–10,000 次**新增**访问，1,800 次全新访问折合 180–225 ms。"
         f"本场高预算组每手实增 {num(high_new)} visits，若同样按常数速率折算，纯新增访问对应 "
         f"{num(high_new/10)}–{num(high_new/8)} ms。热根可以继承已有访问，"
         "Fischer 时钟也允许逐手改变用时。实际 4090 上还会受到搜索线程数、批次调度、TensorRT 数值和主机 CPU 的影响。"
         "本场实测的范围是 B390 实钟 Omega 对这两个根预算的战绩。以上 4090 用时均为按假设速率的折算。"
         +link("仓库中的 4090 预测方法",ROOT/"gpu_hybrid/project_cloud.py"))
    para("胜率按 W/N，得分率按 (W+0.5D)/N，Elo 按 400 log₁₀[s/(1−s)]。"
         "95% 区间在各规则内按母开局有放回重采样，保留换色局及跨档对应关系，穷举经验分布并取 2.5% 与 97.5% 分位数。"
         "四个固定母开局/规则限制了外推，组内同分时百分位区间会退化。"
         "若视母开局为独立观察，按每母得分限制在 [0,1] 的 Hoeffding 保守 95% 得分区间另为 "
         f"400 档 [{span(a['bounded_score_ci'],pct)}]、1,800 档 [{span(b['bounded_score_ci'],pct)}]。"
         "这些抽样区间均不能消除固定取书顺序带来的选样影响。")
    para("在项目根目录运行以下命令。第一条只读棋谱、验证已有封存并重新生成报告。第二条在工作目录创建新的重赛目录，"
         "执行与本次相同的串行比赛、复验和报告生成。对未完重赛使用相同的 `-OutDir` 可续跑已完成局。"
         "冻结输入和独立回放可逐字节校验，实钟和并行护盾会使重赛着法及耗时有所变化。")
    para("```powershell\npwsh -File .\\omega_gpu\\vs_4090_katagomo\\reproduce.ps1 -Mode Replay\n"
         "pwsh -File .\\omega_gpu\\vs_4090_katagomo\\reproduce.ps1 -Mode Match\n```")
    para(link("比赛脚本",HERE/"run.py")+" · "+link("独立复验",HERE/"verify.py")+" · "+
         link("配对统计与棋局分析",HERE/"game_analysis.py")+" · "+link("一键复现入口",HERE/"reproduce.ps1"))
    report.write_text("\n".join(lines), encoding="utf8")
    print(report)


def add_cases(para, games, data, game_link):
    midgame = []
    within = []
    for g in games:
        row = data["games"][f"{g['opening']}-{g['leg']}"]
        r = row["moves"]["fresh_ratio"]
        if r is not None and 5 <= r <= 7:
            within.append(g)
        q = row["position"]["quiet_midgame_fall"]
        if g["winner"] == "kata" and q:
            midgame.append((q[0]["omega_estimate"]-q[1]["omega_estimate"], g, q))
    records = Counter(result(g) for g in within)
    para(f"按每盘双方的实测新增访问均值相除，Kata 的每手新增访问在 **{len(within)}/16 局**达到 Omega 的 5 至 7 倍。"
         f"Omega 在这些局中 {records['胜']} 胜 {records['和']} 和 {records['负']} 负。其余对局的实际倍率见上表。")
    groups = [(r, outcome_name) for outcome_name in ("omega", None, "kata") for r in (2, 1)]
    for rule, winner in groups:
        cases = [g for g in games if g["rule"] == rule and g["winner"] == winner]
        if not cases:
            continue
        def evidence(g):
            return data["games"][f"{g['opening']}-{g['leg']}"]["position"]
        def selection(g):
            ev = evidence(g)
            if winner == "omega":
                return (bool(ev["foul_blocks"]), bool(ev["first_f48_win"]), bool(ev["root_f15_f17"]),
                        bool(ev["first_shield_mate"]), -(ev["min_kata"] or {"omega_estimate": 1})["omega_estimate"])
            if winner is None:
                return (bool(ev["first_defense"]), -(ev["min_kata"] or {"omega_estimate": 1})["omega_estimate"])
            decline = ev["worst_fall"]
            return (decline[0]["omega_estimate"]-decline[1]["omega_estimate"] if decline else 0,)
        g = max(cases, key=selection)
        ev = evidence(g)
        label = ("Renju" if rule == 2 else "Standard") + {"omega":" 赢棋", None:" 守和", "kata":" 失利"}[winner]
        text = [f"**{label}，{g['opening']}，Omega 执{'黑' if g['black']=='omega' else '白'}。**"]
        if winner == "omega":
            q = ev["min_kata"]
            if q:
                text.append(f"Kata 在第 {q['ply']} 手根给 Omega 的最低估分为 {pct(q['omega_estimate'])}。")
            for e, title in ((ev["first_f48_win"], "F48 根胜证"), (ev["root_f15_f17"], "根部直接战术证明"),
                             (ev["first_shield_mate"], "八线程护盾的杀着")):
                if e:
                    text.append(f"{point(e)} 出现{title}，Omega 这手新增 {e['visits']} 访问、实耗 {num(e['wall_ms'])} ms。")
                    break
        elif winner is None:
            q = ev["min_kata"]
            if q:
                text.append(f"第 {q['ply']} 手 Kata 根给 Omega 的估分最低为 {pct(q['omega_estimate'])}。")
            e = ev["first_defense"]
            if e:
                text.append(f"{point(e)} 的防守记录为 `{e['reason']}`，F48 当手排除 {e['f48_vetoes']} 个候选。")
        else:
            decline = ev["worst_fall"]
            if decline:
                x, y = decline
                intervening = [t for t in g["turns"] if x["ply"] < t["ply"] < y["ply"]]
                text.append(f"Kata 第 {x['ply']} 手从自己的根选 {coord(x['move'])}，"
                            f"其后 Omega 应 {coord(intervening[0]['move'])}，下一 Kata 根给 Omega 的估分由 "
                            f"{pct(x['omega_estimate'])} 降至 {pct(y['omega_estimate'])}。")
        if ev["winning_segment"]:
            text.append("终盘成线 " + "–".join(ev["winning_segment"]) + "。")
        else:
            text.append(f"实际终局为 {g['reason']}，全谱 {len(g['moves'])} 手。")
        text.append(game_link(g))
        para("".join(text))
    if midgame:
        drop, g, (a, b) = max(midgame, key=lambda v: v[0])
        if drop > 0:
            middle = next(t for t in g["turns"] if t["ply"] == a["ply"]+1)
            para(f"**中盘判断。** 在 Omega 负局中筛选第 21–80 手、连续三次轮到行棋时双方均无一步成五点的局面，"
                 f"最大估分回落出现在 {g['opening']}-{g['leg']}。Kata 第 {a['ply']} 手 {coord(a['move'])}，"
                 f"Omega 应 {coord(middle['move'])}，Kata 第 {b['ply']} 手续 {coord(b['move'])}。"
                 f"两个 Kata 根均搜到 1,800 访问，对 Omega 的估分从 {pct(a['omega_estimate'])} 降至 "
                 f"{pct(b['omega_estimate'])}。这定位了双方局面判断分化的一段，增加访问对该变化的独立贡献尚未做同根消融。"
                 +game_link(g))
    certificates = [(g, data["games"][f"{g['opening']}-{g['leg']}"]["position"]["independent_vcf"]) for g in games]
    certificates = [(g, c) for g, c in certificates if c]
    if certificates:
        g, c = max(certificates, key=lambda pair: pair[1]["max_plies"])
        variations = []
        for gain, block, other, kind in c["steps"]:
            if kind == 1:
                variations.append(f"攻 {coord(gain)}，唯一挡点 {coord(block)}")
            elif kind == 2:
                variations.append(f"攻 {coord(gain)}，成五点 {coord(block)} 和 {coord(other)}")
            elif kind == 3:
                variations.append(f"攻 {coord(gain)}，唯一挡点 {coord(block)} 为黑禁手")
            else:
                variations.append(f"{coord(gain)} 成五")
        who = "Omega" if g["winner"] == "omega" else "Kata"
        para(f"**可独立复算的连续冲四。** 高预算组有 {len(certificates)} 局在实战胜方的落点上找到强制证书。"
             f"其中一条较长证书始于 {g['opening']}-{g['leg']}，{who} {point(c)}。"
             + "，随后".join(variations)
             + f"。逐层复查了 {c['checked_legal_defenses']} 个合法防守分支，可证胜方至多 {c['max_plies']} 个半手内取胜。"
             "证书起手取自实战，后续列的是应对唯一防点的证明变化。搜索每起手最多尝试 1,024 个攻击节点、五次攻击，"
             "未搜到证书的局面保持未知。"+game_link(g))
    foul_count = sum(bool(data["games"][f"{g['opening']}-{g['leg']}"]["position"]["foul_blocks"]) for g in games)
    para(f"对每个连珠白着后的位置穷查，找到 **{foul_count} 局**出现“白方只有一个一步胜点、黑方无一步胜、"
         "黑落该唯一防点会犯禁”的可核实逼禁。此项只覆盖一步可证的逼禁，深层强杀仍以具体求解遥测和实战着序为依据。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE/"measured")
    render(parser.parse_args().out.resolve())
