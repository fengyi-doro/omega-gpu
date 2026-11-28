"""Publication figures from adjudicated receipts and the archived numerical gate."""
from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path
import shutil
from xml.etree import ElementTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.ticker import PercentFormatter
import numpy as np
from PIL import Image

from controller import HERE, RESULTS, read, save

OUT = HERE / "paper_figures"
MIRROR = Path("C:/Users/43585/.gemini/antigravity/brain/a7b80338-8731-47f7-8ad8-0d6e26fb2405/paper_figures")
ARC = HERE.parent / "vs_4090_katagomo/measured/same_card_v400"
FROZEN = HERE.parent / "v4/evidence/gpu_gate.json"
DIRECT_ARC = HERE.parents[1] / "omega_katagomo_ov/results/arc02-performance.json"
DIRECTORIES = {"B": "B_ablated_totalcap300", "B_fixed": "B_fixed", "A_fair": "A_fair", "A": "A_raw_katatimeout"}
GROUPS = ("B", "B_fixed", "A_fair", "Arc")
LABELS = ("L4 · B_ablated", "L4 · B_fixed", "L4 · A_fair", "Arc · same_card_v400")
COLORS = ("#536472", "#0072B2", "#CC5911", "#17846B")
LETTERS = "ABCDEFGHJKLMNOP"
NAMES = ("fig1_ablation_and_head2head", "fig2_subtree_reuse_distribution",
         "fig3_hardware_throughput_parity", "fig4_representative_board")
TERMINALS = {"five", "five_or_more", "full_board", "no_legal_black"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dataset():
    replay = read(RESULTS/"replay_corrected.json")
    if replay["errors"]:
        raise ValueError(replay["errors"])
    groups = defaultdict(list)
    for rec in replay["games"]:
        path = RESULTS/DIRECTORIES[rec["arm"]]/(rec["game"]+".json")
        if sha(path) != rec["json_sha256"] or sha(path.with_suffix(".psq")) != rec["psq_sha256"]:
            raise ValueError(f"Replay is stale: {path}")
        groups[rec["arm"]].append(read(path))
    for path in sorted(ARC.glob("[SR]*-?.json")):
        groups["Arc"].append(read(path))
    if len(groups["Arc"]) != 16 or any(g["reason"] not in TERMINALS for g in groups["Arc"]):
        raise ValueError("Frozen Arc baseline differs")
    return groups


def wdl(games):
    wins = sum(g["winner"] == "omega" for g in games)
    draws = sum(g["winner"] is None for g in games)
    return wins, draws, len(games)-wins-draws


def intervals(games):
    n = len(games)
    if not n:
        return []
    cl = Counter((g["rule"],g["mother"]) for g in games)
    half = math.sqrt(math.log(40)*sum((k/n)**2 for k in cl.values())/2)
    w, d, _ = wdl(games)
    return [(p, max(0, p-half), min(1, p+half)) for p in (w/n, (w+.5*d)/n, d/n)]


def omega_turns(g):
    return [t for t in g["turns"] if t["engine"] == "omega" and t["placed"]]


def measure(t, key):
    s = t["search"]
    return s["visits"]+s["reused"] if key == "effective" else s[key]


def ablation_pairs(groups):
    fixed={(g["opening"],g["leg"]):g for g in groups["B_fixed"]}
    pairs=[]
    for game in groups["B"]:
        match=fixed.get((game["opening"],game["leg"]))
        if match is not None:
            pairs.append((game,match))
    return pairs


def title(ax, letter, name):
    ax.set_title(f"{letter}   {name}", loc="left", fontweight="bold", pad=10, fontsize=11)


def style():
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "axes.labelsize":9,
        "axes.spines.right":False, "axes.spines.top":False, "axes.edgecolor":"#77818A",
        "axes.labelcolor":"#263847", "text.color":"#1F3040", "xtick.color":"#354857", "ytick.color":"#354857",
        "axes.axisbelow":True, "grid.color":"#DBE1E5", "grid.linewidth":.6, "legend.frameon":False,
        "figure.facecolor":"white", "savefig.facecolor":"white", "svg.fonttype":"path",
        "svg.hashsalt":"omega-gomoku-study", "axes.unicode_minus":True})


def overview(groups):
    fig, axes = plt.subplots(1, 3, figsize=(9.5,4.1), sharey=True)
    fig.subplots_adjust(left=.245, right=.975, top=.79, bottom=.30, wspace=.17)
    for m, (ax, metric) in enumerate(zip(axes,("Win rate", "Score rate", "Draw rate"))):
        title(ax, "ABC"[m], metric)
        for i, group in enumerate(GROUPS):
            gs = groups[group]
            if not gs:
                ax.text(.5, i, "Pending", va="center", ha="center", color="#697780")
                continue
            p, lo, hi = intervals(gs)[m]
            ax.errorbar(p,i,xerr=[[p-lo],[hi-p]],fmt="o",color=COLORS[i],ms=6,capsize=3,lw=1.5,zorder=3)
            ax.annotate(f"{p:.1%}", (p,i), xytext=(0,7), textcoords="offset points", ha="center", fontsize=8)
        ax.set(xlim=(-.09,1.09),xticks=[0,.5,1],ylim=(3.45,-.65))
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.grid(axis="x")
    axes[0].set_yticks(range(4),[f"{label}  (n={len(groups[k])})" for label,k in zip(LABELS,GROUPS)])
    fig.suptitle("Omega versus KataGomo across four playing conditions",x=.03, y=.98, ha="left",fontweight="bold",fontsize=14)
    caption="Omega perspective. Score = win + ½ draw. Bars show 95% bounds clustered by mother opening."
    pairs=ablation_pairs(groups)
    if pairs:
        ablated,fixed=zip(*pairs)
        caption += (f"\nOn {len(pairs)} matched opening/colour starts, capped and full-reuse scores are "
                    f"{intervals(ablated)[1][0]:.1%} and {intervals(fixed)[1][0]:.1%}. Omega's clock also changes.")
    corrected = groups["B_fixed"] + groups["A_fair"]
    invalid = sum(g["reason"]=="illegal_coordinate" for g in corrected)
    flags = sum(g["reason"]=="time" for g in corrected)
    if invalid or flags:
        caption += f"\nB_fixed and A_fair include {invalid} invalid-coordinate forfeits and {flags} clock forfeits."
    fig.text(.03,.045,caption,fontsize=8.5)
    return fig


def paired_phase_means(pairs, key, low, high):
    by_opening = defaultdict(list)
    for ablated, fixed in pairs:
        samples = [[measure(t,key) for t in omega_turns(g) if low <= t["ply"] <= high]
                   for g in (ablated,fixed)]
        if all(samples):
            by_opening[(ablated["rule"],ablated["mother"])].append([np.mean(s) for s in samples])
    return np.array([np.mean(v,axis=0) for _,v in sorted(by_opening.items())])


def reuse_plot(groups):
    fig, axes = plt.subplots(2,2,figsize=(9.1,6.5))
    fig.subplots_adjust(left=.09,right=.98,top=.88,bottom=.165,hspace=.57,wspace=.24)
    maxply = max(len(g["moves"]) for a in ("B","B_fixed") for g in groups[a])
    pairs = ablation_pairs(groups)
    rng = np.random.default_rng(902)
    for j, (key, label) in enumerate((("effective","Effective root visits"),("reused","Inherited root visits"))):
        ax = axes[0,j]
        vals = [[measure(t,key) for g in groups[a] for t in omega_turns(g)] for a in ("B","B_fixed")]
        maximum = max([1]+[max(v) for v in vals if v])
        upper = 10 ** math.ceil(math.log10(maximum+1))
        bins = np.linspace(0,math.log10(upper+1),27)
        for i,v in enumerate(vals):
            if v:
                counts, _ = np.histogram(np.log10(1+np.array(v)),bins=bins)
                ax.stairs(counts/len(v),bins,color=COLORS[i],linewidth=1.8,linestyle=("--","-")[i],
                          label=f"{('Capped','Full reuse')[i]} · {len(v):,} turns")
        if key=="effective":
            ax.axvline(math.log10(301),color="#A56A21",alpha=.75,lw=.9,ls=":")
        ticks=[v for v in [0,1,10,100,300,1000,10000] if v <= upper]
        ax.set_xticks(np.log10(1+np.array(ticks)),[f"{v:,}" for v in ticks])
        title(ax,"AB"[j],label)
        ax.set(xlabel="Visits per Omega turn · log(1 + visits)",ylabel="Fraction of turns")
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.grid(axis="y"); ax.legend(fontsize=8,loc="upper left")
        ax = axes[1,j]
        x=[]; means=[]; intervals_by_bin=[]
        for low in range(1,maxply+1,10):
            values=paired_phase_means(pairs,key,low,low+9)
            if len(values)<2:
                continue
            sample=values[rng.integers(len(values),size=(3000,len(values)))].mean(axis=1)
            x.append(low+4.5)
            means.append(values.mean(axis=0))
            intervals_by_bin.append(np.quantile(sample,[.025,.975],axis=0))
        if x:
            for i in range(2):
                lo,hi=np.array(intervals_by_bin)[:,:,i].T
                ax.fill_between(x,lo,hi,color=COLORS[i],alpha=.13,linewidth=0)
                ax.plot(x,np.array(means)[:,i],marker=("s","o")[i],ms=3,lw=1.5,ls=("--","-")[i],color=COLORS[i])
        if key=="effective":
            ax.axhline(300,color="#A56A21",lw=.9,ls=":")
        title(ax,"CD"[j],label+" by game phase")
        ax.set(xlabel="Ply from start · 10-ply bins",ylabel="Mean visits",ylim=(0,None),xlim=(0,max(x,default=15)+6))
        ax.grid(axis="y")
    fig.suptitle("Subtree inheritance through the game",x=.025,y=.986,ha="left",fontweight="bold",fontsize=14)
    fig.text(.025,.038,"Top panels include every placed Omega turn. Lower panels match opening and colour and require both games to reach each bin.\n"
        "Bands show 95% paired opening-bootstrap intervals for bins with ≥2 mother openings. Dotted lines mark 300 effective visits.",fontsize=8)
    return fig


def numerical_samples(gate):
    frozen = read(FROZEN)["numeric"]
    direct = read(DIRECT_ARC)["accuracy"]["8"]["comparison"]["rows"]
    samples = {}
    keys = [(rule, p["game"], p["ply"], p["symmetry"])
            for rule in (1, 2) for p in frozen[str(rule)]["1"]["positions"][1::2]]
    if len(keys) != len(set(keys)) or len(keys) != 32 or len(direct) != 20:
        raise ValueError("Unexpected numerical corpus")
    for name, model in gate["results"].items():
        rows = model["rows"]
        if [(r["rule"],r["game"],r["ply"],r["symmetry"]) for r in rows] != keys:
            raise ValueError(f"Numerical positions differ from the frozen corpus for {name}")
        anchor, bounds, paired = [], [], []
        for r in rows:
            baseline = frozen[str(r["rule"])]["1"]["fp16"]
            if baseline["n"] != baseline["policy_top1"] or r["arc_anchor_bound"] != baseline["wdl_max_abs_probability"]:
                raise ValueError("Frozen Arc reference differs")
            error = float(np.max(np.abs(np.array(r["cuda_wdl"])-r["fp32_wdl"])))
            bound = error + r["arc_anchor_bound"]
            if not math.isclose(bound, r["wdl_abs_upper_bound"], abs_tol=1e-12):
                raise ValueError("Arc–L4 bound differs")
            anchor.append(error)
            bounds.append(bound)
        for r, archive in zip(model["direct_rows"], direct, strict=True):
            if (r["game"],r["rule"],r["ply"],r["ov_top1"],r["ov_wdl"]) != (
                    archive["game"],archive["rule"],archive["ply"],archive["top1_b"],archive["wdl_b"]):
                raise ValueError("Direct Arc probability vector differs")
            error = float(np.max(np.abs(np.array(r["cuda_wdl"])-r["ov_wdl"])))
            if not math.isclose(error, r["wdl_max_abs"], abs_tol=1e-12):
                raise ValueError("Direct Arc–L4 error differs")
            paired.append(error)
        if (sum(r["cuda_top1"]==r["archived_ov_top1"] for r in rows) != model["top1"] or
                sum(r["cuda_top1"]==r["ov_top1"] for r in model["direct_rows"]) != model["direct_top1"]):
            raise ValueError("Legal policy agreement differs")
        samples[name] = dict(fp32=anchor, arc_bound=bounds, arc_direct=paired)
    return samples


def hardware(gate, samples):
    models=gate["results"]
    fig,(a,b,c)=plt.subplots(1,3,figsize=(11,4.1),gridspec_kw={"width_ratios":[1,1.12,1.05]})
    fig.subplots_adjust(left=.112,right=.975,bottom=.265,top=.79,wspace=.38)
    rates=[read(FROZEN)["raw_evals_per_s"],models["omega"]["evals_per_second"],models["kata"]["evals_per_second"]]
    a.barh([2,1,0],rates,color=[COLORS[3],COLORS[1],COLORS[2]],height=.5)
    a.set_yticks([2,1,0],["Arc · Omega\nOpenVINO", "L4 · Omega\nORT CUDA","L4 · KataGomo\nORT CUDA"])
    for i,r in zip([2,1,0],rates):
        a.text(r+22,i,f"{r:.1f}",va="center",fontsize=9)
    a.set(xlim=(0,max(rates)*1.24),xlabel="Network evaluations / second")
    title(a,"A","FP16 throughput · batch 8");a.grid(axis="x")
    extent = {b: 104*max(max(s["arc_bound"]) for s in samples.values()),
              c: 104*max(max(s["arc_direct"]) for s in samples.values())}
    for name,label,color in (("omega","Omega",COLORS[1]),("kata","KataGomo",COLORS[2])):
        anchor,bounds,direct=(samples[name][k] for k in ("fp32","arc_bound","arc_direct"))
        for ax,values,ls,legend in ((b,anchor,"-",label+" · FP32"),(b,bounds,"--",label+" · bound"),(c,direct,"-",label)):
            v=np.sort(values)*100
            ax.step(np.r_[0,v,extent[ax]],np.r_[np.arange(len(v)+1)/len(v),1],
                    where="post",color=color,ls=ls,lw=1.65,label=legend)
    for ax in (b,c):
        ax.set(xlim=(0,extent[ax]),xlabel="Max W/D/L error (percentage points)",ylim=(0,1.04))
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.grid(axis="y");ax.legend(fontsize=7.2,loc="lower right")
    title(b,"B","Frozen positions · n = 32")
    title(c,"C","Direct Arc–L4 pairs · n = 20")
    fig.suptitle("Inference speed and cross-backend agreement",x=.025,y=.985,ha="left",fontweight="bold",fontsize=14)
    fig.text(.025,.055,f"Legal Top-1 on the frozen set: Omega {models['omega']['top1']}/32, KataGomo {models['kata']['top1']}/32. "
             "Curves show the cumulative fraction of positions.\nPanel B compares L4 with the shared FP32 reference (solid) and bounds the Arc–L4 difference (dashed). "
             "Panel C uses archived Arc probability vectors.",fontsize=8)
    return fig


def coord(p):
    return LETTERS[p%15]+str(15-p//15)


def representative(groups):
    pool=[g for k in ("B_fixed","A_fair") for g in groups[k] if g["reason"] in ("five","five_or_more")]
    def suggested(g):
        return [t for t in omega_turns(g) if t["search"]["cpu_move"]>=0 and t["search"]["cpu_depth"]>0 and t["search"]["visits"]>0]
    pool=[g for g in pool if suggested(g)]
    if not pool:
        raise ValueError("No independently replayed five with dual-engine telemetry")
    g=next((g for g in pool if (g["arm"],g["opening"],g["leg"],g["winner"]) ==
            ("B_fixed","S901",1,"omega")),None)
    if g is None:
        g=min(pool,key=lambda g:(g["winner"]!="omega",g["arm"]!="B_fixed",len(g["moves"]),g["opening"],g["leg"]))
    turns=suggested(g)
    t=max((v for v in turns if v["ply"]<len(g["moves"])),key=lambda v:measure(v,"effective"),default=turns[-1])
    s=t["search"];end=g["moves"][-1]
    return g,t,dict(arm=g["arm"],game=f"{g['opening']}-{g['leg']}",terminal_ply=len(g["moves"]),
                    winning_move=coord(end),annotated_omega_ply=t["ply"],omega_move=coord(t["move"]),
                    root_value=s["value"],effective=measure(t,"effective"),reused=s["reused"],
                    cpu_move=coord(s["cpu_move"]),cpu_depth=s["cpu_depth"],cpu_score=s["cpu_score"],cpu_mate=s["cpu_mate"])


def board(groups):
    g,t,rec=representative(groups)
    mate = next((v for v in omega_turns(g) if v["search"]["reason"]=="cpu_mate"
                 and v["move"]==v["search"]["cpu_move"] and v["search"]["cpu_mate"]>0), None)
    if mate:
        rec["first_shield_mate"]=dict(ply=mate["ply"],move=coord(mate["move"]),depth=mate["search"]["cpu_depth"])
    fig,(ax,side)=plt.subplots(1,2,figsize=(8.9,5.8),gridspec_kw={"width_ratios":[1.65,.95]})
    fig.subplots_adjust(left=.065,right=.985,bottom=.09,top=.87,wspace=.12)
    ax.set(aspect="equal",xlim=(-.58,14.58),ylim=(14.58,-.58),facecolor="#F6F2E8")
    ax.set_xticks(range(15),list(LETTERS));ax.set_yticks(range(15),list(range(15,0,-1)))
    ax.tick_params(length=0,labelsize=8);ax.grid(color="#A69F8D",lw=.55);ax.set_axisbelow(True)
    for x in (3,7,11):
        for y in (3,7,11):
            ax.plot(x,y,".",color="#827A6A",ms=3,zorder=2)
    end = g["moves"][-1]
    winning_side = (len(g["moves"])-1) % 2
    stones = set(g["moves"][winning_side::2])
    lines = []
    highlighted = set()
    for dx,dy in ((1,0),(0,1),(1,1),(1,-1)):
        ends=[]
        for sign in (-1,1):
            x,y=end%15,end//15
            while 0<=x+sign*dx<15 and 0<=y+sign*dy<15 and (x+sign*dx)+15*(y+sign*dy) in stones:
                x,y=x+sign*dx,y+sign*dy
            ends.append((x,y))
        length=max(abs(ends[1][0]-ends[0][0]),abs(ends[1][1]-ends[0][1]))+1
        if length==5 or (g["rule"]==2 and g["winner"]==g["white"] and length>5):
            lines.append([coord(x+15*y) for x,y in ends])
            x,y = ends[0]
            highlighted.update(x+i*dx+15*(y+i*dy) for i in range(length))
            ax.plot(*zip(*ends),lw=9,color=COLORS[2],alpha=.6,solid_capstyle="round",zorder=2.5)
    if not lines:
        raise ValueError("Terminal stone has no winning line")
    rec["winning_lines"]=lines
    for k,p in enumerate(g["moves"],1):
        x,y=p%15,p//15
        ax.add_patch(Circle((x,y),.43,facecolor="#263540" if k%2 else "#FFFFFF",edgecolor="#263540",lw=.7,zorder=3))
        ax.text(x,y,str(k),ha="center",va="center",color="white" if k%2 else "#172936",fontsize=6.6 if k<100 else 5.4,zorder=5)
        if p in highlighted:
            ax.add_patch(Circle((x,y),.435,fill=False,edgecolor=COLORS[2],lw=1.05,zorder=4))
        if k in (len(g["moves"]),t["ply"]):
            ax.add_patch(Circle((x,y),.48,fill=False,edgecolor=COLORS[2] if k==len(g["moves"]) else COLORS[1],lw=2,zorder=4))
        if mate and k==mate["ply"]:
            ax.add_patch(Circle((x,y),.48,fill=False,edgecolor=COLORS[3],lw=2,zorder=4))
    ax.spines[:].set_visible(False)
    side.axis("off")
    side.text(0,.97,f"{rec['arm']}  ·  {rec['game']}\n{'Standard' if g['rule']==1 else 'Renju'}",va="top",weight="bold",fontsize=12,transform=side.transAxes)
    engines={"omega":"Omega","kata":"KataGomo"}
    side.text(0,.83,f"Black  {engines[g['black']]}     White  {engines[g['white']]}",transform=side.transAxes)
    side.text(0,.73,"Game-ending move",color=COLORS[2],weight="bold",fontsize=11,transform=side.transAxes)
    spans=", ".join("–".join(line) for line in lines)
    side.text(0,.66,f"{g['winner'].title()}  ·  {rec['winning_move']}  ·  ply {rec['terminal_ply']}\nWinning line   {spans}",va="top",linespacing=1.45,transform=side.transAxes)
    side.text(0,.5,"Omega search snapshot",color=COLORS[1],weight="bold",fontsize=11,transform=side.transAxes)
    side.text(0,.43,f"Ply {t['ply']}  ·  played {rec['omega_move']}\n"
              f"MCTS root mean   {rec['root_value']:+.3f}\nEffective / inherited   {rec['effective']} / {rec['reused']}\n"
              f"Rapfi suggestion   {rec['cpu_move']}\nShield depth   {rec['cpu_depth']}\nShield score   {rec['cpu_score']:+d}",
              va="top",linespacing=1.6,transform=side.transAxes)
    if mate:
        mark=rec["first_shield_mate"]
        side.text(0,.13,"First played Rapfi mate call",color=COLORS[3],weight="bold",fontsize=10,transform=side.transAxes)
        side.text(0,.075,f"Ply {mark['ply']}  ·  {mark['move']}  ·  depth {mark['depth']}",transform=side.transAxes)
    title_text="Omega defeats KataGomo at 1,800 visits per move" if g["arm"]=="B_fixed" and g["winner"]=="omega" else "A verified five-in-a-row finish"
    fig.suptitle(title_text,x=.035,y=.972,ha="left",fontsize=14,fontweight="bold")
    fig.text(.035,.028,"Stones are numbered in play order, including the book opening. The MCTS value and the Rapfi score use different scales.",fontsize=8)
    return fig,rec


def main():
    style()
    groups=dataset()
    gate=read(RESULTS/"gate.json")["data"]
    samples=numerical_samples(gate)
    OUT.mkdir(exist_ok=True);MIRROR.mkdir(exist_ok=True,parents=True)
    builders=[lambda:overview(groups),lambda:reuse_plot(groups),lambda:hardware(gate,samples)]
    record=None
    if any(g["reason"] in ("five","five_or_more") for a in ("B_fixed","A_fair") for g in groups[a]):
        fig4,record=board(groups)
        builders.append(lambda:fig4)
    files={}
    formats={}
    for name,builder in zip(NAMES,builders):
        fig=builder()
        for ext in ("png","svg"):
            p=OUT/f"{name}.{ext}"
            fig.savefig(p,dpi=300,metadata={"Date":None} if ext=="svg" else {"Software":"Matplotlib"})
            q=MIRROR/p.name
            shutil.copyfile(p,q)
            if sha(p)!=sha(q):
                raise IOError(q)
            if ext=="png":
                with Image.open(p) as png:
                    dpi=png.info["dpi"]
                    if any(abs(v-300)>.05 for v in dpi):
                        raise ValueError(f"Unexpected print resolution in {p}: {dpi}")
                    formats[p.name]=dict(pixels=list(png.size),dpi=list(dpi))
            else:
                svg=ElementTree.parse(p).getroot()
                if svg.find(".//{*}image") is not None or svg.find(".//{*}path") is None:
                    raise ValueError(f"Expected pure vector artwork: {p}")
                formats[p.name]=dict(viewBox=svg.attrib["viewBox"],vector=True)
            files[p.name]=sha(p)
        plt.close(fig)
    save(RESULTS/"paper_figure_sources.json",dict(files=files,formats=formats,representative=record,
        game_counts={k:len(groups[k]) for k in GROUPS},
        replay_sha256=sha(RESULTS/"replay_corrected.json"), gate_sha256=sha(RESULTS/"gate.json"),
        arc_gate_sha256=sha(FROZEN),direct_arc_sha256=sha(DIRECT_ARC),
        numeric_quantiles={m:{k:dict(zip(("median","p95","max"),np.quantile(v,[.5,.95,1]).tolist()))
                              for k,v in errors.items()} for m,errors in samples.items()},
        arc_games={p.name:sha(p) for p in sorted(ARC.glob("[SR]*-?.json"))},
        mirror=str(MIRROR)))
    print(f"{len(files)} source-verified files in {OUT} and {MIRROR}")


if __name__=="__main__":
    main()
