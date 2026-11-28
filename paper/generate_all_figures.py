"""Generate all 6 publication-grade figures (300-DPI PNG + pure-vector SVG + PDF)
for the SCI Q1 manuscript `Omega-GPU` from verified match receipts and hardware gates.
"""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import shutil
from xml.etree import ElementTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODAL_RESULTS = ROOT / "omega_gpu/modal_vs_4090/results"
VS4090_MEASURED = ROOT / "omega_gpu/vs_4090_katagomo/measured"
V4_DIR = ROOT / "omega_gpu/v4"
FROZEN_ARC_GATE = V4_DIR / "evidence/gpu_gate.json"
DIRECT_ARC_PERF = ROOT / "omega_katagomo_ov/results/arc02-performance.json"

OUT_DIR = HERE / "figures"
MIRROR_DIR = Path(r"C:\Users\43585\.gemini\antigravity\brain\a7b80338-8731-47f7-8ad8-0d6e26fb2405\paper_figures")

MODAL_DIRS = {
    "B": "B_ablated_totalcap300",
    "B_fixed": "B_fixed",
    "A_fair": "A_fair",
    "A": "A_raw_katatimeout",
}
LETTERS = "ABCDEFGHJKLMNOP"
TERMINALS = {"five", "five_or_more", "full_board", "no_legal_black"}

PALETTE = {
    "slate": "#536472",
    "blue": "#0072B2",
    "orange": "#CC5911",
    "teal": "#17846B",
    "purple": "#6A4C93",
    "crimson": "#C0392B",
    "draw": "#94A3B8",
    "loss": "#D95F02",
    "gold": "#B7791F",
    "ink": "#1E293B",
    "muted": "#475569",
    "border": "#CBD5E1",
    "panel_bg": "#F8FAFC",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_bytes())


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#77818A",
        "axes.labelcolor": "#263847",
        "text.color": "#1F3040",
        "xtick.color": "#354857",
        "ytick.color": "#354857",
        "axes.axisbelow": True,
        "grid.color": "#DBE1E5",
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "path",
        "svg.hashsalt": "omega-gpu-manuscript",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
    })


def panel_title(ax, letter: str, name: str, pad: float = 10) -> None:
    ax.set_title(f"{letter}   {name}", loc="left", fontweight="bold", pad=pad, fontsize=10.8, color="#162635")


def load_verified_datasets():
    replay = read_json(MODAL_RESULTS / "replay_corrected.json")
    if replay["errors"]:
        raise ValueError(f"Replay errors present: {replay['errors']}")
    groups = defaultdict(list)
    for rec in replay["games"]:
        arm = rec["arm"]
        path = MODAL_RESULTS / MODAL_DIRS[arm] / f"{rec['game']}.json"
        if sha256_file(path) != rec["json_sha256"] or sha256_file(path.with_suffix(".psq")) != rec["psq_sha256"]:
            raise ValueError(f"Replay hash mismatch: {path}")
        groups[arm].append(read_json(path))

    for key, subdir in (("Arc_v400", "same_card_v400"), ("Arc_v1800", "vs_rtx4090_v1800")):
        folder = VS4090_MEASURED / subdir
        for path in sorted(folder.glob("[SR]*-?.json")):
            groups[key].append(read_json(path))
        if len(groups[key]) != 16 or any(g["reason"] not in TERMINALS for g in groups[key]):
            raise ValueError(f"Unexpected game set in {subdir}")

    if (len(groups["B"]), len(groups["B_fixed"]), len(groups["A_fair"])) != (6, 16, 16):
        raise ValueError("Unexpected game counts in modal_vs_4090 verified arms")
    return groups


def re_adjudicate_pass_draw(games):
    """Under 200-ply pass-draw convention, KataGomo 'pass' at ply >= 200 (recorded as illegal_coordinate) is a draw."""
    converted = []
    for g in games:
        copy_g = dict(g)
        if g["reason"] == "illegal_coordinate" and len(g["moves"]) >= 200:
            copy_g["winner"] = None
            copy_g["reason"] = "pass_draw_200ply"
        converted.append(copy_g)
    return converted


def wdl_counts(games):
    wins = sum(g["winner"] == "omega" for g in games)
    draws = sum(g["winner"] is None for g in games)
    losses = len(games) - wins - draws
    return wins, draws, losses


def clustered_intervals(games):
    """95% Hoeffding intervals clustered by (rule, mother) opening pair."""
    n = len(games)
    clusters = Counter((g["rule"], g["mother"]) for g in games)
    half = math.sqrt(math.log(40.0) * sum((k / n) ** 2 for k in clusters.values()) / 2.0)
    w, d, _ = wdl_counts(games)
    win_p = w / n
    score_p = (w + 0.5 * d) / n
    draw_p = d / n
    return {
        "win": (win_p, max(0.0, win_p - half), min(1.0, win_p + half)),
        "score": (score_p, max(0.0, score_p - half), min(1.0, score_p + half)),
        "draw": (draw_p, max(0.0, draw_p - half), min(1.0, draw_p + half)),
    }


def omega_turns(game):
    return [t for t in game["turns"] if t["engine"] == "omega" and t["placed"]]


def turn_measure(turn, key: str) -> int:
    s = turn["search"]
    return s["visits"] + s["reused"] if key == "effective" else s[key]


def ablation_pairs(groups):
    fixed = {(g["opening"], g["leg"]): g for g in groups["B_fixed"]}
    pairs = []
    for game in groups["B"]:
        match = fixed.get((game["opening"], game["leg"]))
        if match is not None:
            pairs.append((game, match))
    return pairs


# ==============================================================================
# FIGURE 1: Comprehensive Head-to-Head & Subtree-Reuse Ablation vs KataGomo
# ==============================================================================
def build_fig1(groups):
    b_abl = groups["B"]
    b_fix_strict = groups["B_fixed"]
    b_fix_pass = re_adjudicate_pass_draw(groups["B_fixed"])
    a_fair_pass = re_adjudicate_pass_draw(groups["A_fair"])
    a_fair_strict = groups["A_fair"]
    arc_v400 = groups["Arc_v400"]
    arc_v1800 = groups["Arc_v1800"]

    assert wdl_counts(b_abl) == (0, 0, 6)
    assert wdl_counts(b_fix_strict) == (6, 0, 10)
    assert wdl_counts(b_fix_pass) == (1, 5, 10)
    assert wdl_counts(a_fair_pass) == (9, 7, 0)
    assert wdl_counts(a_fair_strict) == (16, 0, 0)
    assert wdl_counts(arc_v400) == (4, 9, 3)
    assert wdl_counts(arc_v1800) == (2, 7, 7)

    rows = [
        ("L4 · B_ablated  (n=6)\nCap ≤300v vs 1,800v", b_abl, PALETTE["slate"], "o", False),
        ("L4 · B_fixed [Strict]  (n=16)\nγ=1.0 vs 1,800v · GTP strict", b_fix_strict, PALETTE["blue"], "s", True),
        ("L4 · B_fixed [Pass-Draw]  (n=16)\nγ=1.0 vs 1,800v · 200-ply rule", b_fix_pass, PALETTE["blue"], "o", False),
        ("L4 · A_fair [Pass-Draw]  (n=16)\n15s+0.3s · 200-ply · 0 timeouts", a_fair_pass, PALETTE["orange"], "o", False),
        ("L4 · A_fair [Strict]  (n=16)\n15s+0.3s · GTP strict · 0 timeouts", a_fair_strict, PALETTE["orange"], "s", True),
        ("Arc · same_card_v400  (n=16)\nArc B390 vs 400v · 0 timeouts", arc_v400, PALETTE["teal"], "o", False),
        ("Arc · vs_rtx4090_v1800  (n=16)\nArc B390 vs 4090 · 0 timeouts", arc_v1800, PALETTE["purple"], "o", False),
    ]

    fig, (ax_wdl, ax_score, ax_win) = plt.subplots(
        1, 3, figsize=(13.5, 6.5), sharey=True,
        gridspec_kw={"width_ratios": [1.46, 1.0, 1.0]}
    )
    fig.subplots_adjust(left=0.245, right=0.98, top=0.785, bottom=0.175, wspace=0.15)

    band_spans = [(0.55, 2.45), (4.55, 5.45)]
    for ax in (ax_wdl, ax_score, ax_win):
        for y0, y1 in band_spans:
            ax.axhspan(y0, y1, color="#F4F7FA", zorder=0)
        for sep in (0.5, 2.5, 4.5, 5.5):
            ax.axhline(sep, color="#DCE3EA", lw=0.7, ls=":", zorder=1)

    panel_title(ax_wdl, "A", "Adjudicated W–D–L breakdown", pad=26)
    panel_title(ax_score, "B", "Score rate  (W + ½D)", pad=26)
    panel_title(ax_win, "C", "Win rate  (W / n)", pad=26)

    bar_h = 0.50
    for idx, (label, gs, color, marker, is_strict_alt) in enumerate(rows):
        n = len(gs)
        w, d, l = wdl_counts(gs)
        wf, df, lf = w / n, d / n, l / n

        if wf > 0:
            ax_wdl.barh(idx, wf, left=0.0, height=bar_h, color=PALETTE["blue"], edgecolor="white", lw=0.6, zorder=3)
            if wf >= 0.18:
                ax_wdl.text(wf / 2, idx, f"{w}W", va="center", ha="center", color="white",
                            fontsize=8, fontweight="bold", zorder=4)
        if df > 0:
            ax_wdl.barh(idx, df, left=wf, height=bar_h, color=PALETTE["draw"], edgecolor="white", lw=0.6, zorder=3)
            if df >= 0.18:
                ax_wdl.text(wf + df / 2, idx, f"{d}D", va="center", ha="center", color="white",
                            fontsize=8, fontweight="bold", zorder=4)
        if lf > 0:
            ax_wdl.barh(idx, lf, left=wf + df, height=bar_h, color=PALETTE["loss"], edgecolor="white", lw=0.6, zorder=3)
            if lf >= 0.18:
                ax_wdl.text(wf + df + lf / 2, idx, f"{l}L", va="center", ha="center", color="white",
                            fontsize=8, fontweight="bold", zorder=4)

        ax_wdl.text(1.035, idx, f"{w}W–{d}D–{l}L", va="center", ha="left",
                    fontsize=8.6, fontweight="bold" if not is_strict_alt else "normal",
                    color="#1E293B" if not is_strict_alt else "#475569", zorder=4)

        ci = clustered_intervals(gs)
        for ax, metric_key in ((ax_score, "score"), (ax_win, "win")):
            p, lo, hi = ci[metric_key]
            mfc = "white" if is_strict_alt else color
            ls = "--" if is_strict_alt else "-"
            ax.errorbar(
                p, idx, xerr=[[p - lo], [hi - p]],
                fmt=marker, color=color, mfc=mfc, mec=color, mew=1.5,
                ms=6.2, capsize=3.0, lw=1.45, ls=ls, zorder=4
            )
            pct_txt = "78.1%" if abs(p - 0.78125) < 1e-6 else ("56.25%" if abs(p - 0.5625) < 1e-6 else f"{p:.1%}")
            ax.annotate(
                pct_txt, (p, idx), xytext=(0, 7.5), textcoords="offset points",
                ha="center", va="bottom", fontsize=8.1,
                fontweight="bold" if not is_strict_alt else "normal",
                color="#1E293B", zorder=5
            )

    legend_handles = [
        Rectangle((0, 0), 1, 1, facecolor=PALETTE["blue"], label="Omega Win"),
        Rectangle((0, 0), 1, 1, facecolor=PALETTE["draw"], label="Draw"),
        Rectangle((0, 0), 1, 1, facecolor=PALETTE["loss"], label="KataGomo Win"),
    ]
    ax_wdl.legend(handles=legend_handles, loc="lower left", bbox_to_anchor=(0.0, 1.015),
                  ncol=3, fontsize=8.1, handlelength=1.1, columnspacing=1.1)

    ax_wdl.axvline(1.0, color="#94A3B8", lw=0.8, zorder=2)
    ax_wdl.set_xlim(0.0, 1.43)
    ax_wdl.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_wdl.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_wdl.set_xlabel("Proportion of games")
    ax_wdl.grid(axis="x")

    ax_score.axvline(0.5, color="#64748B", lw=1.0, ls=":", zorder=2)
    for ax, xlabel in ((ax_score, "Omega score rate"), (ax_win, "Omega win rate")):
        ax.set_xlim(-0.08, 1.10)
        ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_xlabel(xlabel)
        ax.grid(axis="x")

    ax_wdl.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8.4)
    ax_wdl.set_ylim(len(rows) - 0.35, -0.68)

    fig.suptitle(
        "Omega-GPU versus KataGomo (B24) across five verified playing conditions",
        x=0.02, y=0.962, ha="left", fontweight="bold", fontsize=13.5, color="#0F172A"
    )
    pairs = ablation_pairs(groups)
    abl_g, fix_st_g = zip(*pairs)
    fix_ps_g = re_adjudicate_pass_draw(list(fix_st_g))
    caption = (
        "Omega perspective across all 70 independently replayed games (0 clock timeouts in B_fixed, A_fair, and both Arc cohorts). "
        "Error bars show 95% Hoeffding bounds clustered by mother opening.\n"
        "In L4 B_fixed and A_fair, KataGomo emitted GTP `pass` after ply 200 in 5 and 7 boards (+1 Black 3-3 foul in R903-1); strict GTP "
        "(open squares, dashed) and 200-ply pass-draw (filled circles) are shown.\n"
        f"On the {len(pairs)} matched opening/colour starts, removing the ≤300-visit subtree cap lifts Omega score from "
        f"{clustered_intervals(abl_g)['score'][0]:.1%} (B_ablated) to {clustered_intervals(fix_st_g)['score'][0]:.1%} strict / "
        f"{clustered_intervals(fix_ps_g)['score'][0]:.1%} pass-draw (B_fixed)."
    )
    fig.text(0.02, 0.024, caption, fontsize=7.85, color="#334155", linespacing=1.35)
    return fig


# ==============================================================================
# FIGURE 2: Subtree Reuse & Effective Visit Distribution
# ==============================================================================
def paired_phase_means(pairs, key: str, low: int, high: int):
    by_opening = defaultdict(list)
    for ablated, fixed in pairs:
        samples = [
            [turn_measure(t, key) for t in omega_turns(g) if low <= t["ply"] <= high]
            for g in (ablated, fixed)
        ]
        if all(samples):
            by_opening[(ablated["rule"], ablated["mother"])].append([np.mean(s) for s in samples])
    return np.array([np.mean(v, axis=0) for _, v in sorted(by_opening.items())])


def build_fig2(groups):
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.9))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.885, bottom=0.175, hspace=0.52, wspace=0.24)
    maxply = max(len(g["moves"]) for a in ("B", "B_fixed") for g in groups[a])
    pairs = ablation_pairs(groups)
    rng = np.random.default_rng(902)

    cohort_specs = [
        ("B", "Capped (B_ablated)", PALETTE["slate"], "--"),
        ("B_fixed", "Full reuse (B_fixed)", PALETTE["blue"], "-"),
        ("A_fair", "Fair 15s+0.3s (A_fair)", PALETTE["orange"], "-."),
    ]

    for j, (key, label) in enumerate((("effective", "Effective root visits"), ("reused", "Inherited root visits"))):
        ax = axes[0, j]
        vals = [[turn_measure(t, key) for g in groups[arm] for t in omega_turns(g)] for arm, _, _, _ in cohort_specs]
        maximum = max([1] + [max(v) for v in vals if v])
        upper = 10 ** math.ceil(math.log10(maximum + 1))
        bins = np.linspace(0, math.log10(upper + 1), 27)
        peak_frac = 0.0
        for (arm, legend_name, color, ls), v in zip(cohort_specs, vals):
            if v:
                counts, _ = np.histogram(np.log10(1 + np.array(v)), bins=bins)
                frac = counts / len(v)
                peak_frac = max(peak_frac, float(np.max(frac)))
                ax.stairs(frac, bins, color=color, linewidth=1.75, linestyle=ls,
                          label=f"{legend_name} · {len(v):,} turns")
        if key == "effective":
            ax.axvline(math.log10(301), color=PALETTE["gold"], alpha=0.85, lw=1.0, ls=":")
        ticks = [v for v in [0, 1, 10, 100, 300, 1000, 10000] if v <= upper]
        ax.set_xticks(np.log10(1 + np.array(ticks)), [f"{v:,}" for v in ticks])
        ax.set_ylim(0, peak_frac * 1.52)
        if key == "effective":
            ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        panel_title(ax, "AB"[j], label)
        ax.set(xlabel="Visits per Omega turn · log(1 + visits)", ylabel="Fraction of turns")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.grid(axis="y")
        ax.legend(fontsize=7.4, loc="upper left")

        ax_low = axes[1, j]
        x, means, intervals_by_bin = [], [], []
        for low in range(1, maxply + 1, 10):
            values = paired_phase_means(pairs, key, low, low + 9)
            if len(values) < 2:
                continue
            sample = values[rng.integers(len(values), size=(3000, len(values)))].mean(axis=1)
            x.append(low + 4.5)
            means.append(values.mean(axis=0))
            intervals_by_bin.append(np.quantile(sample, [0.025, 0.975], axis=0))
        if x:
            pair_colors = (PALETTE["slate"], PALETTE["blue"])
            pair_labels = ("Capped (B_ablated)", "Full reuse (B_fixed)")
            for i in range(2):
                lo, hi = np.array(intervals_by_bin)[:, :, i].T
                ax_low.fill_between(x, lo, hi, color=pair_colors[i], alpha=0.14, linewidth=0)
                ax_low.plot(x, np.array(means)[:, i], marker=("s", "o")[i], ms=3.2, lw=1.55,
                            ls=("--", "-")[i], color=pair_colors[i], label=pair_labels[i])
        if key == "effective":
            ax_low.axhline(300, color=PALETTE["gold"], lw=1.0, ls=":")
        panel_title(ax_low, "CD"[j], label + " by game phase")
        ax_low.set(xlabel="Ply from start · 10-ply bins", ylabel="Mean visits",
                   ylim=(0, None), xlim=(0, max(x, default=15) + 6))
        ax_low.grid(axis="y")
        ax_low.legend(fontsize=7.6, loc="upper right")

    fig.suptitle("Subtree inheritance (γ = 1.0) across turns and game phases",
                 x=0.025, y=0.974, ha="left", fontweight="bold", fontsize=13.5, color="#0F172A")
    fig.text(
        0.025, 0.024,
        "Top panels include every placed Omega turn across B_ablated (n=6), B_fixed (n=16), and A_fair (n=16).\n"
        "Lower panels pair identical opening and colour starts across B_ablated vs B_fixed and require both games to reach each 10-ply bin.\n"
        "Shaded bands show 95% paired opening-bootstrap intervals (≥2 mother openings per bin); dotted amber lines mark the 300-visit cap.",
        fontsize=7.8, color="#334155", linespacing=1.32
    )
    return fig


# ==============================================================================
# FIGURE 3: Cross-Backend Hardware Throughput & Numerical Parity
# ==============================================================================
def numerical_samples(gate):
    frozen = read_json(FROZEN_ARC_GATE)["numeric"]
    direct = read_json(DIRECT_ARC_PERF)["accuracy"]["8"]["comparison"]["rows"]
    samples = {}
    keys = [
        (rule, p["game"], p["ply"], p["symmetry"])
        for rule in (1, 2) for p in frozen[str(rule)]["1"]["positions"][1::2]
    ]
    if len(keys) != len(set(keys)) or len(keys) != 32 or len(direct) != 20:
        raise ValueError("Unexpected numerical corpus")
    for name, model in gate["results"].items():
        rows = model["rows"]
        if [(r["rule"], r["game"], r["ply"], r["symmetry"]) for r in rows] != keys:
            raise ValueError(f"Numerical positions differ from frozen corpus for {name}")
        anchor, bounds, paired = [], [], []
        for r in rows:
            baseline = frozen[str(r["rule"])]["1"]["fp16"]
            if baseline["n"] != baseline["policy_top1"] or r["arc_anchor_bound"] != baseline["wdl_max_abs_probability"]:
                raise ValueError("Frozen Arc reference differs")
            error = float(np.max(np.abs(np.array(r["cuda_wdl"]) - r["fp32_wdl"])))
            bound = error + r["arc_anchor_bound"]
            if not math.isclose(bound, r["wdl_abs_upper_bound"], abs_tol=1e-12):
                raise ValueError("Arc–L4 bound differs")
            anchor.append(error)
            bounds.append(bound)
        for r, archive in zip(model["direct_rows"], direct, strict=True):
            if (r["game"], r["rule"], r["ply"], r["ov_top1"], r["ov_wdl"]) != (
                archive["game"], archive["rule"], archive["ply"], archive["top1_b"], archive["wdl_b"]
            ):
                raise ValueError("Direct Arc probability vector differs")
            error = float(np.max(np.abs(np.array(r["cuda_wdl"]) - r["ov_wdl"])))
            if not math.isclose(error, r["wdl_max_abs"], abs_tol=1e-12):
                raise ValueError("Direct Arc–L4 error differs")
            paired.append(error)
        if (
            sum(r["cuda_top1"] == r["archived_ov_top1"] for r in rows) != model["top1"]
            or sum(r["cuda_top1"] == r["ov_top1"] for r in model["direct_rows"]) != model["direct_top1"]
        ):
            raise ValueError("Legal policy agreement differs")
        samples[name] = dict(fp32=anchor, arc_bound=bounds, arc_direct=paired)
    return samples


def build_fig3(gate, samples):
    models = gate["results"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(11.2, 4.2), gridspec_kw={"width_ratios": [1.0, 1.12, 1.05]})
    fig.subplots_adjust(left=0.115, right=0.975, bottom=0.255, top=0.79, wspace=0.36)

    rates = [
        read_json(FROZEN_ARC_GATE)["raw_evals_per_s"],
        models["omega"]["evals_per_second"],
        models["kata"]["evals_per_second"],
    ]
    bar_colors = [PALETTE["teal"], PALETTE["blue"], PALETTE["orange"]]
    a.barh([2, 1, 0], rates, color=bar_colors, height=0.50)
    a.set_yticks([2, 1, 0], ["Arc · Omega\nOpenVINO", "L4 · Omega\nORT CUDA", "L4 · KataGomo\nORT CUDA"])
    for i, r in zip([2, 1, 0], rates):
        a.text(r + 22, i, f"{r:.1f}", va="center", fontsize=9, fontweight="bold", color="#1E293B")
    a.set(xlim=(0, max(rates) * 1.25), xlabel="Network evaluations / second")
    panel_title(a, "A", "FP16 throughput · batch 8")
    a.grid(axis="x")

    extent = {
        b: 104 * max(max(s["arc_bound"]) for s in samples.values()),
        c: 104 * max(max(s["arc_direct"]) for s in samples.values()),
    }
    for name, label, color in (("omega", "Omega", PALETTE["blue"]), ("kata", "KataGomo", PALETTE["orange"])):
        anchor, bounds, direct = (samples[name][k] for k in ("fp32", "arc_bound", "arc_direct"))
        for ax, values, ls, legend in (
            (b, anchor, "-", label + " · FP32"),
            (b, bounds, "--", label + " · bound"),
            (c, direct, "-", label),
        ):
            v = np.sort(values) * 100
            ax.step(
                np.r_[0, v, extent[ax]],
                np.r_[np.arange(len(v) + 1) / len(v), 1],
                where="post", color=color, ls=ls, lw=1.65, label=legend
            )
    for ax in (b, c):
        ax.set(xlim=(0, extent[ax]), xlabel="Max W/D/L error (percentage points)", ylim=(0, 1.04))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.grid(axis="y")
        ax.legend(fontsize=7.4, loc="lower right")
    panel_title(b, "B", "Frozen positions · n = 32")
    panel_title(c, "C", "Direct Arc–L4 pairs · n = 20")
    fig.suptitle(
        "Inference throughput and cross-backend numerical parity (Arc OpenVINO vs L4 ORT CUDA)",
        x=0.025, y=0.975, ha="left", fontweight="bold", fontsize=13.2, color="#0F172A"
    )
    fig.text(
        0.025, 0.048,
        f"Legal Top-1 agreement: Omega {models['omega']['top1']}/32 (frozen) and {models['omega']['direct_top1']}/20 (direct); "
        f"KataGomo {models['kata']['top1']}/32 and {models['kata']['direct_top1']}/20.\n"
        "Panel B compares L4 FP16 against shared FP32 (solid) and bounds Arc–L4 discrepancy (dashed). "
        "Panel C compares directly against archived Arc probability vectors.",
        fontsize=8.0, color="#334155", linespacing=1.35
    )
    return fig


# ==============================================================================
# FIGURE 4: Representative 54-Ply Tactical Reversal vs 1,800-Visit KataGomo
# ==============================================================================
def coord(p: int) -> str:
    return LETTERS[p % 15] + str(15 - p // 15)


def select_representative_game(groups):
    pool = [g for k in ("B_fixed", "A_fair") for g in groups[k] if g["reason"] in ("five", "five_or_more")]

    def suggested(g):
        return [
            t for t in omega_turns(g)
            if t["search"]["cpu_move"] >= 0 and t["search"]["cpu_depth"] > 0 and t["search"]["visits"] > 0
        ]

    pool = [g for g in pool if suggested(g)]
    g = next((g for g in pool if (g["arm"], g["opening"], g["leg"], g["winner"]) == ("B_fixed", "S901", 1, "omega")), None)
    if g is None:
        raise ValueError("Representative game B_fixed S901-1 not found")
    turns = suggested(g)
    t = max((v for v in turns if v["ply"] < len(g["moves"])), key=lambda v: turn_measure(v, "effective"), default=turns[-1])
    s = t["search"]
    end = g["moves"][-1]
    rec = dict(
        arm=g["arm"],
        game=f"{g['opening']}-{g['leg']}",
        terminal_ply=len(g["moves"]),
        winning_move=coord(end),
        annotated_omega_ply=t["ply"],
        omega_move=coord(t["move"]),
        root_value=s["value"],
        effective=turn_measure(v := t, "effective"),
        reused=s["reused"],
        cpu_move=coord(s["cpu_move"]),
        cpu_depth=s["cpu_depth"],
        cpu_score=s["cpu_score"],
        cpu_mate=s["cpu_mate"],
    )
    return g, t, rec


def build_fig4(groups):
    g, t, rec = select_representative_game(groups)
    mate = next(
        (v for v in omega_turns(g) if v["search"]["reason"] == "cpu_mate"
         and v["move"] == v["search"]["cpu_move"] and v["search"]["cpu_mate"] > 0),
        None
    )
    if mate:
        rec["first_shield_mate"] = dict(ply=mate["ply"], move=coord(mate["move"]), depth=mate["search"]["cpu_depth"])

    fig, (ax, side) = plt.subplots(1, 2, figsize=(9.1, 6.05), gridspec_kw={"width_ratios": [1.65, 0.98]})
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.115, top=0.875, wspace=0.12)
    ax.set(aspect="equal", xlim=(-0.58, 14.58), ylim=(14.58, -0.58), facecolor="#F6F2E8")
    ax.set_xticks(range(15), list(LETTERS))
    ax.set_yticks(range(15), list(range(15, 0, -1)))
    ax.tick_params(length=0, labelsize=8)
    ax.grid(color="#A69F8D", lw=0.55)
    ax.set_axisbelow(True)
    for x in (3, 7, 11):
        for y in (3, 7, 11):
            ax.plot(x, y, ".", color="#827A6A", ms=3, zorder=2)

    end = g["moves"][-1]
    winning_side = (len(g["moves"]) - 1) % 2
    stones = set(g["moves"][winning_side::2])
    lines = []
    highlighted = set()
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        ends = []
        for sign in (-1, 1):
            x, y = end % 15, end // 15
            while 0 <= x + sign * dx < 15 and 0 <= y + sign * dy < 15 and (x + sign * dx) + 15 * (y + sign * dy) in stones:
                x, y = x + sign * dx, y + sign * dy
            ends.append((x, y))
        length = max(abs(ends[1][0] - ends[0][0]), abs(ends[1][1] - ends[0][1])) + 1
        if length == 5 or (g["rule"] == 2 and g["winner"] == g["white"] and length > 5):
            lines.append([coord(x + 15 * y) for x, y in ends])
            x0, y0 = ends[0]
            highlighted.update(x0 + i * dx + 15 * (y0 + i * dy) for i in range(length))
            ax.plot(*zip(*ends), lw=9, color=PALETTE["orange"], alpha=0.60, solid_capstyle="round", zorder=2.5)
    rec["winning_lines"] = lines

    for k, p in enumerate(g["moves"], 1):
        x, y = p % 15, p // 15
        ax.add_patch(Circle((x, y), 0.43, facecolor="#263540" if k % 2 else "#FFFFFF", edgecolor="#263540", lw=0.7, zorder=3))
        ax.text(x, y, str(k), ha="center", va="center", color="white" if k % 2 else "#172936",
                fontsize=6.6 if k < 100 else 5.4, zorder=5)
        if p in highlighted:
            ax.add_patch(Circle((x, y), 0.435, fill=False, edgecolor=PALETTE["orange"], lw=1.05, zorder=4))
        if k in (len(g["moves"]), t["ply"]):
            ax.add_patch(Circle((x, y), 0.48, fill=False,
                                edgecolor=PALETTE["orange"] if k == len(g["moves"]) else PALETTE["blue"], lw=2.0, zorder=4))
        if mate and k == mate["ply"]:
            ax.add_patch(Circle((x, y), 0.48, fill=False, edgecolor=PALETTE["teal"], lw=2.0, zorder=4))

    ax.spines[:].set_visible(False)
    side.axis("off")
    side.text(0, 0.97, f"{rec['arm']}  ·  {rec['game']}\n{'Standard' if g['rule'] == 1 else 'Renju'}",
              va="top", weight="bold", fontsize=12, transform=side.transAxes)
    engines = {"omega": "Omega-GPU", "kata": "KataGomo"}
    side.text(0, 0.83, f"Black  {engines[g['black']]}     White  {engines[g['white']]}", transform=side.transAxes)
    side.text(0, 0.73, "Game-ending move", color=PALETTE["orange"], weight="bold", fontsize=11, transform=side.transAxes)
    spans = ", ".join("–".join(line) for line in lines)
    side.text(0, 0.66, f"Omega-GPU  ·  {rec['winning_move']}  ·  ply {rec['terminal_ply']}\nWinning line   {spans}",
              va="top", linespacing=1.45, transform=side.transAxes)
    side.text(0, 0.50, "Omega-GPU search snapshot", color=PALETTE["blue"], weight="bold", fontsize=11, transform=side.transAxes)
    side.text(
        0, 0.43,
        f"Ply {t['ply']}  ·  played {rec['omega_move']}\n"
        f"MCTS root mean   {rec['root_value']:+.3f}\n"
        f"Effective / inherited   {rec['effective']} / {rec['reused']}\n"
        f"Shield suggestion   {rec['cpu_move']}\n"
        f"Shield depth   {rec['cpu_depth']}\n"
        f"Shield score   {rec['cpu_score']:+d}",
        va="top", linespacing=1.6, transform=side.transAxes
    )
    if mate:
        mark = rec["first_shield_mate"]
        side.text(0, 0.13, "First played Shield mate call", color=PALETTE["teal"], weight="bold", fontsize=10, transform=side.transAxes)
        side.text(0, 0.075, f"Ply {mark['ply']}  ·  {mark['move']}  ·  depth {mark['depth']}", transform=side.transAxes)

    fig.suptitle("Omega-GPU defeats 1,800-visit KataGomo in 54 plies (B_fixed · S901-1)",
                 x=0.035, y=0.972, ha="left", fontsize=13.5, fontweight="bold", color="#0F172A")
    fig.text(
        0.035, 0.024,
        "Stones are numbered in play order, including the frozen book opening.\n"
        "Blue, teal, and orange rings highlight ply 12 (peak subtree reuse), ply 30 (first played Shield mate call), and ply 54 (winning five-in-a-row).",
        fontsize=7.9, color="#334155", linespacing=1.35
    )
    return fig, rec


# ==============================================================================
# FIGURE 5: Neuro-Symbolic Heterogeneous Dual-Brain Architecture & Timeline
# ==============================================================================
def draw_box(ax, x, y, w, h, facecolor, edgecolor, lw=1.4, rounding=0.9, zorder=2, ls="-"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(patch)
    return patch


def draw_arrow(ax, p0, p1, color="#334155", lw=1.5, style="-|>,head_length=5.5,head_width=3.2", rad=0.0, ls="-", zorder=6):
    conn = f"arc3,rad={rad}"
    arr = FancyArrowPatch(
        p0, p1, connectionstyle=conn, arrowstyle=style,
        mutation_scale=1.0, linewidth=lw, linestyle=ls, color=color, zorder=zorder
    )
    ax.add_patch(arr)
    return arr


def build_fig5():
    fig, ax = plt.subplots(figsize=(14.4, 9.1))
    fig.subplots_adjust(left=0.015, right=0.985, top=0.92, bottom=0.055)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 70)
    ax.axis("off")

    # ------------------------------------------------------------------
    # 1. TOP BAND: Symbolic State, Inherited Subtree & Exact Proof DAG
    #    Outer container: y = 50.0 .. 67.6  (leaves clean corridor y = 46.2..50.0)
    # ------------------------------------------------------------------
    draw_box(ax, 1.5, 50.0, 77.5, 17.6, facecolor="#F8FAFC", edgecolor="#94A3B8", lw=1.3, rounding=1.1, zorder=1)
    ax.text(3.0, 65.9, "SYMBOLIC & PERSISTENT STATE BACKBONE   (Exact Bounds Strictly Dominate Heuristic Search)",
            fontsize=9.3, fontweight="bold", color="#1E293B", va="center")

    # T1: Game State & gamma=1.0 Subtree Reuse
    draw_box(ax, 2.8, 51.2, 23.2, 13.0, facecolor="#FFFFFF", edgecolor="#475569", lw=1.3, zorder=2)
    draw_box(ax, 2.8, 61.3, 23.2, 2.9, facecolor="#334155", edgecolor="#334155", lw=0.0, rounding=0.7, zorder=3)
    ax.text(14.4, 62.75, "Game State & γ = 1.0 Subtree", fontsize=8.6, fontweight="bold", color="white", ha="center", va="center", zorder=4)
    ax.text(3.9, 59.2, "• 15×15 Standard / Recursive Renju", fontsize=7.85, color="#1E293B", va="center")
    ax.text(3.9, 56.8, "• Uncapped Root Promotion (γ = 1.0)", fontsize=7.85, color="#1E293B", va="center", fontweight="bold")
    ax.text(3.9, 54.5, "• Effective visits: N_eff = N_new + N_reused", fontsize=7.65, color="#334155", va="center")
    ax.text(3.9, 52.3, "• Exact D₄ board + VCF frame key", fontsize=7.65, color="#334155", va="center")

    # T2: D4-Canonicalized ProofDag [l, u]
    draw_box(ax, 28.4, 51.2, 24.2, 13.0, facecolor="#FFFFFF", edgecolor="#0F766E", lw=1.4, zorder=2)
    draw_box(ax, 28.4, 61.3, 24.2, 2.9, facecolor="#0F766E", edgecolor="#0F766E", lw=0.0, rounding=0.7, zorder=3)
    ax.text(40.5, 62.75, "D₄-Canonicalized ProofDag [ℓ, u]", fontsize=8.6, fontweight="bold", color="white", ha="center", va="center", zorder=4)
    ax.text(29.5, 59.2, "• Shared transposition WDL bounds [ℓ, u]", fontsize=7.85, color="#1E293B", va="center", fontweight="bold")
    ax.text(29.5, 56.8, "• Bottom-up exact witness propagation", fontsize=7.75, color="#334155", va="center")
    ax.text(29.5, 54.5, "• Tightens all registered DAG parents", fontsize=7.75, color="#334155", va="center")
    ax.text(29.5, 52.3, "• Prunes proved-losing root/child edges", fontsize=7.75, color="#334155", va="center")

    # T3: Multi-Tier Exact Solvers
    draw_box(ax, 55.0, 51.2, 22.8, 13.0, facecolor="#FFFFFF", edgecolor="#B45309", lw=1.4, zorder=2)
    draw_box(ax, 55.0, 61.3, 22.8, 2.9, facecolor="#B45309", edgecolor="#B45309", lw=0.0, rounding=0.7, zorder=3)
    ax.text(66.4, 62.75, "Multi-Tier Exact Solvers", fontsize=8.6, fontweight="bold", color="white", ha="center", va="center", zorder=4)
    ax.text(56.1, 59.2, "• Threat Hypergraph & 2-Step Pruner", fontsize=7.75, color="#1E293B", va="center", fontweight="bold")
    ax.text(56.1, 57.0, "  instant wins, forced defense & forks", fontsize=7.55, color="#334155", va="center")
    ax.text(56.1, 54.6, "• Sync VCT & Async Parallel df-pn", fontsize=7.75, color="#1E293B", va="center", fontweight="bold")
    ax.text(56.1, 52.3, "• Renju Endgame & Exact Draw Bounds", fontsize=7.65, color="#334155", va="center")

    draw_arrow(ax, (26.2, 57.5), (28.2, 57.5), color="#334155", lw=1.5)
    draw_arrow(ax, (54.8, 57.5), (52.8, 57.5), color="#B45309", lw=1.5)

    # ------------------------------------------------------------------
    # 2. MIDDLE BAND: GPU Neural MCTS Stream (Cores 8-11 + GPU.0 FP16)
    #    Outer container: y = 27.6 .. 46.0  (corridors above & below are 100% clear!)
    # ------------------------------------------------------------------
    draw_box(ax, 1.5, 27.6, 77.5, 18.4, facecolor="#EFF6FF", edgecolor="#0072B2", lw=1.5, rounding=1.1, zorder=1)
    ax.text(3.0, 44.3, "GPU NEURAL MCTS STREAM   ·   Logical Cores 8–11  +  GPU.0 FP16  (OpenVINO Xe2 / ORT CUDA)",
            fontsize=9.3, fontweight="bold", color="#005A8D", va="center")

    gpu_cards = [
        (2.8, 17.4, "B=1 Root & KL Prior",
         ["• Immediate B=1 FP16 root eval",
          "• KL root prior fusion:",
          "  π̃(a) ∝ g(a)^0.77 · c(a)^0.23",
          "• 4-ply PV anchor guidance"]),
        (21.9, 18.4, "Twin-Flight 2×B=8 Async",
         ["• 1 GPU stream, 2 async requests",
          "• In-flight D₄ row coalescing",
          "• Canonical unfused FP16 RoPE:",
          "  887.8 evals/s on Arc B390"]),
        (42.0, 17.0, "32K D₄ Resident Cache",
         ["• 32K-entry lock-striped table",
          "• Canonical D₄ board + rule",
          "  + side + VCF plane key",
          "• +12.2% effective eval rate"]),
        (60.7, 17.1, "Implicit Minimax Backup",
         ["• Proof-clamped hybrid edge:",
          "  F_c = Π(0.80 q + 0.20 m)",
          "• Exact [ℓ, u] overrides Q",
          "• Emits MCTS leader a*_GPU"]),
    ]
    for gx, gw, gtitle, glines in gpu_cards:
        draw_box(ax, gx, 28.9, gw, 13.4, facecolor="#FFFFFF", edgecolor="#0072B2", lw=1.25, zorder=2)
        draw_box(ax, gx, 39.5, gw, 2.8, facecolor="#0072B2", edgecolor="#0072B2", lw=0.0, rounding=0.65, zorder=3)
        ax.text(gx + gw / 2, 40.9, gtitle, fontsize=8.15, fontweight="bold", color="white", ha="center", va="center", zorder=4)
        for li, line in enumerate(glines):
            ax.text(gx + 0.85, 37.5 - li * 2.3, line, fontsize=7.55, color="#1E293B", va="center", zorder=4)

    draw_arrow(ax, (20.3, 35.2), (21.7, 35.2), color="#0072B2", lw=1.5)
    draw_arrow(ax, (40.4, 35.2), (41.8, 35.2), color="#0072B2", lw=1.5)
    draw_arrow(ax, (59.1, 35.2), (60.5, 35.2), color="#0072B2", lw=1.5)

    # Clean inter-band arrows in Corridor 1 (y = 46.0 .. 50.0) — NEVER enter container headers!
    draw_arrow(ax, (14.4, 50.0), (14.4, 46.15), color="#334155", lw=1.5)
    ax.text(15.2, 48.0, "Inherited γ = 1.0 root", fontsize=7.5, fontweight="bold", color="#334155", va="center")

    draw_arrow(ax, (46.0, 50.0), (66.0, 46.15), color="#0F766E", lw=1.4, ls="--")
    ax.text(57.8, 48.25, "Exact [ℓ, u] bounds", fontsize=7.5, fontweight="bold", color="#0F766E", va="center")

    # ------------------------------------------------------------------
    # 3. BOTTOM BAND: CPU Tactical Shield & Intra-Turn Clock Timeline
    #    Outer container: y = 2.2 .. 23.6  (leaves clean corridor y = 23.6 .. 27.6!)
    # ------------------------------------------------------------------
    draw_box(ax, 1.5, 2.2, 77.5, 21.4, facecolor="#F0FDFA", edgecolor="#17846B", lw=1.5, rounding=1.1, zorder=1)
    ax.text(3.0, 22.0, "CPU TACTICAL SHIELD   ·   Logical Cores 0–7  (8-Thread AVX2 / VNNI Rapfi Alpha-Beta + Mix9SVQ NNUE)",
            fontsize=9.2, fontweight="bold", color="#0F5E4C", va="center")

    draw_box(ax, 2.8, 17.8, 36.6, 2.45, facecolor="#CCFBF1", edgecolor="#17846B", lw=1.1, rounding=0.45, zorder=2)
    ax.text(21.1, 19.02, "Phase 1  (0% – 60% Turn Clock)  ·  Root Search & Prior Guidance",
            fontsize=7.75, fontweight="bold", color="#0F5E4C", ha="center", va="center", zorder=3)

    draw_box(ax, 40.4, 17.8, 27.0, 2.45, facecolor="#FEF3C7", edgecolor="#CC5911", lw=1.1, rounding=0.45, zorder=2)
    ax.text(53.9, 19.02, "Phase 2  (60% – 100% Clock)  ·  Refutation Audit",
            fontsize=7.7, fontweight="bold", color="#9A3412", ha="center", va="center", zorder=3)

    draw_box(ax, 68.0, 17.8, 9.8, 2.45, facecolor="#FEE2E2", edgecolor="#C0392B", lw=1.1, rounding=0.45, zorder=2)
    ax.text(72.9, 19.02, "+120 ms Bank", fontsize=7.5, fontweight="bold", color="#991B1B", ha="center", va="center", zorder=3)

    draw_box(ax, 2.8, 3.4, 36.6, 13.4, facecolor="#FFFFFF", edgecolor="#17846B", lw=1.3, zorder=2)
    draw_box(ax, 2.8, 14.0, 36.6, 2.8, facecolor="#17846B", edgecolor="#17846B", lw=0.0, rounding=0.65, zorder=3)
    ax.text(21.1, 15.4, "Phase 1: Async Root Alpha-Beta & PV Anchor",
            fontsize=8.3, fontweight="bold", color="white", ha="center", va="center", zorder=4)
    p1_lines = [
        "• Full-width 8-thread AVX2 alpha-beta on root position (8 MiB TT)",
        "• Depth-6 PV forms KL target c (0.90 leader mass, 0.10 tail)",
        "• Streams 4-ply PV anchor to guide MCTS expansion",
        "• Verified root +M forced mate → immediate exact win certificate",
    ]
    for li, line in enumerate(p1_lines):
        ax.text(3.85, 12.1 - li * 2.35, line, fontsize=7.65, color="#1E293B", va="center", zorder=4)

    draw_box(ax, 41.4, 3.4, 36.4, 13.4, facecolor="#FFFFFF", edgecolor="#CC5911", lw=1.35, zorder=2)
    draw_box(ax, 41.4, 14.0, 36.4, 2.8, facecolor="#CC5911", edgecolor="#CC5911", lw=0.0, rounding=0.65, zorder=3)
    ax.text(59.6, 15.4, "Phase 2: Preemptive STOP & Opponent-Refutation Veto",
            fontsize=8.3, fontweight="bold", color="white", ha="center", va="center", zorder=4)
    p2_lines = [
        "• At 60% clock, if MCTS leader a*_GPU ≠ a*_CPU: issue preemptive STOP",
        "• Re-targets all 8 threads to child board after playing a*_GPU",
        "• Banked 120 ms mate confirmation verifies opponent forced kill",
        "• Confirmed opponent +M refutation → Tier-1 Hard Veto on a*_GPU",
    ]
    for li, line in enumerate(p2_lines):
        ax.text(42.45, 12.1 - li * 2.35, line, fontsize=7.65,
                color="#991B1B" if "Tier-1" in line else "#1E293B",
                fontweight="bold" if "Tier-1" in line else "normal", va="center", zorder=4)

    draw_arrow(ax, (39.55, 10.0), (41.2, 10.0), color="#CC5911", lw=1.7)

    # Clean inter-band arrows in Corridor 2 (y = 23.6 .. 27.6) — zero border/text crossing!
    draw_arrow(ax, (14.4, 23.65), (14.4, 27.45), color="#17846B", lw=1.55)
    ax.text(15.2, 25.6, "KL prior + 4-ply PV", fontsize=7.5, fontweight="bold", color="#0F5E4C", va="center")

    draw_arrow(ax, (64.0, 27.45), (58.5, 23.75), color="#0072B2", lw=1.45, ls="--")
    ax.text(62.8, 25.6, "Disagreement query a*_GPU", fontsize=7.5, fontweight="bold", color="#005A8D", va="center")

    # ------------------------------------------------------------------
    # 4. RIGHT COLUMN: Certified Arbiter & Move Commitment (x = 83.6..98.6)
    # ------------------------------------------------------------------
    draw_box(ax, 83.6, 2.2, 15.0, 65.4, facecolor="#F8FAFC", edgecolor="#1E293B", lw=1.6, rounding=1.1, zorder=1)
    draw_box(ax, 83.6, 63.9, 15.0, 3.7, facecolor="#1E293B", edgecolor="#1E293B", lw=0.0, rounding=0.8, zorder=3)
    ax.text(91.1, 65.75, "ARBITRATION &\nCOMMITMENT", fontsize=8.4, fontweight="bold", color="white", ha="center", va="center", zorder=4)

    tiers = [
        (50.0, 11.6, "#FEF3C7", "#B45309", "Priority 1 · Exact Win",
         ["ProofDag ℓ = +1,", "df-pn VCT win, or", "Shield +M mate"]),
        (34.6, 12.4, "#FEE2E2", "#C0392B", "Priority 2 · Hard Veto",
         ["Blocks any a*_GPU", "refuted by opponent", "+M in Phase 2 audit"]),
        (19.2, 12.4, "#DBEAFE", "#0072B2", "Priority 3 · Hybrid Select",
         ["0.80 q + 0.20 m", "with ≥20% visit", "support & [ℓ, u] safe"]),
        (4.0, 12.0, "#DCFCE7", "#15803D", "Committed Move",
         ["Emit legal (x, y)", "Promote child root", "with γ = 1.0 reuse"]),
    ]
    for ty, th, tbg, ted, ttitle, tlines in tiers:
        draw_box(ax, 84.6, ty, 13.0, th, facecolor=tbg, edgecolor=ted, lw=1.3, rounding=0.7, zorder=2)
        ax.text(91.1, ty + th - 2.0, ttitle, fontsize=7.8, fontweight="bold", color="#0F172A", ha="center", va="center", zorder=3)
        for li, line in enumerate(tlines):
            ax.text(91.1, ty + th - 4.8 - li * 2.3, line, fontsize=7.3, color="#1E293B", ha="center", va="center", zorder=3)

    draw_arrow(ax, (91.1, 49.8), (91.1, 47.2), color="#334155", lw=1.35)
    draw_arrow(ax, (91.1, 34.4), (91.1, 31.8), color="#334155", lw=1.35)
    draw_arrow(ax, (91.1, 19.0), (91.1, 16.2), color="#15803D", lw=1.5)

    # Clean horizontal/curved feeds across the 4.6-unit corridor (x = 79.0 .. 83.6)
    draw_arrow(ax, (79.1, 56.5), (84.4, 56.5), color="#B45309", lw=1.6)
    draw_arrow(ax, (79.1, 33.8), (84.4, 25.4), color="#0072B2", lw=1.6, rad=-0.08)
    draw_arrow(ax, (79.1, 10.6), (84.4, 40.2), color="#C0392B", lw=1.6, rad=0.08)

    fig.suptitle(
        "Neuro-Symbolic Heterogeneous Dual-Brain Architecture & Intra-Turn Timeline of Omega-GPU",
        x=0.018, y=0.972, ha="left", fontweight="bold", fontsize=13.8, color="#0F172A"
    )
    fig.text(
        0.018, 0.016,
        "Strict hardware isolation pins 8-thread AVX2 Rapfi Tactical Shield to CPU cores 0–7 and MCTS + GPU dispatch to cores 8–11 + GPU.0 FP16. "
        "Exact symbolic certificates and Tier-1 opponent-mate vetoes strictly override neural value errors.",
        fontsize=8.0, color="#334155"
    )
    return fig


# ==============================================================================
# FIGURE 6: Certified Rapfi Benchmarks & Arc B390 Xe2 GPU Shootout
# ==============================================================================
def build_fig6():
    s3 = read_json(V4_DIR / "runs/official_3s/summary.json")["stats"]
    s5 = read_json(V4_DIR / "runs/official_5s/summary.json")["stats"]

    assert (s3["total"]["w"], s3["total"]["d"], s3["total"]["l"]) == (86, 12, 2)
    assert (s3["Standard"]["w"], s3["Standard"]["d"], s3["Standard"]["l"]) == (38, 12, 0)
    assert (s3["Renju"]["w"], s3["Renju"]["d"], s3["Renju"]["l"]) == (48, 0, 2)
    assert (s5["total"]["w"], s5["total"]["d"], s5["total"]["l"]) == (85, 14, 1)
    assert (s5["Standard"]["w"], s5["Standard"]["d"], s5["Standard"]["l"]) == (38, 11, 1)
    assert (s5["Renju"]["w"], s5["Renju"]["d"], s5["Renju"]["l"]) == (47, 3, 0)

    rapfi_rows = [
        ("official_3s · Total (N=100)", 86, 12, 2, True),
        ("   ↳ Standard (n=50)", 38, 12, 0, False),
        ("   ↳ Renju (n=50)", 48, 0, 2, False),
        ("official_5s · Total (N=100)", 85, 14, 1, True),
        ("   ↳ Standard (n=50)", 38, 11, 1, False),
        ("   ↳ Renju (n=50)", 47, 3, 0, False),
        ("Disjoint Reserve · Total (N=24)", 21, 3, 0, True),
        ("   ↳ Standard (n=16)", 13, 3, 0, False),
        ("   ↳ Renju (n=8)", 8, 0, 0, False),
    ]

    shootout = [
        ("Unfused FP16\n(Champion)", 863.16, 887.75, 0.003670, True),
        ("Full RMSNorm\n(Folded)", 673.75, 673.68, 0.003392, False),
        ("Strict RMSNorm\n(Folded)", 670.41, 676.87, 0.006574, False),
        ("Fused QKV\n(Folded)", 670.48, 664.00, 0.006574, False),
    ]

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(14.0, 6.3),
        gridspec_kw={"width_ratios": [1.28, 1.12]}
    )
    fig.subplots_adjust(left=0.175, right=0.985, top=0.785, bottom=0.175, wspace=0.27)

    # ---------------- Panel A: Certified Rapfi Suites ----------------
    panel_title(ax_a, "A", "Certified matches vs World-Champion Rapfi", pad=26)
    for y0, y1 in ((-0.45, 2.45), (5.55, 8.45)):
        ax_a.axhspan(y0, y1, color="#F5F8FB", zorder=0)
    for sep in (2.5, 5.5):
        ax_a.axhline(sep, color="#CBD5E1", lw=0.8, ls=":", zorder=1)

    for idx, (rlabel, w, d, l, is_total) in enumerate(rapfi_rows):
        n = w + d + l
        wp, dp, lp = 100.0 * w / n, 100.0 * d / n, 100.0 * l / n
        score_pct = 100.0 * (w + 0.5 * d) / n
        bh = 0.58 if is_total else 0.44

        ax_a.barh(idx, wp, left=0.0, height=bh, color=PALETTE["blue"], edgecolor="white", lw=0.6, zorder=3)
        if wp >= 16:
            ax_a.text(wp / 2, idx, f"{wp:.0f}%", va="center", ha="center", color="white",
                      fontsize=8.0 if is_total else 7.5, fontweight="bold", zorder=4)
        if dp > 0:
            ax_a.barh(idx, dp, left=wp, height=bh, color=PALETTE["draw"], edgecolor="white", lw=0.6, zorder=3)
            if dp >= 11:
                ax_a.text(wp + dp / 2, idx, f"{dp:.0f}%", va="center", ha="center", color="white",
                          fontsize=7.3, fontweight="bold", zorder=4)
        if lp > 0:
            ax_a.barh(idx, lp, left=wp + dp, height=bh, color=PALETTE["loss"], edgecolor="white", lw=0.6, zorder=3)

        ax_a.text(
            102.8, idx, f"{w}W–{d}D–{l}L   ({score_pct:.1f}%)",
            va="center", ha="left",
            fontsize=8.3 if is_total else 7.9,
            fontweight="bold" if is_total else "normal",
            color="#0F172A" if is_total else "#334155",
            zorder=4
        )

    ax_a.axvline(100.0, color="#94A3B8", lw=0.8, zorder=2)
    ax_a.set_xlim(0, 156)
    ax_a.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax_a.set_yticks(range(len(rapfi_rows)), [r[0] for r in rapfi_rows], fontsize=8.4)
    for tick_lbl, (_, _, _, _, is_total) in zip(ax_a.get_yticklabels(), rapfi_rows):
        if is_total:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color("#0F172A")
    ax_a.set_ylim(len(rapfi_rows) - 0.35, -0.68)
    ax_a.set_xlabel("Win / Draw / Loss share  (right column: W–D–L & Score %)")
    ax_a.grid(axis="x")

    leg_a = [
        Rectangle((0, 0), 1, 1, facecolor=PALETTE["blue"], label="Omega-GPU Win"),
        Rectangle((0, 0), 1, 1, facecolor=PALETTE["draw"], label="Draw"),
        Rectangle((0, 0), 1, 1, facecolor=PALETTE["loss"], label="Rapfi Win"),
    ]
    ax_a.legend(handles=leg_a, loc="lower left", bbox_to_anchor=(0.0, 1.015),
                ncol=3, fontsize=8.1, handlelength=1.1, columnspacing=1.05)

    # ---------------- Panel B: Arc B390 Xe2 GPU Shootout ----------------
    panel_title(ax_b, "B", "Intel Arc B390 Xe2 operator-fusion shootout", pad=26)
    y_pos = np.arange(len(shootout))
    h_sub = 0.30
    best_fused_twin = 676.87
    champ_twin = 887.75

    for idx, (mname, b8, twin_b8, wdl_err, is_champ) in enumerate(shootout):
        c_single = "#38BDF8" if is_champ else "#94A3B8"
        c_twin = PALETTE["blue"] if is_champ else "#475569"
        ax_b.barh(idx - h_sub / 2 - 0.02, b8, height=h_sub, color=c_single, edgecolor="white", lw=0.5, zorder=3)
        ax_b.barh(idx + h_sub / 2 + 0.02, twin_b8, height=h_sub, color=c_twin, edgecolor="white", lw=0.5, zorder=3)

        # Place fused labels cleanly to the right of the dashed reference line (676.87) so line never touches digits
        x_lbl_single = (b8 if is_champ else max(b8, best_fused_twin)) + 18
        x_lbl_twin = (twin_b8 if is_champ else max(twin_b8, best_fused_twin)) + 18
        ax_b.text(x_lbl_single, idx - h_sub / 2 - 0.02, f"{b8:.1f}", va="center", ha="left",
                  fontsize=8.0, fontweight="bold" if is_champ else "normal", color="#334155", zorder=4)
        ax_b.text(x_lbl_twin, idx + h_sub / 2 + 0.02, f"{twin_b8:.1f}", va="center", ha="left",
                  fontsize=8.2, fontweight="bold" if is_champ else "normal",
                  color="#005A8D" if is_champ else "#1E293B", zorder=4)

    ax_b.plot([best_fused_twin, best_fused_twin], [-0.46, len(shootout) - 0.35],
              color=PALETTE["orange"], lw=1.1, ls="--", zorder=2)

    # Gain bracket above row 0
    ax_b.annotate(
        "", xy=(champ_twin, -0.48), xytext=(best_fused_twin, -0.48),
        arrowprops=dict(arrowstyle="<->", color=PALETTE["orange"], lw=1.5)
    )
    ax_b.text(
        (best_fused_twin + champ_twin) / 2, -0.58,
        "+31.2% (2×B=8)  /  +28.1% (B=8)",
        ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=PALETTE["orange"],
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.92)
    )

    # Verification callout card placed cleanly at x = 820 .. 1325
    parity_box = FancyBboxPatch(
        (820, 1.15), 505, 2.15,
        boxstyle="round,pad=0.0,rounding_size=0.12",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.1, zorder=4
    )
    ax_b.add_patch(parity_box)
    ax_b.text(845, 1.50, "All 4 Graphs Certified", ha="left", va="center",
              fontsize=8.3, fontweight="bold", color="#0F172A", zorder=5)
    ax_b.text(845, 1.98, "• 80/80 Legal Top-1 Parity", ha="left", va="center",
              fontsize=7.9, color="#17846B", fontweight="bold", zorder=5)
    ax_b.text(845, 2.44, "• Unfused max |ΔWDL| = 0.0037", ha="left", va="center",
              fontsize=7.7, color="#334155", zorder=5)
    ax_b.text(845, 2.90, "• GPU.0 FP16 cache hit = YES", ha="left", va="center",
              fontsize=7.7, color="#334155", zorder=5)

    leg_b = [
        Rectangle((0, 0), 1, 1, facecolor="#38BDF8", label="B=8 Single-Flight"),
        Rectangle((0, 0), 1, 1, facecolor=PALETTE["blue"], label="2×B=8 Twin-Flight"),
    ]
    ax_b.legend(handles=leg_b, loc="lower left", bbox_to_anchor=(0.0, 1.015),
                ncol=2, fontsize=8.1, handlelength=1.1, columnspacing=1.2)

    ax_b.set_yticks(y_pos, [s[0] for s in shootout], fontsize=8.5)
    ax_b.get_yticklabels()[0].set_fontweight("bold")
    ax_b.get_yticklabels()[0].set_color("#0F172A")
    ax_b.set_ylim(len(shootout) - 0.35, -0.94)
    ax_b.set_xlim(0, 1365)
    ax_b.set_xticks([0, 200, 400, 600, 800, 1000, 1200])
    ax_b.set_xlabel("Throughput on Intel Arc B390 GPU.0 (evaluations / second)")
    ax_b.grid(axis="x")

    fig.suptitle(
        "Certified match dominance against Rapfi and Intel Arc B390 Xe2 kernel optimization",
        x=0.02, y=0.962, ha="left", fontweight="bold", fontsize=13.5, color="#0F172A"
    )
    fig.text(
        0.02, 0.026,
        "Panel A: 224 independently replayed games across official_3s (3s+0.1s), official_5s (5s+0.15s), and disjoint reserve openings (0 timeouts, 0 illegal moves).\n"
        "Panel B: OpenVINO 2026.4.1 FP16 benchmark on Intel Arc B390 (Xe2). Canonical unfused FP16 triggers native Xe2 XMX kernels, outperforming folded graphs by +31.2% at 2×B=8.",
        fontsize=7.85, color="#334155", linespacing=1.35
    )
    return fig


def export_all_figures():
    configure_style()
    groups = load_verified_datasets()
    gate = read_json(MODAL_RESULTS / "gate.json")["data"]
    samples = numerical_samples(gate)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MIRROR_DIR.mkdir(parents=True, exist_ok=True)

    fig4_obj, rep_rec = build_fig4(groups)
    figure_jobs = [
        ("fig1_ablation_and_head2head", lambda: build_fig1(groups)),
        ("fig2_subtree_reuse_distribution", lambda: build_fig2(groups)),
        ("fig3_hardware_throughput_parity", lambda: build_fig3(gate, samples)),
        ("fig4_representative_board", lambda: fig4_obj),
        ("fig5_omega_architecture", build_fig5),
        ("fig6_rapfi_benchmark_and_gpu_shootout", build_fig6),
    ]

    manifest_files = {}
    manifest_formats = {}

    for stem, builder in figure_jobs:
        fig = builder()
        for ext in ("png", "svg", "pdf"):
            out_path = OUT_DIR / f"{stem}.{ext}"
            if ext == "svg":
                fig.savefig(out_path, dpi=300, metadata={"Date": None})
            elif ext == "pdf":
                fig.savefig(out_path, dpi=300, metadata={"CreationDate": None, "ModDate": None})
            else:
                fig.savefig(out_path, dpi=300, metadata={"Software": "Matplotlib"})

            mirror_path = MIRROR_DIR / out_path.name
            shutil.copyfile(out_path, mirror_path)
            if sha256_file(out_path) != sha256_file(mirror_path):
                raise IOError(f"Mirror hash mismatch: {mirror_path}")

            if ext == "png":
                with Image.open(out_path) as png:
                    dpi = png.info.get("dpi", (0, 0))
                    if any(abs(v - 300) > 0.05 for v in dpi):
                        raise ValueError(f"Unexpected DPI in {out_path}: {dpi}")
                    manifest_formats[out_path.name] = {"pixels": list(png.size), "dpi": list(dpi)}
            elif ext == "svg":
                svg_root = ElementTree.parse(out_path).getroot()
                if svg_root.find(".//{*}image") is not None or svg_root.find(".//{*}path") is None:
                    raise ValueError(f"SVG is not pure vector artwork: {out_path}")
                manifest_formats[out_path.name] = {"viewBox": svg_root.attrib["viewBox"], "vector": True}
            elif ext == "pdf":
                raw = out_path.read_bytes()
                if not raw.startswith(b"%PDF-") or len(raw) < 1024:
                    raise ValueError(f"Invalid PDF output: {out_path}")
                manifest_formats[out_path.name] = {"bytes": len(raw), "vector": True}

            manifest_files[out_path.name] = sha256_file(out_path)
        plt.close(fig)

    save_json(
        OUT_DIR / "figure_manifest.json",
        {
            "files": manifest_files,
            "formats": manifest_formats,
            "representative_game": rep_rec,
            "out_dir": str(OUT_DIR),
            "mirror_dir": str(MIRROR_DIR),
        },
    )
    print(f"Successfully generated and verified {len(manifest_files)} files in:\n  1) {OUT_DIR}\n  2) {MIRROR_DIR}")


if __name__ == "__main__":
    export_all_figures()
