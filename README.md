# Omega-GPU: Unifying Proof-DAG Neural MCTS and Asynchronous Alpha-Beta Tactical Shielding for Gomoku and Renju

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg)](engine/)
[![OpenVINO](https://img.shields.io/badge/OpenVINO-2026.4.1%20FP16-0068B5.svg)](engine/)
[![CUDA](https://img.shields.io/badge/ORT%20CUDA-1.24.4%20FP16-76B900.svg)](reproducibility/)

Official source code, independent verification referees, statistical audit ledgers, and full LaTeX manuscript for:

> **Omega-GPU: Unifying Proof-DAG Neural MCTS and Asynchronous Alpha-Beta Tactical Shielding for Gomoku and Renju**  
> **Zhihao Shi**<sup>*</sup>  
> *School of Information and Network Engineering, Anhui Science and Technology University, Bengbu 233000, China*  
> Email: `2702230115@ahstu.edu.cn`

---

## Architecture Overview

![Omega-GPU Neuro-Symbolic Heterogeneous Dual-Brain Architecture](paper/figures/fig5_omega_architecture.png)

**Omega-GPU** resolves the structural dichotomy in sudden-death tactical connection games ($15 \times 15$ Standard exact-five Gomoku and recursive-foul Renju):
- **GPU Neural Proof-DAG MCTS (`Cores 8–11 + GPU.0 FP16`)**: Combines a $D_4$-canonicalized exact transposition `ProofDag` $[\ell, u]$, multi-tier exact solvers (`F17/F22/F31` geometric threats, asynchronous parallel `df-pn` VCT, Renju reserve-square endgame & bounded draw certificates), lossless $\gamma=1.0$ cross-turn subtree persistence, a $32{,}768$-entry $D_4$ evaluation cache, and `F27` proof-clamped implicit minimax backup ($\alpha = 0.20$) over twin-flight $2 \times B=8$ FP16 inference (`887.75 evals/s` on Intel Arc B390).
- **Asynchronous CPU Alpha-Beta Tactical Shield (`Cores 0–7`, 8-Thread AVX2)**: Runs concurrently without stalling GPU batch dispatch. Phase 1 (`0–60%` clock) projects depth-6 root priors via `F20` Kullback–Leibler pooling ($\alpha_{\mathrm{cpu}} = 0.23$) and anchors 4-ply principal variations; Phase 2 (`60–100%` clock) preemptively pivots onto disputed MCTS candidates to prove opponent forced mates (`Tier-1 Hard Veto`) with banked `+120 ms` confirmation and kernel-space `PssCaptureSnapshot` thread suspension guaranteeing strictly zero clock forfeits.

---

## Key Independently Verified Results

![Certified Match Dominance vs Rapfi and Arc B390 Xe2 Operator-Fusion Shootout](paper/figures/fig6_rapfi_benchmark_and_gpu_shootout.png)

### 1. Against World-Champion Alpha-Beta (`Rapfi` `Mix9SVQ 250615`, Edge Intel Arc B390)

| Benchmark Suite | Clock | Games | W–D–L | Real Winrate | Score Rate | $\Delta$Elo | Timeouts |
|---|---|---:|---:|---:|---:|---:|---:|
| **`official_3s`** (50 Std + 50 Renju) | `3.0s + 0.10s` | 100 | **86–12–2** | **86.00%** | **92.00%** | **+424.3** | 0 |
| **`official_5s`** (50 Std + 50 Renju) | `5.0s + 0.15s` | 100 | **85–14–1** | **85.00%** | **92.00%** | **+424.3** | 0 |
| **Disjoint Reserve (`v5_base`)** | `3.0s + 0.10s` | 24 | **21–3–0** | **87.50%** | **93.75%** | **+470.4** | 0 |
| **6-Series Aggregate** (3 Disjoint Books) | `2s` / `3s` / `5s` | 600 | 486–93–21 | 81.00% | 88.75% | +358.8 | 3* |

### 2. Against Pure Neural MCTS (`KataGomo` `b24c256h8tflrs`, Same-Card Edge & Cloud NVIDIA L4)

| Testbed & Track | Protocol / Adjudication | Games | W–D–L | Score Rate | Timeouts |
|---|---|---:|---:|---:|---:|
| **Arc B390 `same_card_v400`** | `5s+0.15s` vs `400v` + 8 syms | 16/16 | **4–9–3** | **53.1%** | 0 |
| **Arc B390 `vs_rtx4090_v1800`** | Laptop iGPU vs `1,800v` (~6× visits) | 16/16 | **2–7–7** | **34.4%** | 0 |
| **Cloud L4 `A_fair` (Equal Clock)** | `15s+0.30s` (200-ply pass-draw / Strict) | 16/16 | **9–7–0** / **16–0–0** | **78.1%** / **100.0%** | 0 |
| **Cloud L4 `B_ablated` vs `B_fixed`** | Cap $\le 300\text{v}$ vs Full $\gamma=1.0$ reuse | 6 vs 16 | `0–0–6` → `1–5–10` (`6–0–10` strict) | `0.0%` → `21.9%` (`37.5%`) | 0 |

---

## Repository Structure

```text
omega-gpu/
├── engine/                       # Omega-GPU v5 C++20 source, headers, build_v5.py, apex_profile.cfg
├── reproducibility/
│   ├── scripts/                  # Independent Standard + recursive-foul Renju referee (replay.py, rules.py)
│   ├── local_vs_4090/            # Edge Intel Arc B390 vs KataGomo harness & verified 32-game audit
│   ├── cloud_modal_l4/           # Serverless NVIDIA L4 (Modal) harness, 32-game replay & billing audit
│   └── ledgers/                  # Cryptographically hashed official_3s / official_5s / replay JSON receipts
├── paper/
│   ├── main.tex                  # Official Elsevier elsarticle manuscript (Zhihao Shi)
│   ├── main_arxiv.tex            # Two-column arXiv preprint LaTeX entry point
│   ├── references.bib            # 52 verified BibTeX references
│   ├── sections/                 # Sections 00–07 (.tex)
│   ├── figures/                  # All 6 300-DPI PNG + pure-vector SVG + PDF publication figures
│   ├── generate_all_figures.py   # End-to-end deterministic figure generator
│   └── OMEGA_GPU_PAPER_ZH.md     # Complete Chinese academic manuscript
└── LICENSE                       # GNU General Public License v3.0 (GPL-3.0-or-later)
```

---

## Reproducibility & Weight Checksums

Large pre-trained neural weight files (`.onnx` / `.bin.lz4`) and compiled binaries are excluded from Git history to keep the repository lightweight. Obtain the public upstream weights from [KataGomo](https://github.com/hzyhhzy/KataGomo) and [Rapfi](https://github.com/dhbloo/rapfi) and verify their exact SHA-256 digests:

- `b24_rotary.onnx` (`v3 FP16` champion graph): `10240d3b4547bd052a38fed7584bc48e3ca724755791afdd9b08415a8d8a351b`
- `pbrain-rapfi-orig.exe` (`Mix9SVQ 250615` baseline): `4a7df75375d2a5993ea8f55457c16c237f0627c2c4326eed3837461f5de22462`

---

## Citation

If you use **Omega-GPU** or our verification datasets in your research, please cite:

```bibtex
@article{shi2026omegagpu,
  title   = {Omega-GPU: Unifying Proof-DAG Neural MCTS and Asynchronous Alpha-Beta Tactical Shielding for Gomoku and Renju},
  author  = {Shi, Zhihao},
  year    = {2026},
  note    = {School of Information and Network Engineering, Anhui Science and Technology University, Bengbu 233000, China. Code: https://github.com/fengyi-doro/omega-gpu}
}
```
