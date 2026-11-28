**32/32 局已完成。** 独立裁判按 Standard 和含递归禁手的 Renju 规则复验了 **5,328 手**（含开局），确认 **0 非法着、0 超时、0 异常终局**。全部 JSON 与 PSQ 棋谱逐手一致。[完整实验报告](C:/Users/43585/.gemini/antigravity/scratch/rapfi-plus/omega_gpu/vs_4090_katagomo/REPORT.md) · [独立复验记录](C:/Users/43585/.gemini/antigravity/scratch/rapfi-plus/omega_gpu/vs_4090_katagomo/measured/independent_replay.json)

| 实验组 | Omega 胜–和–负 | 得分 | 得分率 |
|---|---:|---:|---:|
| `same_card_v400` | 4–9–3 | 8.5/16 | 53.1% |
| `vs_rtx4090_v1800` | 2–7–7 | 5.5/16 | 34.4% |

补跑四局中，Omega 在 `R903-0` 执黑负（84 手），`R903-1` 执白胜（114 手），`R905-0` 执黑负（82 手），`R905-1` 执白负（69 手）。

原有 28 局的 56 份棋谱文件 SHA-256 全部吻合。`R903-0` 重启前仅留下第 26 手摘要，`R903-1` 首次尝试遇到 Windows 写盘中断，两局均保留中断记录并按原开局、原执色重赛。续跑全程独占本机 Intel Arc B390，对局与复验进程仅使用逻辑核 `0–11`，未干预 E 核 `12–15` 上的 `Idle` 进程。