**四臂 80 局全部完成，`v5_base` 以 21 胜 3 和 0 负胜出。整场门控未通过零超时条件。** `scripts/replay.py` 独立复验了 80/80 局、7,160 个计时回合，确认 **3 次超时、0 非法着、0 裁判分歧、0 JSON/PSQ 差异**。[完整门控报告](C:/Users/43585/.gemini/antigravity/scratch/rapfi-plus/omega_gpu/v5/gate_reserve/GATE_REPORT.md)

| 配置 | 无禁 胜–和–负 | 连珠 胜–和–负 | 综合实胜率 | 综合得分率 | 超时 |
|---|---:|---:|---:|---:|---:|
| **Base** | **13–3–0** | **8–0–0** | **21/24 = 87.50%** | **22.5/24 = 93.75%** | **0** |
| Mix9 | 13–3–0 | 5–1–2 | 18/24 = 75.00% | 20/24 = 83.33% | 0 |
| κ=0.08 | 9–5–2 | 8–0–0（复用） | 17/24 = 70.83% | 19.5/24 = 81.25% | 1 |
| κ=0.15 | 11–1–4 | 8–0–0（复用） | 19/24 = 79.17% | 19.5/24 = 81.25% | 2 |

**`R02_1` 在白第 20 手前已经必败。** 关闭和开启 RootMix9 都走 `L6`，根界均为 `[-1,-1]`。两次 8T Shield 都返回 `H7`、深度 27、`−M16`。独立证明覆盖 **206/206 个合法白着**，包括 `H7`。连珠黑白权重与坐标核查中，413 个空点的策略分数与原版逐点一致。原六局全部保留。[逐着证明](C:/Users/43585/.gemini/antigravity/scratch/rapfi-plus/omega_gpu/v5/gate_reserve/R02_before20_proof.json)

Mix9 的连珠成绩低于 Base，因此两个 κ 臂均关闭 RootMix9，各自实打 16 局无禁。**报告已冻结优胜参数 `OMEGA_ROOT_ORBIT=0`、`OMEGA_ROOT_MIX9=0`、`OMEGA_STD_DRAW_CONTEMPT=0.00`。** 因全赛出现 3 次超时，现有正式部署默认值保留。逐局胜和负转换、平均步时、平均访问数及三次超时的原始计时均已写入报告。[冻结参数文件](C:/Users/43585/.gemini/antigravity/scratch/rapfi-plus/omega_gpu/v5/gate_reserve/selected_profile.cfg)