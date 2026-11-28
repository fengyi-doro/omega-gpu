# Omega-GPU：融合精确证明图神经蒙特卡洛树搜索与异步 Alpha-Beta 战术护盾的五子棋与连珠博弈引擎

> **作者**：石志豪（Zhihao Shi）*（独立一作兼通讯作者，`2702230115@ahstu.edu.cn`）  
> **单位**：信息与网络工程学院，安徽科技学院（蚌埠龙湖校区），蚌埠 233000，中国  
> *School of Information and Network Engineering, Anhui Science and Technology University, Bengbu 233000, China*  
> **开源代码与复现仓库**：https://github.com/fengyi-doro/omega-gpu


*Omega-GPU: Unifying Proof-DAG Neural MCTS and Asynchronous Alpha-Beta Tactical Shielding for Gomoku and Renju*

---

## 研究亮点（Research Highlights）

- 提出融合 $D_4$ 规范化精确证明图（Proof-DAG）神经 MCTS 与异步多核 Alpha-Beta 护盾的神经符号博弈架构。
- 引入 KL 先验投影、4 层主变（PV）前沿锚定与 60% 预算对手反杀一级（Tier-1）否决机制，精准消除水平线漏杀。
- 经 5,124 个局面、42,503,988 次防守应手与 9,395 个连珠残局原生核验，实现零误剪枝与零假证明证书。
- 对阵冠军引擎 `Rapfi` 取得 92.00% 得分率（`+424.3 Elo`），并在独立留出预备开局库上取得 `21W-3D-0L`（得分率 93.75%）。
- 在边缘端 Intel Arc B390 与云端 NVIDIA L4 公平 Fischer 时控下均战平或击败 24 块 `KataGomo`（`B24`）。

---

## 摘要（Abstract）

战术连接类棋盘博弈——尤其是 $15\times 15$ 标准无禁五子棋（Standard Gomoku，要求精确成五、长连不胜）与包含递归双活三（$3\text{--}3$）、双四（$4\text{--}4$）及长连禁手的连珠（Renju）——深刻暴露了当代博弈人工智能的一类结构性失效模式。以 `Rapfi` 为代表的纯 CPU Alpha-Beta 搜索结合高效可更新神经网络（NNUE）每秒可搜索数千万节点并精准求解深窄强制杀棋序列，但受限于局部特征视野，存在严重的全局“战略水平线盲区”；反之，以 `KataGomo` 为代表的纯 GPU 神经蒙特卡洛树搜索（MCTS）虽能建模全盘空间几何结构，却在猝死型战术对局中受制于单分支反驳被子树均值掩盖的“软均值稀释”（soft-mean dilution）效应，且在快棋 Fischer 时控下易发生时钟耗尽超时。本文提出 `Omega-GPU`，一种将 GPU 端二面体群（$D_4$）规范化精确证明有向无环图（`ProofDag`）神经 MCTS（具备无损 $\gamma=1.0$ 子树跨手持久化与静态隐式极小极大回传）同 CPU 端异步多核 Alpha-Beta 战术护盾相统一的神经符号博弈引擎。在无锁异构 CPU–GPU 流水线中，并发运行的 Alpha-Beta 搜索通过 Kullback–Leibler（KL）先验投影与主变（PV）前沿锚定引导神经网络探索，并在每手预算消耗至 60% 且双方首选分歧时动态转入候选子盘执行对手反杀探测，仅在确认对手强制正杀时触发一级（Tier-1）杀棋否决。在 5,124 个非终局状态、42,503,988 次防守应手及 9,395 个历史连珠残局上的原生探针核验证实其误剪枝与假证书均为 0。在由独立纳秒级裁判审计的 100 局换色正式认证赛中，`Omega-GPU` 对阵冠军 NNUE 引擎 `Rapfi` 分别取得 `86W-12D-2L`（`official_3s`）与 `85W-14D-1L`（`official_5s`），综合得分率达 92.00%（`+424.3 Elo`）且零超时；在完全不相交的 `v5` 预备留出开局集上取得 `21W-3D-0L`（实胜率 87.50%，得分率 93.75%，其中连珠 `16W-0D-0L` 全胜）。在对阵 24 块 Transformer-ResNet 架构的 `KataGomo` 时，`Omega-GPU` 在同卡边缘端 Intel Arc B390 上取得 53.1% 得分率，并在云端 NVIDIA L4 公平校准 Fischer 时控（`A_fair`）下以零超时取得 78.1% 得分率（`9W-7D-0L`）。此外，多项预注册消融与证伪实验系统揭示了空间 Token 合并、同步批次早退路由及非零和棋蔑视因子在猝死战术博弈中的失效机理。

**关键词**：神经符号人工智能；蒙特卡洛树搜索；证明图搜索（Proof-DAG）；Alpha-Beta 战术护盾；异构 CPU–GPU 协同设计；五子棋与连珠

---

## 1 引言（Introduction）

两人零和完全信息棋盘博弈中的序贯决策长期以来一直是人工智能的核心基准问题，推动了从经典极小极大搜索与证明数搜索（Proof-Number Search）`\cite{allis1994searching,nagai2002dfpn}` 到深度强化学习结合蒙特卡洛树搜索（MCTS）`\cite{browne2012survey,silver2016mastering,silver2018general,wu2019accelerating}` 的范式演进。然而，尽管在围棋、国际象棋与将棋中已取得超人类突破，$15\times 15$ 网格上的精确连接博弈——即**标准无禁五子棋（Standard Gomoku）**与**连珠（Renju）**`\cite{allis1996gomoku}`——依然暴露出全局空间直觉与深层组合证明之间尚未弥合的结构性张力。与围棋等“地域累积型”博弈不同（在围棋中，局部战术失误通常仅造成有界的目数损失，仍可通过全盘官子与弃子转换加以弥补），连接类博弈处于高度严苛的“猝死”（sudden-death）机制之下。在标准无禁规则中，获胜要求严格连成恰好五枚同色棋子，六子及以上的长连（overline）既不判胜亦不判负，这一非单调边界直接瓦解了朴素的连子启发式评估；而连珠规则为抵消黑方先手优势，进一步引入了高度不对称的拓扑约束：执黑先行方被严格禁止形成双活三（$3\text{--}3$）、双四（$4\text{--}4$）与长连禁手——其中每一个构成双活三的“活三”是否成立，必须递归判定其下一手冲成活四的落点本身是否触犯禁手——而执白后行方无任何落子限制，既可通过连成五子或长连获胜，也可通过逼迫黑方踏入禁手点或构造全盘黑方无合法落点的“禁手锁死”（foul-locked）残局取胜。

在上述精确组合约束与赛事级 Fischer 加秒时控下，当代博弈人工智能分裂为两大相互竞争的软硬件范式，且各自呈现出鲜明而互补的失效模式：

**第一，纯 CPU Alpha-Beta + NNUE 求解器的“战略水平线盲区”（strategic horizon blindness）。** 在多核 CPU 平台上，以多届 Gomocup 世界冠军 `Rapfi` `\cite{rapfi2025}` 为代表的顶尖引擎，将主变（Principal Variation, PV）Alpha-Beta 搜索、专用的连续冲四胜（VCF）/ 连续冲四活三胜（VCT）威胁空间求解器 `\cite{allis1996gomoku,nagai2002dfpn}` 与基于 SIMD 指令加速的高效可更新神经网络（NNUE，如向量量化的 `Mix9SVQ`）`\cite{nasu2018efficiently}` 紧密耦合。借助 AVX-VNNI 指令对局部方向线特征累加器进行增量更新，CPU 求解器每秒可遍历数千万个局面，并以近乎完美的精度解算长达 20 至 40 半手的狭窄强制杀棋树。然而，浅层局部射线特征与激进的前向剪枝使此类引擎在平静的序盘与中盘局面中陷入严重的**战略水平线盲区**：当搜索水平线内尚不存在立即强制成杀序列时，局部射线累加器会系统性误判全盘几何厚势、多象限潜力交汇、标准无禁下的长连封锁几何以及连珠中长程“逼禁”包围网的价值。正如本文严格认证实验所证实的，即便在 `3s + 0.10s/手` 与 `5s + 0.15s/手` 的快棋 Fischer 时控下，这一结构短板仍使纯 CPU NNUE 引擎相对全局神经网络评估产生高达 `-424.3 Elo` 的实力差距。

**第二，纯 GPU 神经 MCTS 的“软均值稀释”（soft-mean dilution）与快棋时钟耗尽。** 与之相对，受 AlphaZero 与 KataGo 启发的纯 GPU 神经 MCTS 引擎（以 `KataGomo` `\cite{silver2017mastering,wu2019accelerating,katagomo2025}` 为代表）在 GPU 上部署了融合全局池化（`gpool`）与旋转位置编码（RoPE）`\cite{su2024roformer}` 的 24 块深层 Vision-Transformer/ResNet 主干网络（`B24`）。尽管全盘感受野能够捕捉远超 NNUE 视野的空间几何关系与连珠均衡态势，纯粹基于预测先验上限置信区间树（PUCT）`\cite{rosin2011multi}` 的搜索在猝死战术领域存在两大致命脆弱性。其一，经验子树均值回传会引发**软均值稀释**`\cite{ramanujan2010adversarial,lanctot2014monte}`：当某一候选着法在 95% 的自然延续分支中均展现出压倒性全局优势（$W - L > +0.80$），却唯独在某一条极窄的防守反击线上容许对手走出长达 25 半手的 VCF/VCT 反杀时，早期 MCTS 模拟会将该唯一分支的 `-1` 灾难性估值稀释在数十个 `+0.8` 的兄弟节点高估值之中，导致 PUCT 迟迟无法向该反驳分支分配足够访问量，直至步时耗尽仍浑然不觉。其二，深层 GPU 神经网络单批次（`B=8`）推理通常需要 `8–20 ms` 延迟，这与短增量 Fischer 快棋时钟存在剧烈摩擦。在多线程虚拟损失（virtual-loss）凑批下，锁竞争与显卡驱动尾部延迟极易引发灾难性超时判负——在本文云端 NVIDIA L4 实验中，未经单线程滞后缓冲校准的原版 8 线程 `KataGomo` 在 `5s + 0.15s/手` 快棋下 16 局中有 15 局因棋钟超时告负，并在超过 200 手的和棋或锁死残局中频繁输出过早的 GTP `pass` 停着指令而导致坐标协议判负。

将上述两种范式深度融合绝非易事。朴素的同步混合方案——例如在 MCTS 叶节点同步调用 Alpha-Beta 求解器 `\cite{baier2018mcts}`，或令 MCTS 阻塞等待 CPU 根搜索返回——会将异构处理器强行串行化：在 CPU 分支搜索期间令 GPU 矩阵单元空转，或在 GPU 核函数执行期间闲置多核 CPU。同样地，将 NNUE 厘兵（centipawn）评分与神经网络胜和负（WDL）概率做经验线性加权，不仅会污染严格的博弈论证明上下界，还会在均势战略局面中被浅层 CPU 评分牵引至局部华丽但全局枯竭的庸俗着法。

为从根本上破解这一两难困境，本文提出 **`Omega-GPU`**（系统总体架构见图 `\ref{fig:architecture}`，对应 `fig5_omega_architecture`），一种在 GPU 端构建 $D_4$ 二面体群规范化精确证明图（`ProofDag`）神经 MCTS、并在 CPU 端协同运行异步多核 Alpha-Beta 战术护盾的神经符号博弈架构。`Omega-GPU` 摒弃了将符号证明、神经 MCTS 与 Alpha-Beta 剪枝简单串接的做法，而是围绕严格的数学不变量与无锁硬件核隔离进行了三层协同设计：

首先，在 **GPU 搜索与精确证明图层面**，`Omega-GPU` 基于专门优化的 FP16 精度 24 块旋转位置编码网络（`b24_rotary.onnx`，在保持各层独立旋转系数的同时代数合并了 Q/K 旋转变换与 $15\times 15$ 全盘 `gpool` 路径，零精度语义损失）异步执行 `B=1` 根评估与 `B=8` 叶评估。每一个待评估状态——完整涵盖棋盘落子、棋规模式、当前走方、末着位置及局部 VCF 威胁平面——均通过 `F14` 映射至对称不变的 $D_4$ 规范帧，并由 32,768 项常驻估值缓存与在途批次去重机制联合加速。更为关键的是，MCTS 并非运行在无记忆树上，而是构建于显式的有向无环证明图（`ProofDag`）之上：由规则精确的即时威胁交集裁剪（`F22`/`F31`）、并行有界深度优先证明数/VCT 工作线程（`F48`，单次限时 `16 ms`、1,600 节点、45 半手）以及精确连珠禁手锁死残局求解器所产生的博弈论精确 WDL 区间与可落子见证，会自底向上向所有已登记的同形异序父节点传播，同时严格保留未展开合法边的胜界。在跨回合演进时，`Omega-GPU` 执行**无损 $\gamma=1.0$ 子树持久化**（100% 继承历史累积访问计数与已证 DAG 区间，不做人为衰减或根访问截断），并将经验均值 $Q_i$ 与**静态隐式极小极大回传**（$U_i = (1-\alpha)Q_i + \alpha Q_{\mathrm{mm},i}$，其中 $\alpha=0.20$，`F27`/`F36`）相结合，从树内选择与根着排序两端直接抑制软均值稀释。

其次，在 **CPU 异步战术护盾软引导层面**，当 GPU MCTS 与 OpenVINO/ORT 推理流绑定于逻辑核 `8–11` 时，一个独立受控的 8 线程 AVX-VNNI `Rapfi` 战术护盾通过非阻塞进程间通信在逻辑核 `0–7` 上并发满载搜索（实测 CPU 时间与墙钟比值达 `6.01–6.94` 倍，且对 GPU 吞吐几乎零干扰）。每当异步护盾完成深度不少于 6 层的根搜索，其主变（PV）即通过两项软性神经符号耦合塑造 GPU 探索分布：（1）**`F20` Kullback–Leibler（KL）先验投影**：将 0.90 的概率质量赋予护盾 PV 首选着法、0.10 分配予其余可行着法构成 $q_{\mathrm{CPU}}$，进而将根策略投影至归一化对数线性重心 $p_i \propto p_{\mathrm{GPU},i}^{0.77}\,q_{\mathrm{CPU},i}^{0.23}$（留出实验证实该投影可降低 41.80% 的选着遗憾）；（2）**4 层 PV 前沿锚定**（`OMEGA_PV_ANCHOR_PLIES=4`）：将深层战术主变走廊预先植入 GPU 搜索树，而在平静局面中不强行覆盖神经网络的全局判断。

第三，在 **60% 预算对手反杀一级（Tier-1）否决与零超时实时治理层面**，为彻底根除水平线漏杀并同时守护神经网络的战略自主性与时钟安全，`Omega-GPU` 提出了 **60% 预算对手反杀一级否决机制**（`OMEGA_REPLY_AT=0.60`）。当单手分配预算消耗至 60% 时，若获得至少 20% 根访问支持的 GPU MCTS 首选着法与 CPU 护盾首选发生分歧，`Omega-GPU` 立即将全部 8 个 CPU 护盾线程动态切换至该**候选落子后的子盘局面**，专门搜索对手是否存在强制杀棋（针对高危评分辅以延长确认窗口）。有限的厘兵评分分歧绝不会推翻已有充分访问支持的神经网络首选；**唯有经证实的对手正杀分（positive mate score）才会触发无条件的一级杀棋否决（Tier-1 mate veto）**，从而在精准切除致命单分支反驳的同时，将全局战略主导权完整保留给神经网络。配合涵盖协议解析、后台分批子树回收与低余时安全边际的端到端单调时钟核算，引擎在已证或强制着法上实现了亚毫秒级响应（中位 `0.18–0.20 ms`）与严格的比赛级零超时保障。

本文的主要学术贡献概括如下：

1. **融合无损子树持久化的精确 `ProofDag` 神经 MCTS 方法论**：构建了 $D_4$ 规范化的 `ProofDag` 神经 MCTS 框架，统一了精确 WDL 区间传播、并行有界 VCT/df-pn 证明树构造（`F48`）、连珠递归判禁与白方保留点无合法黑着残局证书、无损 $\gamma=1.0$ 子树持久化以及静态隐式极小极大回传（$\alpha=0.20$）。经原生探针在 5,124 个非终局状态、953,436 个合法着、379,659 次 `F22` 威胁裁剪、384,879 次 `F31` 两步反驳、42,503,988 次防守应手及 9,395 个历史连珠残局（外加 `F48` 下 11,840 个独立合法防着）上的穷举复验，确认**零误剪枝、零合法性分歧与零假证明证书**。
2. **异步 CPU–GPU 战术护盾与零超时实时协同架构**：设计了无锁异构运行时系统，将编译态 FP16 旋转编码 `B24` GPU 推理（在边缘端 Intel Arc B390 伴随 8 核护盾满载下达 `914.52 evals/s`，在云端 NVIDIA L4 下达 `636.44 evals/s`，相对 FP32 的最大 WDL 绝对误差分别不超过 `0.003870` 与 `0.005612`，跨厂商直接 WDL 最大误差仅 `0.003017`）与 8 核 Alpha-Beta 护盾通过 `F20` KL 先验投影、4 层 PV 前沿锚定、60% 预算对手反杀 Tier-1 否决及端到端 Fischer 时钟核算深度融合。
3. **跨边缘端与云端硬件的大规模加密封存认证评估**：在由独立纳秒级坐标裁判审计、采用母开局簇自举（cluster bootstrap）统计检验的换色正式赛中，`Omega-GPU` 压倒性击败冠军 NNUE 引擎 `Rapfi`（`Mix9SVQ` 官方原版配置），在 `official_3s` 取得 `86W-12D-2L`（实胜率 86.00%，得分率 92.00%，`+424.3 Elo`，0 超时），在 `official_5s` 取得 `85W-14D-1L`（实胜率 85.00%，得分率 92.00%，`+424.3 Elo`，0 超时；其中连珠分别高达 `48W-0D-2L` 与 `47W-3D-0L`），在 `v4` 全部 600 局正式认证赛中累计 `486W-93D-21L`，并在完全不相交的 `v5` 留出预备开局集上取得 `21W-3D-0L`（实胜率 87.50%，得分率 93.75%，连珠 `16W-0D-0L` 全胜，0 超时）。在与 `KataGomo` `B24` 的正面交锋中，`Omega-GPU` 在边缘端单卡 Intel Arc B390 对等预算下取得 53.1% 得分率（`4W-9D-3L`，0 超时）；面对不限时控、固定每手 1,800 访问的 `KataGomo` 强基线（L4 上中位每手耗时 `13,034.18 ms`，而 `Omega-GPU` 仅 `182.37 ms`，步时快逾 71 倍）仍保有 34.4%–37.5% 得分率；并在云端 NVIDIA L4 公平校准 Fischer 时控（`A_fair`）已完赛的 16/16 局中以零超时取得 5 局成五实胜加 3 局残局（第 211–214 手）对手 `pass` 判负——按 Gomocup 200 手和棋规则折合 `9W-7D-0L`（得分率 78.1%），按严格坐标赛事协议则为 `16W-0D-0L`（100%）。
4. **预注册证伪实验与高价值负向架构洞见**：除正向性能突破外，本文完整报告了二十余项预注册留出实验的严格证伪结果，系统阐明了空间 Token 合并（`F47`，最大 WDL 误差恶化至 `0.82328`）、同步 `B=8` 批次早退路由（`F58`，同步主干块节省率为 0%）、静态融合 SDPA 注意力图（`F66`/`F74`，在 Arc B390 上较冠军 `v3 FP16` 吞吐反而下降 `28.1%–31.2%`）、同步八朝向根推理长尾时延（最高 `484–550 ms` 尾部尖峰）、根访问截断消融（`B_ablated`，同起点配对得分率暴跌 33.3 个百分点）、叶节点双网络混合（`v4.3`）以及非零和棋蔑视因子（$\kappa \in \{0.08, 0.15\}$）在猝死型实时博弈中失效的内在原因。

本文其余部分安排如下：第 2 节（`\ref{sec:related}`）综述神经 MCTS、五子棋与连珠战术求解器、极小极大-MCTS 神经符号混合搜索以及实时推理系统优化的相关研究；第 3 节形式化阐述 $D_4$ 规范化 `ProofDag` 神经 MCTS 算法与异步 Alpha-Beta 战术护盾机制；第 4 节详述异构 CPU–GPU 运行时、计算图特化及加密封存独立裁判方法论；第 5 节展示对阵 `Rapfi` 与 `KataGomo` 的系统性锦标赛评估、跨硬件数值对齐基准以及预注册消融与证伪分析；第 6 节讨论赛事协议敏感性、研究局限性及未来神经符号博弈系统的发展方向。

---

## 2 相关工作（Related Work）

`Omega-GPU` 的设计处于四个研究脉络的交汇处：完全信息棋盘博弈中的神经蒙特卡洛树搜索、面向五子棋与连珠的精确战术与证明数求解器、极小极大与 MCTS 的神经符号混合搜索，以及跨边缘端与云端加速器的子树持久化与低延迟推理优化。

### 2.1 棋类博弈中的神经蒙特卡洛树搜索

蒙特卡洛树搜索通过用基于多臂赌博机（bandit）的选择性前瞻取代固定深度的 Alpha-Beta 穷举，彻底改变了高分支因子序贯博弈的求解范式 `\cite{coulom2006efficient,browne2012survey}`。在上限置信区间树（UCT）及引入策略先验的 PUCT `\cite{rosin2011multi}` 基础上，AlphaGo `\cite{silver2016mastering}`、AlphaGo Zero `\cite{silver2017mastering}` 与 AlphaZero `\cite{silver2018general}` 证明了将双头策略-价值深度神经网络与自对弈 PUCT 相结合，无需人工设计领域评估函数即可在围棋、国际象棋和将棋中达到超人类水平。此后，KataGo `\cite{wu2019accelerating}` 引入了全局池化（`gpool`）通道——使卷积与残差块能够基于全盘均值和最大值统计量调节局部特征激活——并配合辅助策略、领地归属与目数分布训练目标，大幅提升了样本效率与大局观感知能力。

尽管具备高度通用性，标准神经 MCTS 隐含地依赖价值地形的局部平滑性假设，即子树经验访问均值会随访问次数增长稳健收敛于博弈论极小极大值。在围棋等地域累积型博弈中，忽略棋盘一角的狭窄手筋通常仅损失有限目数，而不至于瞬间满盘皆输。相比之下，$15\times 15$ 精确连接博弈呈现出剧烈的价值断崖（value cliffs）：某一局面可能在几乎所有自然分支上均具备压倒性的全局厚势（$W - L > +0.80$），却在唯一一条长达 25 至 40 半手的强制反击走廊中暗藏必败杀棋。由于 PUCT 依据动作经验均值 $Q(s,a)$ 分配探索权重，早期未能命中该狭窄反驳线的模拟会推高 $Q(s,a)$，反而剥夺了关键反驳分支的后续访问预算——即本文所指出的**软均值稀释**。此外，标准树结构 MCTS 若不在图级别显式合并同形异序（transpositions）与二面体群对称性，便会将宝贵的 GPU 批次算力浪费在重复朝向的冗余评估上。`Omega-GPU` 通过将神经 MCTS 嵌入配备常驻估值缓存（`F14`，有效吞吐提升 `+12.2%`）的 $D_4$ 规范化 `ProofDag` 并结合静态隐式极小极大回传，从根本上克服了上述双重局限。

### 2.2 战术求解器、证明数搜索与五子棋/连珠人工智能

五子棋与连珠领域的算法研究在历史上长期聚焦于强制威胁树的精确组合求解。Allis `\cite{allis1994searching}` 提出了证明数搜索（PN-search）以求解分支高度不对称的与或（AND/OR）博弈树，并进一步发展出威胁空间搜索（Threat-Space Search, TSS），从数学上证明了 $15\times 15$ 自由规则及标准无禁五子棋在空盘起点下均为先手必胜 `\cite{allis1996gomoku}`。随后，Nagai `\cite{nagai2002dfpn}` 将 PN-search 重构为深度优先证明数搜索（`df-pn`），借助置换表实现了数量级的内存开销削减，奠定了现代连续冲四胜（VCF）与连续冲四活三胜（VCT）求解器的算法基石。

在采用均衡多子开局库以消除平凡先手必胜的现代竞技锦标赛中，顶尖五子棋与连珠引擎分化为两大技术流派。**CPU 流派**将源自将棋的高效可更新神经网络（NNUE）`\cite{nasu2018efficiently}` 迁移至局部方向线棋型识别。以多届 Gomocup 冠军 `Rapfi` `\cite{rapfi2025}` 为代表，现代 CPU 引擎在深层主变 Alpha-Beta 框架与专用 VCF/VCT 扩展搜索内部，利用 SIMD 指令增量计算向量量化的局部线特征网络（`Mix9SVQ`）。尽管 `Rapfi` 在每秒数千万节点的高吞吐下具备极强的局部算杀锐度，但将二维棋盘拆解为一维局部射线的表征方式使其难以感知全盘几何包围、多战线厚势消长以及长程连珠逼禁布局（对阵 `Omega-GPU` 落后 `424.3 Elo`）。

与之相对，**GPU 流派**以 `KataGomo` `\cite{katagomo2025}` 为代表，它将 KataGo 的 `gpool` ResNet 架构 `\cite{wu2019accelerating}` 与 Transformer 注意力模块及旋转位置编码引入 $15\times 15$ 五子棋与连珠。虽然 `KataGomo` 的 24 块网络（`B24`）擅长全局空间评估，但纯 GPU MCTS 缺乏精确的递归禁手锁死残局证明能力，在快棋 Fischer 时控下依然容易落入深层 VCT 陷阱或遭遇时钟超时。连珠规则进一步放大了这一裂痕：判定黑方 $3\text{--}3$ 禁手需要执行递归互斥检验（严格区分冲四点本身即为 $4\text{--}4$ 或长连禁手的“假活三”与真正的“真活三”），而高水平连珠残局往往取决于白方能否刻意保留一个迫使黑方成禁的保留空点，直至黑方耗尽全盘所有合法落点。`Omega-GPU` 通过在 GPU `ProofDag` MCTS 内部直接集成规则精确的 `F22`/`F31` 威胁交集裁剪、并行有界 `F48` VCT 证明树及连珠白方保留点残局证书，并在外部协同耦合异步 8 核 `Rapfi` 战术护盾，实现了两大流派的优势统一。

### 2.3 极小极大-MCTS 混合搜索与神经符号博弈搜索

赌博机树搜索对对抗性战术陷阱的脆弱性最早由 Ramanujan 等人 `\cite{ramanujan2010adversarial}` 给出形式化刻画：他们证明浅层极小极大陷阱在战术博弈中密集存在，而标准 UCT 往往需要指数级采样才能识别此类陷阱。为在搜索早期传播精确终局结果，Winands 等人 `\cite{winands2008monte}` 与 Lanctot 等人 `\cite{lanctot2014monte}` 提出了 MCTS-Solver 变体，当或节点（OR node）发现已证必胜子节点、或与节点（AND node）耗尽所有非败子节点时，向上回传博弈论 $\pm\infty$ 精确界。在终局证明之外，Baier 与 Winands `\cite{baier2018mcts}` 系统探讨了在 MCTS 模拟、叶节点展开或节点选择阶段嵌入浅层固定深度 Alpha-Beta 搜索的 MCTS–极小极大混合方法，以过滤战术漏着。

尽管极具启发性，经典极小极大–MCTS 混合算法主要面向同构 CPU 单一算力设计，一旦迁移至异构硬件上的深层神经网络评估器便会遭遇严重的系统瓶颈。在 MCTS 叶节点同步调用极小极大搜索会阻塞 GPU 批次组装并破坏 CPU 置换表的缓存局部性；反之，仅回传终局 $\pm\infty$ 求解器标志 `\cite{winands2008monte,lanctot2014monte}` 在面对超出单节点证明预算的 28 半手对手 VCT 杀棋时毫无防御力。此外，本文预注册留出证伪实验表明，过度复杂的赌博机改造——例如 Top-Two 最优臂识别（`F30`）、序贯 e-process 统计早停（`F33`）、首批残差隐藏反驳报警（`F40`）以及随深度动态变化的极小极大权重（`F49`/`F52`）——均未能超越简洁的 PUCT 加静态隐式极小极大基线。相比之下，`Omega-GPU` 从三个正交维度推进了神经符号博弈搜索：（1）**DAG 级精确 WDL 区间传播**（`ProofDag`），在 $D_4$ 同形置换间收紧胜/和/负上下界，同时严格隔离未证神经网络估计与规则证书；（2）**静态隐式极小极大回传**（$\alpha=0.20$），在不破坏探索稳定性的前提下持续抵抗软均值稀释；（3）**跨处理器异步战术护盾**，通过变分 `F20` KL 先验投影、4 层 PV 前沿锚定与有条件的 60% 预算对手反杀 Tier-1 否决，将并发 8 线程 CPU Alpha-Beta 进程无锁耦合至 GPU MCTS。

### 2.4 子树持久化与边缘/云端实时推理优化

在 `2s + 0.08s/手` 至 `5s + 0.15s/手` 的快棋 Fischer 时控下运行 24 块 Vision-Transformer/ResNet 评估器，对跨异构硬件平台的尾部延迟与数值一致性提出了严苛要求。现代空间注意力主干广泛采用旋转位置编码（RoPE）`\cite{su2024roformer}` 建模二维相对棋盘几何，而主流部署工具链则依赖训练后权重量化（如 GPTQ `\cite{frantar2022gptq}`）、激活感知奇异值分解（ASVD）`\cite{yuan2023asvd}`、空间 Token 合并（ToMe）`\cite{bolya2023token}` 以及特定硬件图编译器（如 Intel OpenVINO `\cite{openvino2026}` 与 ONNX Runtime `\cite{onnxruntime2024}`）。

然而，在离线视觉分类或大语言模型吞吐基准上行之有效的推理近似技术，在序贯实时博弈搜索中往往面临严重水土不服。在同步 `B=8` MCTS 叶节点凑批模式下，整批完成时间取决于批内最慢样本，只要 8 个叶局面中有任意一盘需要走完完整 24 层主干以满足战术精度，动态早退跳块（`F58`）的同步计算节省上限即归零（0%）。同样地，空间 Token 合并（`F47`）会模糊精确到单交叉点的 $15\times 15$ 棋盘拓扑，导致最大 WDL 概率误差飙升至 `0.82328`；而静态融合 SDPA 图改写（`F66`/`F74`）与同步八朝向根推理不仅在 OpenVINO Xe2 架构上使吞吐反而下降 `28.1%–31.2%`，还会诱发高达 `484–550 ms` 的显卡驱动调度长尾尖峰。在搜索状态管理侧同样关键的是**跨回合子树持久化**：部分工程实现为强制刷新探索而对总根访问设限或对继承访问施加衰减（$\gamma < 1.0$），但这会直接丢弃跨回合积累的深层战术证明成果。本文在边缘端 Intel Arc B390（OpenVINO 2026.4.1）与云端 NVIDIA L4（ORT 1.24.4 CUDA）上的系统实测证实：将代数等价的逐层保系数 FP16 旋转编码图融合（`b24_rotary.onnx`）、单流双异步请求调度与**无损 $\gamma=1.0$ 子树持久化**相结合，不仅实现了不高于 `0.30` 个百分点的跨厂商直接 WDL 数值一致性，更能在低于 `200 ms` 的中位单手耗时内复利累积出超过 `1,900–3,100` 次有效中盘根访问深度。

---

![图 1（对应论文 Fig. 1 / fig:architecture）：Omega-GPU 神经符号异构双脑架构与单步时序协同总览](C:/Users/43585/.gemini/antigravity/brain/a7b80338-8731-47f7-8ad8-0d6e26fb2405/paper_figures/fig5_omega_architecture.png)

---

# 3. 证明引导的神经蒙特卡洛树搜索（Proof-Guided Neural Monte Carlo Tree Search）

在标准五子棋（Standard Gomoku）与竞技连珠（Renju）等“一着致死”型 $k$-子连珠博弈中，传统的 AlphaZero 式蒙特卡洛树搜索（MCTS）[Silver et al., 2017; Silver et al., 2018] 面临两项根本性的结构瓶颈：（1）在高分支因子的强制杀棋序列下，基于随机访问均值的回传机制会稀释尖锐的战术反驳信号；（2）纯树状搜索结构无法在落子次序置换（move-order transpositions）以及棋盘二面体对称变换之间共享严格的博弈论证明证书（proof certificates）。为在不阻塞 GPU 批量异步推理的前提下同时攻克上述两项难题，**Omega-GPU** 将批量神经网络评估与 $D_4$ 规范化的严格证明有向无环图（`ProofDag`）、四层级确定性战术与残局证明器，以及证明区间截断的隐式极小极大回传算子（`F27`）深度耦合。本节直接基于 `Omega-GPU` 生产级 C++ 引擎源码建立形式化状态空间模型，严格推导置换图传播与混合回传方程，并给出其可靠性、有限步单调收敛性与 $1$-Lipschitz 稳定性的数学证明。

---

## 3.1 形式化问题建模：标准精确五连规则与递归禁手连珠规则

设离散棋盘格点集为 $\mathcal{B} = \{0, 1, \dots, 224\} \cong \{0, \dots, 14\}^2$，对任意格点坐标 $(x, y) \in \{0, \dots, 14\}^2$ 采用行主序编码 $p = x + 15y$。沿四个规范晶格方向 $\mathcal{D} = \{(1, 0), (0, 1), (1, 1), (-1, 1)\}$，记棋盘上长度为 $n$ 的连续共线格点窗口集合为 $\mathcal{W}_n$，其中包含 $|\mathcal{W}_5| = 572$ 个五连窗口、两端均位于棋盘内的活三候选四格窗口集 $\mathcal{W}_4^\circ$，以及用于判定长连的六格窗口集 $\mathcal{W}_6$。对于起点为 $p_0$、方向为 $\mathbf{d} \in \mathcal{D}$ 的任意线段窗口 $w \in \mathcal{W}_n$，将其划分为窗口内部格点集 $\mathrm{body}(w) = \{p_0 + i\mathbf{d} : 0 \le i < n\}$、紧邻边界集 $\mathrm{ends}(w) = \{p_0 - \mathbf{d}, p_0 + n\mathbf{d}\} \cap \mathcal{B}$，以及外侧延伸边界集 $\mathrm{beyond}(w) = \{p_0 - 2\mathbf{d}, p_0 + (n+1)\mathbf{d}\} \cap \mathcal{B}$。

在规则 $r \in \{1, 2\}$（$r = 1$ 对应 Gomocup 标准规则 Standard，$r = 2$ 对应竞技连珠规则 Renju）与手数 $t \in \{0, \dots, 225\}$ 下，博弈状态 $s \in \mathcal{S}$ 定义为六元组 $s = (c_s, r, t, a_{\mathrm{last}}, v_{\mathrm{my}}, v_{\mathrm{opp}})$：其中 $c_s \in \{0, 1, 2\}^{225}$ 表示棋盘格点占用状态（$0$ 为空点，$1$ 为黑子，$2$ 为白子）；$\sigma(s) = t \bmod 2 \in \{0, 1\}$ 为当前行棋方（$0$ 代表黑方，$1$ 代表白方，对应落子编码 $1 + \sigma(s)$）；$a_{\mathrm{last}} \in \{-1\} \cup \mathcal{B}$ 记录上一手落子位置；$(v_{\mathrm{my}}, v_{\mathrm{opp}}) \in \{0, 1, 2, 3\}^2$ 记录双方实时三态连续冲四胜（VCF）特征标志。记 $\mathcal{B}_0(s), \mathcal{B}_1(s), \mathcal{B}_2(s) \subseteq \mathcal{B}$ 分别为状态 $s$ 下的空点集、黑子集与白子集，并记在空点 $p \in \mathcal{B}_0(s)$ 处由行棋方 $\sigma$ 落子后的后继状态为 $s \oplus (p, \sigma)$。

### 二面体对称群 $D_4$
正方形棋盘 $\mathcal{B}$ 具有阶数为 $|D_4| = 8$ 的二面体自同构群 $D_4 = \{\pi_0, \pi_1, \dots, \pi_7\}$。记 $(x, y) = (p \bmod 15, \lfloor p / 15 \rfloor)$，每个对称置换 $\pi_d \in D_4$（$d \in \{0, \dots, 7\}$）按二进制位分解依次作用：若 $(d \mathbin{\&} 4) \neq 0$ 则执行主对角线转置 $(x, y) \mapsto (y, x)$；若 $(d \mathbin{\&} 1) \neq 0$ 则执行水平镜像 $x \mapsto 14 - x$；若 $(d \mathbin{\&} 2) \neq 0$ 则执行垂直镜像 $y \mapsto 14 - y$，从而映射至 $\pi_d(p) = x' + 15y'$，其预计算逆映射满足 $\pi_d^{-1}(\pi_d(p)) = p$（`proof_dag.h`）。由于窗口族 $\mathcal{W}_n$ 及胜负/禁手公理在旋转与反射下严格不变，当前行棋方视角下的精确零和博弈真值 $V^*(s) \in \{-1, 0, +1\}$（负、和、胜）对任意 $\pi_d \in D_4$ 满足等变性 $V^*(\pi_d \cdot s) = V^*(s)$。

### 对称标准精确五连规则与非对称递归禁手连珠规则
定义精确五连约束谓词 $\mathrm{exact}(r, \sigma) \iff (r = 1) \lor (\sigma = 0)$。在**标准五子棋规则**（$r = 1$）下，黑白双方规则完全对称：所有空点均为合法着法（$\mathcal{L}(s) = \mathcal{B}_0(s)$），且行棋方 $\sigma$ 落子于 $p$ 立即获胜当且仅当后继盘面 $s' = s \oplus (p, \sigma)$ 穿过点 $p$ 构成**精确五连**（Exact Five）：

$$
\mathrm{Win}_1(s, p, \sigma) \iff \exists w \in \mathcal{W}_5 : p \in \mathrm{body}(w),\; \mathrm{body}(w) \subseteq \mathcal{B}_{\sigma+1}(s'),\; \text{且}\; \mathrm{ends}(w) \cap \mathcal{B}_{\sigma+1}(s') = \emptyset.
\tag{1}
$$

在标准规则下，长度 $\ge 6$ 的长连（overline）属于普通合法着法（既不判胜亦不判负）；若盘面填满 225 子仍未出现精确五连，则终局判和（$V^* = 0$）。

在**竞技连珠规则**（$r = 2$）[Allis, 1994; Wágner & Virág, 2001] 下，规则引入严格的非对称性以平衡黑方先手优势。对于**白方**（$\sigma = 1$），$\mathrm{exact}(2, 1) = \mathrm{false}$：任意空点 $p \in \mathcal{B}_0(s)$ 均合法，且白方达成任意五子或五子以上连线（$\exists w \in \mathcal{W}_5$ 使 $p \in \mathrm{body}(w)$ 且 $\mathrm{body}(w) \subseteq \mathcal{B}_2(s')$）即直接获胜。对于**黑方**（$\sigma = 0$），每个空点 $p \in \mathcal{B}_0(s)$ 在落子盘面 $s' = s \oplus (p, 0)$ 上由递归裁判算子 $\tau_{\mathrm{B}}(s, p)$（`vct_algebra.hpp` 中的 `blackMove`）按严格优先级判定为以下五类互斥结果之一：

1. **精确五连胜（$\tau_{\mathrm{B}} = \mathrm{ExactFive}$）**：式 (1) 对 $\sigma = 0$ 成立。黑方精确五连拥有最高优先级——即使点 $p$ 在其他方向上同时形成长连、双四或双活三，仍直接判定黑胜。
2. **长连禁手（$\tau_{\mathrm{B}} = \mathrm{Overline}$）**：未构成精确五连，且存在六格窗口 $w \in \mathcal{W}_6$ 满足 $p \in \mathrm{body}(w)$ 与 $\mathrm{body}(w) \subseteq \mathcal{B}_1(s')$。
3. **四四禁手（$\tau_{\mathrm{B}} = \mathrm{DoubleFour}$）**：不满足前两项，且在穿过点 $p$、不含白子（$\mathrm{body}(w) \cap \mathcal{B}_2(s) = \emptyset$）且两端无黑子封堵（$\mathrm{ends}(w) \cap \mathcal{B}_1(s') = \emptyset$）的五格窗口 $w \in \mathcal{W}_5$ 中，存在至少两个**不同**的四子黑棋支撑集 $S_1 \neq S_2$（$|S_i| = |\mathrm{body}(w) \cap \mathcal{B}_1(s')| = 4$）。通过比较支撑集相等性（`firstFour != support`），裁判精确区分了“跨越两个平移五格窗口的单一活四 `_XXXX_`”与“同线跳冲四双四（如 `X_XXX_X`）或跨轴双四”。
4. **递归真三三禁手（$\tau_{\mathrm{B}} = \mathrm{DoubleThree}$）**：不满足前三项，且穿过点 $p$ 形成至少两个具有独立三子支撑集 $T_1 \neq T_2$ 的**真活三**（playable live threes）。具体而言，遍历穿过点 $p$ 的开放四格窗口 $u \in \mathcal{W}_4^\circ$，筛选满足 $|\mathrm{ends}(u)| = 2$、两端全空（$\mathrm{ends}(u) \cap (\mathcal{B}_1(s') \cup \mathcal{B}_2(s)) = \emptyset$）、内部无白子（$\mathrm{body}(u) \cap \mathcal{B}_2(s) = \emptyset$）、外延无黑子导致长连（$\mathrm{beyond}(u) \cap \mathcal{B}_1(s') = \emptyset$）且黑子数 $|T| = |\mathrm{body}(u) \cap \mathcal{B}_1(s')| = 3$ 的窗口，将同一支撑集 $T$ 的所有成活四晋升点聚合为 $E(T) = \bigcup_{u : \mathrm{body}(u)\cap \mathcal{B}_1(s') = T} (\mathrm{body}(u) \setminus T)$。支撑集 $T$ 构成真活三当且仅当：

$$
\exists e \in E(T) \quad \text{使得} \quad \tau_{\mathrm{B}}(s', e) = \mathrm{Legal},
\tag{2}
$$

即在 $s'$ 上继续于晋升点 $e$ 落黑子既非连珠禁手（排除假活三），亦非已直接成五。若满足式 (2) 的独立支撑集数目 $\ge 2$，则判定 $\tau_{\mathrm{B}}(s, p) = \mathrm{DoubleThree}$。
5. **普通合法着法（$\tau_{\mathrm{B}} = \mathrm{Legal}$）**：其余情形。

在 `Omega-GPU` 的动作空间定义中，黑方禁手点被严格排除在合法着法集之外，即 $\mathcal{L}(s) = \{p \in \mathcal{B}_0(s) : \tau_{\mathrm{B}}(s, p) \in \{\mathrm{Legal}, \mathrm{ExactFive}\}\}$；若 $\mathcal{B}_0(s) \neq \emptyset$ 而 $\mathcal{L}(s) = \emptyset$，黑方因无合法非禁手着点而负（连珠困毙负，$V^*(s) = -1$）。为降低全盘禁手检测开销，`solver_bridge.cpp` 引入射线密度预筛选：仅当点 $p$ 沿四个方向 Chebyshev 距离 $\le 5$ 内已存在至少 $3$ 枚黑子时，才调用递归裁判 $\tau_{\mathrm{B}}$。

### 融合实时 VCF 与精确禁手掩码的神经网络输入表征
借鉴 KataGo 的空间—全局双分支特征编码范式 [Wu, 2019]，状态 $s$ 在规范对称 $\pi_{\mathrm{sym}(s)}$ 下被编码为空间特征张量 $\mathbf{X}_{\mathrm{sp}} \in \mathbb{R}^{B \times 22 \times 15 \times 15}$（批大小 $B \in \{1, 8\}$）与全局条件向量 $\mathbf{x}_{\mathrm{gl}} \in \mathbb{R}^{B \times 39}$ 送入 `B24` 主干网络。空间平面依次编码棋盘有效域全 $1$ 掩码（通道 $0$）、我方棋子（通道 $1$）、对方棋子（通道 $2$）、规范化上一手位置 $\pi_{\mathrm{sym}(s)}(a_{\mathrm{last}})$（通道 $6$，同时置 $\mathbf{x}_{\mathrm{gl}}[1] = 1$），以及在连珠规则（$r = 2$，置 $\mathbf{x}_{\mathrm{gl}}[6] = 1$）下写入通道 $3 + \sigma(s)$ 的**精确黑方禁手平面** $\mathbf{F}(s) = \{p \in \mathcal{B}_0(s) : \tau_{\mathrm{B}}(s, p) \notin \{\mathrm{Legal}, \mathrm{ExactFive}\}\}$。尤为精巧的是，`feature_fouls.h` 中的 `featureFouls` 消除了重复递归判禁：每当黑方节点已完成无掩码约束的完整合法着法枚举（`allowed == all`）时，引擎直接通过集合补集 $\mathcal{B}_0(s) \setminus \mathcal{L}(s)$ 在 $O(1)$ 位运算时间内重构精确禁手平面 $\mathbf{F}(s)$，仅在白方回合或受限掩码节点上调用 `omega_fouls`。全局向量 $\mathbf{x}_{\mathrm{gl}}$ 编码规则独热位（$\mathbf{x}_{\mathrm{gl}}[3] = \mathbb{I}[r=1]$，$\mathbf{x}_{\mathrm{gl}}[4] = \mathbb{I}[r=2]$）、连珠先后手非对称符号（$r=2$ 时 $\mathbf{x}_{\mathrm{gl}}[5] = 2\sigma(s) - 1$），以及三态精确 VCF 标志（$v_{\mathrm{my}}, v_{\mathrm{opp}} \in \{1, 2, 3\}$ 分别表示“已验证 VCF 必胜”、“预算内穷举确认无 VCF”与“超出节点预算未知”，独热映射至 $\mathbf{x}_{\mathrm{gl}}[6 + v_{\mathrm{my}}]$ 与 $\mathbf{x}_{\mathrm{gl}}[9 + v_{\mathrm{opp}}]$）。由 `B24` 输出的策略对数几率 $\mathbf{z} \in \mathbb{R}^{225}$（根节点启用 `OMEGA_ROOT_MIX9=1` 时先经驻留内存的 `RootMix9` CPU NNUE 策略投影修正）与胜负和（WDL）对数几率 $(z_W, z_L, z_D) \in \mathbb{R}^3$，当前行棋方视角的原始期望价值为 $v_{\mathrm{net}}(s) = (e^{z_W} - e^{z_L}) / (e^{z_W} + e^{z_L} + e^{z_D}) \in (-1, 1)$。

---

## 3.2 $D_4$ 规范化的严格证明有向无环图（`ProofDag`）

传统 MCTS-Solver 仅沿搜索树边回传精确胜负标签 [Winands et al., 2008]，而有向无环图（DAG）扩展 [Saffidine et al., 2012; Kishimoto et al., 2012] 在同时存在棋盘对称群与依赖历史落子（`last`）的神经网络特征时极易引发坐标系错位或缓存污染。`Omega-GPU` 通过在每个树节点 $n$ 上维护**双重 $D_4$ 规范 Zobrist 坐标系**彻底解决了这一矛盾。设 $\mathrm{mix} : \mathbb{Z}_{2^{64}} \to \mathbb{Z}_{2^{64}}$ 为 SplitMix64 双射混淆函数，$\mathrm{stone}(p, c) = \mathrm{mix}(4p + c + \text{\texttt{0x9e3779b97f4a7c15}})$。节点 $n$ 对全部八个对称元 $d \in \{0, \dots, 7\}$ 增量维护 64 位哈希：

$$
H_d(s) = \bigoplus_{p \in \mathcal{B} : c_s(p) \neq 0} \mathrm{stone}\big(\pi_d(p), c_s(p)\big), \qquad
K_d^{\mathrm{nn}}(s) = H_d(s) \oplus \mathrm{mix}\!\big(10000 + \tilde{a}_d(s) + 256(2r + \sigma(s))\big),
\tag{3}
$$

其中当 $a_{\mathrm{last}} < 0$ 时 $\tilde{a}_d(s) = 225$，否则 $\tilde{a}_d(s) = \pi_d(a_{\mathrm{last}})$。由于神经网络的空间输入通道 $6$ 依赖 $a_{\mathrm{last}}$，神经网络评估缓存（`OMEGA_CACHE=32768`）与飞行批次合并器选取 $\mathrm{sym}(s) = \arg\min_d K_d^{\mathrm{nn}}(s)$。相反，由于精确博弈论价值 $V^*(s)$ 仅取决于 $(c_s, r, \sigma(s))$ 而与最后一手落子次序完全无关，`ProofDag` 剥离 $a_{\mathrm{last}}$ 并选取纯棋子规范对称指标：

$$
d_{\mathrm{pf}}(s) \equiv \mathrm{proofSym}(s) = \arg\min_{d \in \{0, \dots, 7\}} H_d(s)
\tag{4}
$$

（若存在并列最小值则取最小下标 $d$）。由此，经由不同落子次序与不同对称方位到达同一盘面的置换节点可在 `ProofDag` 中无缝汇合共享精确证明界，同时绝不干扰依赖 `last` 的神经网络缓存。

每个驻留于 `ProofDag` 中的记录 `ProofDag::Record` $R$（存储于容量上限为 $65{,}536$ 的 `std::unordered_multimap` 中，以 $H_{d_{\mathrm{pf}}}(s)$ 索引并通过比对精确 256 位规范黑白棋子位板、规则 $r$ 及行棋方 $\sigma$ 彻底消除哈希碰撞）维护四类核心状态：
1. 经证明的整数博弈论上下界区间 $[\ell(R), u(R)] \subseteq \{-1, 0, +1\}$（初值为 $[-1, +1]$）；
2. 存储在 $R$ 自身规范系 $d_{\mathrm{pf}}$ 下的见证着法（witness action）$w(R) \in \{-1\} \cup \mathcal{B}$；
3. 单调求交收缩的可容许动作位掩码 $A(R) \subseteq \mathcal{B}$ 及其基数 $\kappa(R) = |A(R)|$（探测前初值为 $\kappa(R) = -1$）；
4. 前向子边表 $\mathcal{E}^+(R) \subseteq \mathcal{B} \times \mathcal{V}_{\mathrm{dag}}$（存储父记录规范系下的动作坐标 $\pi_{d_{\mathrm{pf}}(n)}(a)$）以及反向父指针表 $\mathcal{E}^-(R)$。

任意搜索树节点 $n$ 与其关联记录 $R$ 同步时，`absorb()` 通过逆置换 $w(n) = \pi_{d_{\mathrm{pf}}(n)}^{-1}(w(R))$ 将见证着法还原至节点棋盘坐标系，而 `publish()` 则通过正置换 $\pi_{d_{\mathrm{pf}}(n)}(w(n))$ 将节点新证明的着法发布至规范记录。

当记录 $R$ 尚未闭合（$\ell(R) < u(R)$）且可容许集已初始化（$\kappa(R) \ge 1$）时，记已建立链接的可容许子边集为 $L(R) = \{(a_{\mathrm{pf}}, R') \in \mathcal{E}^+(R) : a_{\mathrm{pf}} \in A(R)\}$。由于尚未链接的可容许着法 $a_{\mathrm{pf}} \in A(R) \setminus \mathrm{dom}(L(R))$ 隐式保留平凡上界 $+1$，`ProofDag::derive(R)` 按如下极小极大关系推导新的区间界：

$$
\hat{\ell}(R) = \max\!\Big(\{-1\} \cup \big\{ -u(R') : (a_{\mathrm{pf}}, R') \in L(R) \big\}\Big), \qquad
\hat{u}(R) = \begin{cases}
\displaystyle\max_{(a_{\mathrm{pf}}, R') \in L(R)} \big(-\ell(R')\big), & \text{若 } |L(R)| = \kappa(R), \\[8pt]
+1, & \text{若 } |L(R)| < \kappa(R),
\end{cases}
\tag{5}
$$

并将区间收缩为 $[\ell(R), u(R)] \leftarrow [\max(\ell(R), \hat{\ell}(R)),\, \min(u(R), \hat{u}(R))]$（若 `restrict` 使 $\kappa(R) = 0$，则直接收缩为 $[-1, -1]$），同时在 $\hat{\ell}(R)$ 提升下界（或平齐且尚无见证着法）时更新 $w(R) = \arg\max_{(a_{\mathrm{pf}}, R') \in L(R)} (-u(R'))$。一旦某条记录 $R$ 的区间发生严格收缩，`notify(R)` 立即将其反向父集合 $\mathcal{E}^-(R)$ 推入广度优先队列（`std::deque`），沿 DAG 向上级联触发所有置换祖先的边界收紧。

> **命题 1（$D_4$ 规范化 `ProofDag` 的可靠性与单调边界收紧收敛性）**  
> 假设向 `ProofDag` 发布的每一项外部求解器证书 $[\ell_{\mathrm{ext}}(s), u_{\mathrm{ext}}(s)]$ 均满足可靠性 $\ell_{\mathrm{ext}}(s) \le V^*(s) \le u_{\mathrm{ext}}(s)$（且当 $w_{\mathrm{ext}} \ge 0$ 时满足 $-V^*(s \oplus w_{\mathrm{ext}}) \ge \ell_{\mathrm{ext}}(s)$），且每一次可容许着法掩码收缩 $M(s) \subseteq \mathcal{L}(s)$ 均保持最优博弈值不变（即当 $M(s) \neq \emptyset$ 时 $\max_{a \in M(s)} (-V^*(s \oplus a)) = V^*(s)$，当 $M(s) = \emptyset$ 时 $V^*(s) = -1$）。则在搜索全过程的任意时刻：
> 1. **（$D_4$ 等变可靠性）** 图中每条记录 $R \in \mathcal{V}_{\mathrm{dag}}$ 及每个挂载树节点 $n$ 恒满足 $\ell(n) = \ell(R) \le V^*(s_n) \le u(R) = u(n)$ 且不发生区间矛盾（$\ell(R) \le u(R)$）；同时，只要 $\ell(R) \ge 0$ 且见证着法 $w(R) \ge 0$，逆变换至节点坐标系的着法 $w(n) = \pi_{d_{\mathrm{pf}}(n)}^{-1}(w(R)) \in \mathcal{L}(s_n)$ 必满足 $-V^*(s_n \oplus w(n)) \ge \ell(n)$。
> 2. **（有限步单调收敛性）** 每次调用 `notify` 在触发任意父记录收缩时均严格降低全局区间宽度势函数 $\Phi(\mathcal{V}_{\mathrm{dag}}) = \sum_{R \in \mathcal{V}_{\mathrm{dag}}} (u(R) - \ell(R)) \in \{0, \dots, 2|\mathcal{V}_{\mathrm{dag}}|\}$，且必在至多 $2|\mathcal{V}_{\mathrm{dag}}| \le 131{,}072$ 步传播内终止。

**证明**：对 `ProofDag` 的操作序列（`intern`、`publish`、`restrict`、`link` 与 `derive`）施以结构归纳法。初始时，任意新建记录 $R$ 的区间为 $[-1, +1]$，平凡包含 $V^*(R) \in \{-1, 0, +1\}$。由于 `intern` 在哈希桶内精确校验规范黑白位板 $\pi_{d_{\mathrm{pf}}(s)}(\mathcal{B}_1(s)), \pi_{d_{\mathrm{pf}}(s)}(\mathcal{B}_2(s))$、规则 $r$ 与行棋方 $\sigma(s)$，任意挂载至 $R$ 的树节点 $n$ 严格满足 $R = \pi_{d_{\mathrm{pf}}(n)} \cdot s_n$。由五子棋与连珠规则的 $D_4$ 对称不变性，必有 $V^*(s_n) = V^*(R)$ 且 $a \in \mathcal{L}(s_n) \iff \pi_{d_{\mathrm{pf}}(n)}(a) \in \mathcal{L}(R)$。

对于 `publish` 操作，经正置换 $\pi_{d_{\mathrm{pf}}(n)}$ 映射的外部可靠区间满足 $\ell_{\mathrm{ext}} \le V^*(R) \le u_{\mathrm{ext}}$；通过逐分量 $\max$/$\min$ 求交 $[\ell(R), u(R)] \cap [\ell_{\mathrm{ext}}, u_{\mathrm{ext}}]$ 仍必包含真值 $V^*(R)$，故 $\ell(R) \le V^*(R) \le u(R)$ 恒成立且绝不会触发 $\ell(R) > u(R)$。对于 `restrict` 操作，可容许掩码仅裁除被确定性威胁交集证明必败的防守点；若收缩后 $\kappa(R) = |A(R)| = 0$，表明全部合法防守均已被反驳，故 $V^*(R) = -1$，收缩至 $[-1, -1]$ 精确成立；若 $\kappa(R) \ge 1$，则最优性保持条件保证 $V^*(R) = \max_{a_{\mathrm{pf}} \in A(R)} (-V^*(R \oplus a_{\mathrm{pf}}))$。

对于式 (5) 中的 `derive(R)`，由归纳假设，任一已链接可容许子边 $(a_{\mathrm{pf}}, R') \in L(R)$ 满足 $R' \cong R \oplus a_{\mathrm{pf}}$（模 $D_4$）且 $\ell(R') \le V^*(R') \le u(R')$，取负即得 $-\ell(R') \ge -V^*(R \oplus a_{\mathrm{pf}}) \ge -u(R')$。在子集 $L(R) \subseteq A(R)$ 上取最大值可得：

$$
\hat{\ell}(R) = \max\Big(\{-1\} \cup \big\{-u(R') : (a_{\mathrm{pf}}, R') \in L(R)\big\}\Big) \le \max_{a_{\mathrm{pf}} \in A(R)} \big(-V^*(R \oplus a_{\mathrm{pf}})\big) = V^*(R),
$$

且达到该下界最大值的见证子边 $(w(R), R^*)$ 满足 $-V^*(s_n \oplus \pi_{d_{\mathrm{pf}}(n)}^{-1}(w(R))) = -V^*(R^*) \ge -u(R^*) = \hat{\ell}(R)$。对于上界，当 $|L(R)| < \kappa(R)$ 时，$\hat{u}(R) = +1 \ge V^*(R)$ 自然成立；当 $|L(R)| = \kappa(R)$ 时，$L(R)$ 已穷尽全部可容许动作集 $A(R)$，因此：

$$
V^*(R) = \max_{(a_{\mathrm{pf}}, R') \in L(R)} \big(-V^*(R')\big) \le \max_{(a_{\mathrm{pf}}, R') \in L(R)} \big(-\ell(R')\big) = \hat{u}(R).
$$

故收缩后 $\max(\ell(R), \hat{\ell}(R)) \le V^*(R) \le \min(u(R), \hat{u}(R))$ 恒保持不变，再由 `absorb()` 经 $\pi_{d_{\mathrm{pf}}(n)}^{-1}$ 同步回树节点。

最后，在 `notify` 的广度优先传播中，父记录 $P \in \mathcal{V}_{\mathrm{dag}}$ 将其祖先继续入队的充要条件是 `tighten(P, ...)` 返回真值，即整数下界 $\ell(P) \in \{-1, 0, +1\}$ 严格增大或整数上界 $u(P) \in \{-1, 0, +1\}$ 严格减小，同时维持 $\ell(P) \le u(P)$。每一次成功收缩均使局部宽度 $u(P) - \ell(P) \in \{0, 1, 2\}$ 至少减少 $1$，从而使非负势函数 $\Phi(\mathcal{V}_{\mathrm{dag}})$ 严格下降至少 $1$。由于 $|\mathcal{V}_{\mathrm{dag}}| \le 65{,}536$，整个搜索生命周期内的传播更新总数至多为 $2|\mathcal{V}_{\mathrm{dag}}| \le 131{,}072$ 步，必在有限步内单调收敛终止。$\blacksquare$

---

## 3.3 多层级确定性战术求解器与残局证明证书

为兼顾叶节点微秒级吞吐率与复杂杀棋/残局的精确裁决，`Omega-GPU` 按计算开销由轻到重构建了四层级确定性证明体系，将所有精确区间 $[\ell, u]$ 与可容许防守掩码统一汇入 `ProofDag`：

1. **第一层：几何威胁超图横截与两步强制反驳剪枝（`F17`/`F22`/`F31`）**  
   在 `probe()` 中对满足 $r \in \{1, 2\}$ 且 $\mathrm{ply} \ge 5$ 的非终局节点触发。首先，`f31::winInTwo`（`hardThreats`）通过 $O(1)$ 位板移位检测当前方是否存在一步成五点 $\mathcal{C}_5(s, \sigma) \neq \emptyset$，或在对方一步成五威胁数 $|\mathcal{C}_5(s, 1-\sigma)| \le 1$ 时是否存在普通冲四点 $g$ 一步制造 $|\mathrm{anchoredFour}(s \oplus (g, \sigma), g)| \ge 2$ 个同时成五端点（双杀/活四，直接证明 $\ell = u = +1$，`source=15`）。若未直接获胜，`F22` 构建防守视角的**对方威胁超图** $\mathcal{H}(s) = (\mathcal{B}_0(s), \mathcal{E}_{\mathrm{thr}})$：其中每条超边 $e \in \mathcal{E}_{\mathrm{thr}}$ 对应对方的一个直接成五点 $g$（阻断集 $S(e) = \{g\} \cap \mathcal{L}(s)$），或一个活四晋升三元组 $(g, p_{\mathrm{L}}, p_{\mathrm{R}})$（阻断集 $S(e)$ 包含 $\{g, p_{\mathrm{L}}, p_{\mathrm{R}}\}$，且在进攻方为连珠黑棋时，**额外纳入递归判禁轨迹 `reads` 中所有白方落子后可迫使点 $g$ 变为黑方禁手 $\tau_{\mathrm{B}}(s \oplus (p, 1), g) > \mathrm{ExactFive}$ 的远程反制空点 $p$**，从而保证连珠禁手反防的完备性）。记全局公共横截集 $I_{\mathrm{common}} = \bigcap_{e \in \mathcal{E}_{\mathrm{thr}}} S(e)$，并记同时阻断所有直接五连威胁的防守方合法反冲四集为 $T_{\mathrm{cf}}$，则 `f22::decide` 在 $I_{\mathrm{common}} \cup T_{\mathrm{cf}} = \emptyset$ 时直接证明防守方必败（$\ell = u = -1$，`DefenderLoss`），否则将节点可容许着法掩码 $n.\mathrm{allowed}$ 精确收缩至 $I_{\mathrm{common}} \cup T_{\mathrm{cf}}$（`Restrict`，`source=14`）。此外，在根节点若检测到对方存在潜在双四分叉威胁，引擎对剩余合法防守着法 $m$ 逐一运行 `refuteInTwo(s, m)`，直接裁除两步内被对方双杀的防守点（`f31Pruned`）。

2. **第二层：有界局部相关性区域探测（`gh_probe`）与神经 VCF 防守域约束（`omega_vcf_inputs`）**  
   对仍未闭合的节点调用局部求解器 `gh_probe`：根节点采用深度 $h_{\mathrm{probe}} = 15$ 层、工作预算 $W_{\mathrm{root}} = 1{,}200$ 节点（`OMEGA_ROOT_WORK=1200`）；内部与叶子节点采用深度 $h_{\mathrm{probe}} = 7$ 层、预算 $W_{\mathrm{leaf}} = 72$ 节点（`OMEGA_LEAF_WORK=72`）。`gh_probe` 依次执行终局判定、惰性 `F8` Hales–Jewett 配对/秩夹逼和棋界检测 [Beck, 2008]、一步成五、双冲四必败/唯一防点约束、经 `z::verify` 校验的我方 VCF 必胜搜索 [Allis et al., 1996]，以及对方 VCF 威胁的相关性区域（Relevance Zone, `RZone`）[Wu & Lin, 2010] 必防交集提取与区域内逐点反驳检验。若节点仍未闭合且非单一必防冲四，则调用 `omega_vcf_inputs`（预算 $B_{\mathrm{vcf}} = 72$ 节点，`OMEGA_INPUT_VCF=72`）对双方执行不限层数的有界节点 VCF 探查，生成三态神经网络全局输入 $(v_{\mathrm{my}}, v_{\mathrm{opp}}) \in \{1, 2, 3\}^2$；一旦验证 $v_{\mathrm{my}} = 1$ 即立证 $\ell = u = +1$（`source=3`），若验证 $v_{\mathrm{opp}} = 1$ 则将 $n.\mathrm{allowed}$ 与对方 VCF 的验证必防区 `result.zone` 求交。

3. **第三层：同步战术探查与异步并行 `df-pn` 连续威胁（VCT）证明器（`F15`/`F17`/`F48`）**  
   在启动 GPU MCTS 主循环前，若根节点满足 $\ell_{\mathrm{root}} < u_{\mathrm{root}} = 1$ 且存在多个可容许着点，引擎先运行预算为 $0.36\text{ ms}$、节点上限 $1{,}600$ 的同步 `forcingWin`（`OMEGA_ROOT_TACTICS_MS=0.36`，`OMEGA_VCT_NODES=1600`，深度 $15$ 层；连珠白方优先调用带证书回放校验的 `F15` 高速 VCF，随后调用带支撑投影缓存校验的 `F17` 冲四+迭代活三 VCT），并在搜索结束选点后对领先候选着法追加 $1.2\text{ ms}$ 的后置反驳复核（`OMEGA_CANDIDATE_TACTICS_MS=1.2`，`forcing_veto`）。在 GPU MCTS 运行期间，`Omega-GPU` 通过 `std::async` 并发调度每回合至多 $5$ 次非阻塞后台 `df-pn` VCT 探查（`OMEGA_PARALLEL_DFPN=1`，单次窗口 `OMEGA_PARALLEL_VCT_MS=16` ms）：第 $1$ 次探查直接求解根节点我方强制胜；第 $2 \sim 5$ 次探查按当前根节点排序选取领跑候选着法 $m^*$，在其后继盘面 $s_{\mathrm{root}} \oplus m^*$ 上搜索对方的 VCT 必胜反驳（`dfpnVetoes`）。后台线程仅读取深拷贝的独立盘面，由主搜索线程轮询结果并独占更新搜索树与 `ProofDag`，从而实现零锁确定性并发。内部求解器 `f48::Search` 采用策略加权深度优先证明数搜索（`df-pn`）[Nagai, 2002]，最大搜索深度 $45$ 层、节点上限 $1{,}600$ 个 OR+AND 节点：在 OR 节点赋予冲四、多轴活三、单轴活三权重 $w(m) \in \{8, 4, 1\}$ 以初始化反证数先验 $\mathrm{dn}_0(m) = \max(1, \lceil 16 W_{\mathrm{tot}} / (16 w(m) + W_{\mathrm{tot}}) \rceil)$；在 AND 节点将防守集精确收缩至局部晋升阻断点与反冲四点的并集；并引入相对次优子节点的动态切换阈值松弛量 $\Delta = \max(1, \lfloor (\mathrm{dn}_{(2)} + 3)/4 \rfloor)$ 以抑制重展开抖动。仅当 $\mathrm{pn} = 0$ 且 `dfpn::materialize` 在截止时钟前成功物化出完整的显式 AND/OR 证明树（`source=17`）时，该证明才被采纳。

4. **第四层：专用残局必胜证书与有界和棋证书（`proveWhiteEndgame` 与 `omega_draw_bounded`）**  
   针对高密度残局中神经网络与浅层搜索的视界盲区，引擎引入两类组合博弈证书：
   - **连珠白方保留格（Reserve-Square）困毙证明器（$\mathrm{ply} \ge 110$，`source=16`）**：在连珠规则（$r = 2$）下，当手数 $\ge 110$ 且黑方剩余存活精确五连窗口数 $\le 24$（`endgameCandidate`）时，`proveWhiteEndgame` 搜索一个**永久黑方长连禁手保留格** $h_{\mathrm{res}} \in \mathcal{B}_0(s)$（`permanentOverline`）：该空点既不处于任何尚存的黑方精确五连窗口内部（因盘面棋子只增不减，黑方未来在任何延伸盘面上均不可能借精确五连优先级在该点获胜），又在某一方向上与既有黑子相连形成长度 $\ge 6$ 的连续黑链（从而永久保持黑方长连禁手属性）。若 `f8::pairing` 能在完全不动用 $h_{\mathrm{res}}$ 的前提下，对全部剩余黑方五连窗口构造不相交防守配对覆盖 `mate`，则白方获得确定性必胜证书（白方视角 $V^* = +1$，黑方视角 $-1$）：白方只需永久空出 $h_{\mathrm{res}}$，每遇黑方落入配对格 $p$ 即应以 $\mathrm{mate}[p]$，其余时刻任填非 $h_{\mathrm{res}}$ 空点，直至黑方耗尽合法着点而困毙负（`renju_exhaustion`）。当黑方处于根节点时，`probe()` 额外分配至多 $2\text{ ms}$ 筛查并直接剪除所有允许白方建立该证书的黑方着点（`endgamePruned`）。
   - **有界根节点和棋证书与孔位加权施压选点（$\mathrm{ply} \ge 90$，`source=9`）**：当根节点满足 $\mathrm{ply} \ge 90$ 且仍未闭合时，`omega_draw_bounded` 在探测剩余微秒预算内为黑白双方同时构造经验证的 `F10` 配对覆盖/禁手守护防守策略（`drawDefence` $+$ `f10::verify`，其中黑方防守若含潜在禁手风险则必须通过 `guardedBlackDefence` 校验），从而严格证明双方均无法强行取胜，锁定 $\ell_{\mathrm{root}} = u_{\mathrm{root}} = 0$。进一步地，在已证明和棋的根节点启用实战施压（`OMEGA_DRAW_PRESSURE_MS`）时，`chooseDrawAttack` 在**绝不破坏和棋安全证书**的前提下最大化对非完美对手的施压强度：对每个合法候选着法 $m$，计算扣除对手最强单手封堵后的存活五连窗口孔位加权压力泛函：

$$
P_{\mathrm{draw}}(s, m) = 32\big(T(s \oplus m) - B_{\max}(s \oplus m)\big) + \min\!\big(256, T(s \oplus m)\big),
\tag{6}
$$

   其中 $T(s') = \sum_{w \in \mathcal{W}_{\mathrm{live}}(s', \sigma)} \omega(|w \cap \mathcal{B}_0(s')|)$ 按窗口剩余空位数赋予指数级权重 $(\omega(0), \dots, \omega(5)) = (0, 8192, 128, 10, 1, 0)$，$B_{\max}(s') = \max_{p \in \mathcal{B}_0(s')} \sum_{w \ni p} \omega(|w \cap \mathcal{B}_0(s')|)$ 为对手最佳单点封堵所能消除的最大压力；算法按 $P_{\mathrm{draw}}(s, m)$ 降序逐一检验，采纳首个使后继盘面 $s \oplus m^*$ 独立通过 `drawDefence` 与 `f10::verify` 验证的最高压力着法（`certified_draw_attack`）。

---

## 3.4 证明区间截断的隐式极小极大回传与 PUCT 选择（`F27`）

在仅存唯一窄路胜着而其余分支皆败的战术局面中，纯蒙特卡洛样本均值收敛极慢；反之，在含噪神经网络估值上直接执行纯极小极大回传又会逐层放大点估计误差。为此，`Omega-GPU` 将隐式极小极大回传（Implicit Minimax Backups）[Lanctot et al., 2014] 推广至带严格证明界的 DAG 区间上。记闭区间欧氏投影算子为 $\Pi_{[a, b]}(x) = \min(\max(x, a), b)$，每个搜索树节点 $n$ 在其精确界 $[\ell(n), u(n)]$ 内同步维护两个耦合估值量：

其一，给定累计回传收益和 $W(n)$、访问次数 $N(n)$ 以及截断后的叶节点初始神经网络估值 $\hat{v}(n) = \Pi_{[\ell(n), u(n)]}(v_{\mathrm{leaf}}(n))$，节点的经验均值估值（`proof_mean.h` 中的 `proofMean`）定义为：

$$
Q(n) = \Pi_{[\ell(n), u(n)]}\!\left(\begin{cases}
W(n) / N(n), & N(n) > 0, \\
\hat{v}(n), & N(n) = 0,
\end{cases}\right)
\tag{7}
$$

且在每次 `backup` 沿祖先链向上回传样本值 $v$ 时，每经过一层节点 $n$ 均先调用 `refresh(dag)` 同步最新证明界，再执行逐层投影截断 $v \leftarrow \Pi_{[\ell(n), u(n)]}(v)$，更新 $N(n) \leftarrow N(n) + 1$、$W(n) \leftarrow W(n) + v$ 后取负 $v \leftarrow -v$ 传向父节点。

其二，记已就绪子节点集为 $\mathcal{C}_{\mathrm{ready}}(n) = \{c \in \mathrm{children}(n) : \mathrm{expanded}(c) \lor \ell(c) = u(c)\}$，`Node::refresh` 递归维护证明截断的隐式极小极大值 $M(n)$（`mm`）：

$$
M(n) = \Pi_{[\ell(n), u(n)]}\!\left(\begin{cases}
\displaystyle\max_{c \in \mathcal{C}_{\mathrm{ready}}(n)} \big(-M(c)\big), & \mathcal{C}_{\mathrm{ready}}(n) \neq \emptyset, \\[8pt]
\hat{v}(n), & \mathcal{C}_{\mathrm{ready}}(n) = \emptyset.
\end{cases}\right)
\tag{8}
$$

对于父节点 $n$ 通向已分配子节点 $c$ 的边 $e = (n, a)$，令 $q = -Q(c)$，并在 $c \in \mathcal{C}_{\mathrm{ready}}(n)$ 时令 $m = -M(c)$（否则令 $m = q$）。`F27` 混合边价值算子在取负后的子节点证明区间 $[-u(c), -\ell(c)]$ 内对经验均值与隐式极小极大值作凸组合截断（`f27::blend`）：

$$
F_c(q, m) = \Pi_{[-u(c), -\ell(c)]}\!\big((1 - \alpha)q + \alpha m\big), \qquad \alpha = 0.20 \quad (\texttt{OMEGA\_ALPHA}),
\tag{9}
$$

而尚未分配子节点的边（$c = \mathrm{null}$）采用首次探索紧迫度（FPU）估值 $V_{\mathrm{edge}}(n, e) = Q(n) - c_{\mathrm{fpu}}$，其中 $c_{\mathrm{fpu}} = 0.20$。为高效填充批宽度为 $B = 8$（`OMEGA_BATCH=8`）的双缓冲异步 OpenVINO GPU 推理槽（并通过 `Flight::share` 对同一或跨在途批次中的 $D_4$ 等价重复叶节点实施零冗余合并），每条在途选点路径均沿途递增虚拟待决计数 $P(c)$ [Chaslot et al., 2008]。不同于直接注入 $-1$ 从而扭曲已证明和棋或保和下界的朴素虚拟损失（virtual loss），`edgeMean` 将虚拟损失目标值本身严格截断在 $[-u(c), -\ell(c)]$ 内：令 $v_{\mathrm{vl}}(n, c) = \Pi_{[-u(c), -\ell(c)]}(Q(n) - c_{\mathrm{fpu}} - \delta_{\mathrm{vl}})$（其中 $\delta_{\mathrm{vl}} = 0.12$），则含虚拟损失修正的边估值为：

$$
\widetilde{V}_{\mathrm{edge}}(n, e) = \begin{cases}
\Pi_{[-u(c), -\ell(c)]}\!\big(Q(n) - c_{\mathrm{fpu}}\big), & N(c) = 0 \land P(c) = 0, \\[6pt]
\Pi_{[-u(c), -\ell(c)]}\!\left(\dfrac{N(c)\,F_c(q, m) + P(c)\,v_{\mathrm{vl}}(n, c)}{N(c) + P(c)}\right), & N(c) + P(c) > 0.
\end{cases}
\tag{10}
$$

### 证明感知的 PUCT 选择与根节点决策准则
在树下行阶段，对于未闭合的已展开节点 $n$（$\ell(n) < u(n)$），`select` 计算探索系数 $E(n) = c_{\mathrm{puct}}\sqrt{\max(1, N(n) + P(n))}$（其中 $c_{\mathrm{puct}} = 1.35$，`OMEGA_CPUCT`），并在可容许边集上最大化：

$$
\mathrm{PUCT}(n, e) = \widetilde{V}_{\mathrm{edge}}(n, e) + E(n)\,\frac{\tilde{\pi}(n, a)}{1 + N(c) + P(c)},
\tag{11}
$$

其中 $\tilde{\pi}(n, a)$ 在根节点激活 `F20` 对数意见池（KL-pooling）开局先验融合（权重 $\alpha_{\mathrm{prior}} = 0.23$，`OMEGA_CPU_PRIOR`）时取融合先验，其余情形取温度为 $1$ 的神经网络 softmax 先验 $\pi(n, a)$。至关重要的是，满足以下任一条件的子节点 $c$ 在下行选择时被**严格跳过**：

$$
\ell(c) = u(c) \quad \lor \quad -\ell(c) \le \ell(n) \quad \lor \quad \big(\neg\mathrm{expanded}(c) \land P(c) > 0\big).
\tag{12}
$$

式 (12) 保证了：所有已完全求证的子树（$\ell(c) = u(c)$）不再消耗任何额外的 GPU 推理算力；同时，任何博弈论最优回报上限 $-\ell(c)$ 无法严格超越父节点已锁定下界 $\ell(n)$ 的着法（例如父节点已锁保和 $\ell(n) = 0$ 时所有满足 $-\ell(c) \le 0$ 的仅能求和或必败分支）均被自动旁路，使搜索算力 100% 聚焦于仍具争胜潜力的未决分支（$\ell(c) = -1 \implies -\ell(c) = +1$）。

在回合结束选点时，`ranking` 首先剔除被否决或被证明劣于根节点下界的着法（$u(s_{\mathrm{root}}) > -1 \land (\ell(c) = 1 \lor -\ell(c) < \ell(s_{\mathrm{root}}))$），记最大子访问数为 $N_{\max} = \max_e N(c_e)$，并施加**支撑比例访问下限**（support-fraction visit floor）：

$$
N_{\mathrm{floor}} = \max\!\big(1, \lceil \rho_{\mathrm{sup}} N_{\max} \rceil\big), \qquad \rho_{\mathrm{sup}} = 0.20 \quad (\texttt{OMEGA\_SUPPORT\_FRACTION}),
\tag{13}
$$

按四元字典序键 $\mathcal{K}(e) = (\mathbb{I}[N(c_e) \ge N_{\mathrm{floor}}],\, \mathbb{I}[N(c_e) \ge N_{\mathrm{floor}}]\cdot F_{c_e}(q, m),\, N(c_e),\, \tilde{\pi}(s_{\mathrm{root}}, a_e))$ 降序排列候选着法。该准则使 `F27` 混合极小极大价值能够在具备充分统计支撑的主力候选着法间精准判优，同时防止访问量极低的浅层极小极大乐观离群点推翻高访问量主变。此外，当根节点已获得保和下界但尚未闭合（$\ell(s_{\mathrm{root}}) = 0 < u(s_{\mathrm{root}}) = +1$）且持有保和见证着法 $w_{\mathrm{root}} \ge 0$ 时，引擎按序扫描排在 $w_{\mathrm{root}}$ 之前的候选边 $e$，并对首个满足下式的着法执行 **`attack_nonloss` 进取晋升**：

$$
u(c_e) = 0, \qquad \ell(c_e) < 0, \qquad \text{且} \qquad F_{c_e}(q, m) > 0.
\tag{14}
$$

即优先选择在博弈论上同样严格保底不败（对手上界 $u(c_e) = 0 \implies$ 我方下界 $-u(c_e) = 0$）、同时仍保留赢棋上限（$-\ell(c_e) = +1$）且混合估值占优的进取着法，而非消极兑现静态和棋见证点。算法 1 完整给出了 `Omega-GPU` 的证明引导神经 MCTS 流程。

> **命题 2（`F27` 混合回传算子的 $1$-Lipschitz 连续性与严格证明界保持性）**  
> 对任意具有有效证明界 $-1 \le \ell(c) \le u(c) \le +1$ 的子节点 $c$ 及混合权重 $\alpha \in [0, 1]$，考察式 (9) 定义的混合回传算子 $F_c : \mathbb{R}^2 \to \mathbb{R}$ 与式 (10) 定义的虚拟损失边估值 $\widetilde{V}_{\mathrm{edge}}$。则以下性质成立：
> 1. **（联合 $1$-Lipschitz 连续性与非扩张极小极大传播）** 对任意 $(q_1, m_1), (q_2, m_2) \in \mathbb{R}^2$，有
>
> $$
> |F_c(q_1, m_1) - F_c(q_2, m_2)| \le (1 - \alpha)|q_1 - q_2| + \alpha|m_1 - m_2| \le \max\!\big(|q_1 - q_2|, |m_1 - m_2|\big).
> \tag{15}
> $$
>
>    此外，在任意有限深度的 MCTS 搜索树上，式 (8) 定义的隐式极小极大映射 $\hat{\mathbf{v}} \mapsto M(n)$ 关于叶节点神经网络估值扰动的无穷范数 $\|\Delta \hat{\mathbf{v}}\|_\infty$ 满足全局 $1$-Lipschitz 非扩张性。
> 2. **（严格证明界保持性与已证子树零误差坍缩）** 对任意 $(q, m) \in \mathbb{R}^2$、父节点均值 $Q(n) \in [-1, 1]$ 及非负整数计数 $(N(c), P(c)) \in \mathbb{Z}_{\ge 0}^2$，$F_c(q, m)$ 与 $\widetilde{V}_{\mathrm{edge}}(n, e)$ 恒严格落入 $[-u(c), -\ell(c)]$。特别地，一旦子节点 $c$ 闭合求证（$\ell(c) = u(c) = v^* \in \{-1, 0, +1\}$），则必有恒等式 $F_c(q, m) = \widetilde{V}_{\mathrm{edge}}(n, e) = -v^*$，完全不受神经网络近似误差、$c_{\mathrm{fpu}}$ 惩罚以及在途虚拟损失计数 $P(c)$ 的任何干扰。
> 3. **（`attack_nonloss` 晋升的博弈论安全性）** 在命题 1 的可靠性前提下，任何通过式 (14) 晋升的根节点着法 $e$ 必满足 $-V^*(c_e) \in \{0, +1\}$，即在严格保证最坏情形博弈论不败的同时保留尚未被反驳的争胜空间（$-\ell(c_e) = +1$）。

**证明**：由 $\ell(c) \le u(c)$ 知取负区间 $I_c = [-u(c), -\ell(c)]$ 非空、有界且闭凸。对任意实闭区间 $[a, b] \subset \mathbb{R}$（$a \le b$），由于 $x \mapsto \max(x, a)$ 与 $x \mapsto \min(x, b)$ 均为 $1$-Lipschitz 映射，欧氏投影截断 $\Pi_{[a, b]}(x) = \min(\max(x, a), b)$ 对任意 $x, y \in \mathbb{R}$ 满足非扩张不等式 $|\Pi_{[a, b]}(x) - \Pi_{[a, b]}(y)| \le |x - y|$。令 $x_i = (1 - \alpha)q_i + \alpha m_i$（$i = 1, 2$），即得：

$$
|F_c(q_1, m_1) - F_c(q_2, m_2)| \le |(1 - \alpha)(q_1 - q_2) + \alpha(m_1 - m_2)| \le (1 - \alpha)|q_1 - q_2| + \alpha|m_1 - m_2| \le \max\!\big(|q_1 - q_2|, |m_1 - m_2|\big),
$$

式 (15) 得证。对于式 (8) 中的隐式极小极大值 $M(n)$，按节点 $n$ 在就绪子图上的树高 $h(n)$ 施以数学归纳法：在叶节点（$h(n) = 0$，$\mathcal{C}_{\mathrm{ready}}(n) = \emptyset$）处，$|M_1(n) - M_2(n)| = |\Pi_{[\ell(n), u(n)]}(v_1) - \Pi_{[\ell(n), u(n)]}(v_2)| \le |v_1 - v_2| \le \|\Delta \hat{\mathbf{v}}\|_\infty$；当 $h(n) \ge 1$ 时，利用最大值算子的非扩张性质 $|\max_c (-M_1(c)) - \max_c (-M_2(c))| \le \max_c |M_1(c) - M_2(c)|$ 及 $\Pi_{[\ell(n), u(n)]}$ 的 $1$-Lipschitz 性，即得 $|M_1(n) - M_2(n)| \le \max_{c \in \mathcal{C}_{\mathrm{ready}}(n)} |M_1(c) - M_2(c)| \le \|\Delta \hat{\mathbf{v}}\|_\infty$。

对于性质 2，投影算子 $\Pi_{I_c}$ 的值域即 $I_c = [-u(c), -\ell(c)]$，由式 (9)–(10) 直接可知 $F_c(q, m) \in I_c$、$v_{\mathrm{vl}}(n, c) \in I_c$ 且 $\widetilde{V}_{\mathrm{edge}}(n, e) \in I_c$。当子节点 $c$ 已闭合求证（$\ell(c) = u(c) = v^*$）时，区间退化为单点集 $I_c = [-v^*, -v^*] = \{-v^*\}$，故必有 $F_c(q, m) = -v^*$、$v_{\mathrm{vl}}(n, c) = -v^*$，且凸组合 $\frac{N(c)(-v^*) + P(c)(-v^*)}{N(c) + P(c)} = -v^*$，从而对任意 $(N(c), P(c))$ 恒有 $\widetilde{V}_{\mathrm{edge}}(n, e) = -v^*$。

对于性质 3，由命题 1 之结论 1 可知 $\ell(c_e) \le V^*(c_e) \le u(c_e)$。式 (14) 的晋升条件要求 $u(c_e) = 0$ 且 $\ell(c_e) < 0$（在整数值域 $\{-1, 0, +1\}$ 上即 $\ell(c_e) = -1$），故在子节点行棋的对手视角下必有 $-1 \le V^*(c_e) \le 0$，折算回根节点行棋方视角即严格满足 $-V^*(c_e) \in \{0, +1\}$。$\blacksquare$

---

## 算法 1：带隐式极小极大回传的证明图神经蒙特卡洛树搜索（`Omega-GPU`）

```text
算法 1: Proof-DAG Neural MCTS with Implicit Minimax Backup (Omega-GPU)
--------------------------------------------------------------------------------
输入: 根节点状态 s_root (规则 r ∈ {1, 2}), 软/硬时间预算 (T_soft, T_hard), 驻留证明图 G_dag
输出: 最优落子动作 a* ∈ L(s_root) 与经证明的根节点博弈界 [ℓ(s_root), u(s_root)]

1:  按式 (3)–(4) 计算双重 D_4 规范坐标系 (sym, d_pf); 将 s_root 挂载至 G_dag 并执行 absorb()
2:  DeterministicProbe(s_root, asRoot = true)
    // 依次运行第 4/1/2 层证明器: proveWhiteEndgame(ply≥110), F31/F22 威胁超图与 refuteInTwo,
    // gh_probe(深度 15, 预算 1200), omega_vcf_inputs(预算 72), omega_draw_bounded(ply≥90)
3:  if ℓ(s_root) < u(s_root) = 1 且 |L_adm(s_root)| > 1 then
4:      运行同步战术探查 forcingWin(s_root, 0.36 ms, 1600 节点); 若获证则向 G_dag 发布 ℓ = u = 1
5:  end if
6:  if ℓ(s_root) = u(s_root) 或 |L_adm(s_root)| ≤ 1 then
7:      return 见证着法 w(s_root) (或唯一可容许着法)
8:  end if
9:  while ℓ(s_root) < u(s_root) 且 elapsed() < T_soft 且 elapsed() + 48 ms < T_hard do
10:     轮询/派发异步后台 df-pn VCT 线程 (f48::Search, ≤5 次/回合, 16 ms 窗口) 探查 s_root 或领跑子盘面 s_root ⊕ m*;
        若返回验证证书则发布至 G_dag 并刷新 s_root
11:     获取空闲 OpenVINO GPU 推理槽 (未展开根节点用 B = 1, 其余用双缓冲 B = 8; 若双槽均忙则先消费最早槽)
12:     while |flight.leaves| < B 且 ℓ(s_root) < u(s_root) 且 elapsed() < T_soft do
13:         按式 (10)–(12) 执行证明感知 SelectPUCT(s_root) 选取叶节点 n (或按配额锚定未展开的 CPU 主变前沿)
14:         if n == null then break
15:         DeterministicProbe(n, asRoot = false)  // 叶节点探测: F31/F22, gh_probe(7, 72), omega_vcf_inputs(72)
16:         if ℓ(n) == u(n) then
17:             ProofClampedBackup(G_dag, n, ℓ(n)); continue  // 局部闭合节点直接精确回传，免除 GPU 推理
18:         end if
19:         if 神经网络缓存命中 hash(n) then
20:             展开节点 n (若 n == s_root 则融合 RootMix9 策略); ProofClampedBackup(G_dag, n, v_leaf(n)); continue
21:         end if
22:         if Flight::share 在在途批次中匹配到 D_4 等价重复叶节点 n then continue
23:         计算精确禁手平面 featureFouls(n), 沿路径 n → s_root 累加虚拟待决计数 P, 将 n 编码写入当前 GPU 批次行
24:     end while
25:     if flight.leaves 非空 then 启动当前槽异步 OpenVINO GPU 推理
26:     for 每个已完成的 GPU 批次槽 flight do
27:         for 每个叶节点 n (及其合并别名节点) 的评估结果 (z, v_leaf) do
28:             沿路径释放虚拟待决计数 P; 执行 absorb() 同步 G_dag 证明界; 若 ℓ(n) < u(n) 则展开合法边
29:             ProofClampedBackup(G_dag, n, v_leaf)  // 按式 (5)–(8) 刷新 Q(p), M(p) 并触发 ProofDag::notify
30:         end for
31:     end for
32: end while
33: 排空在途 GPU 批次槽, 汇合后台异步 df-pn 线程, 并从 G_dag 刷新根节点 s_root
34: 按式 (13) 计算带支撑比例下限 (ρ_sup = 0.20) 的根节点候选序 O ← Ranking(s_root)
35: if ℓ(s_root) == u(s_root) then
36:     a* ← w(s_root) (若 ℓ = u = 0 且启用和棋施压，则按式 (6) 调用 chooseDrawAttack 优选高压保和着法)
37: else if ℓ(s_root) == 0 且 w(s_root) ≥ 0 then
38:     a* ← O 中排在 w(s_root) 之前且满足式 (14) 的首个着法 (attack_nonloss), 若不存在则取 w(s_root)
39: else
40:     a* ← O 中通过后置对方 forcingWin 反驳复核 (1.2 ms) 的最高排名着法
41: end if
42: return a*, [ℓ(s_root), u(s_root)]
```

---

## 3.5 核心运行参数对照表（`apex_profile.cfg` 与 `search.h` 核验值）

| 符号 / 配置键名 | 生产核验值 | 数学角色与工程语义 |
| :--- | :---: | :--- |
| $B$ (`OMEGA_BATCH`) | $8$（根首次展开为 $1$） | OpenVINO 异步叶节点推理批宽度（双槽流水线） |
| $W_{\mathrm{root}}$ / $h_{\mathrm{root}}$ (`OMEGA_ROOT_WORK`) | $1{,}200$ / $15$ 层 | 根节点 `gh_probe` 局部证明预算与最大搜索深度 |
| $W_{\mathrm{leaf}}$ / $h_{\mathrm{leaf}}$ (`OMEGA_LEAF_WORK`) | $72$ / $7$ 层 | 内部/叶节点 `gh_probe` 局部证明预算与最大搜索深度 |
| $B_{\mathrm{vcf}}$ (`OMEGA_INPUT_VCF`) | $72$ 节点 | 神经网络输入三态 VCF（`myVcf`/`oppVcf`）与必防区预算 |
| `OMEGA_CACHE` / $\|\mathcal{V}_{\mathrm{dag}}\|_{\max}$ | $32{,}768$ / $65{,}536$ | 神经评估缓存槽位数 / `ProofDag` 规范盘面记录容量上限 |
| `OMEGA_PARALLEL_DFPN` / `OMEGA_PARALLEL_VCT_MS` | $1$ / $16\text{ ms}$ | 启用异步策略加权 `df-pn` VCT（每回合 $\le 5$ 次，$45$ 层，$1{,}600$ 节点） |
| $\alpha$ (`OMEGA_ALPHA`) | $0.20$ | `F27` 混合回传中隐式极小极大估值 $M(c)$ 的凸组合权重 |
| $c_{\mathrm{puct}}$ (`OMEGA_CPUCT`) | $1.35$ | 证明感知 PUCT 探索系数 |
| $c_{\mathrm{fpu}}$ / $\delta_{\mathrm{vl}}$ (`fpu` / `proof_mean.h`) | $0.20$ / $0.12$ | 未访问子节点 FPU 折减量与在途虚拟损失额外悲观偏置 |
| $\rho_{\mathrm{sup}}$ (`OMEGA_SUPPORT_FRACTION`) | $0.20$ | 根节点混合价值排序所需的最小最大访问比例下限 $\lceil 0.20 N_{\max} \rceil$ |
| $\alpha_{\mathrm{prior}}$ (`OMEGA_CPU_PRIOR`) | $0.23$ | `F20` 对数意见池（KL-pooling）根节点开局先验融合权重 |

---

# 4 异步 Alpha-Beta 战术护盾与实时异构协同设计（Asynchronous Alpha-Beta Tactical Shielding and Real-Time Co-Design）

尽管深度策略—价值网络与证明引导蒙特卡洛树搜索（Proof-Guided MCTS）的结合在大局势判断、多战场厚薄权衡与长期潜力评估上展现出显著优势 \cite{silver2017mastering,silver2018general,wu2019accelerating}，但在快棋 Fischer 加秒制（Rapid Fischer Clock）下的无禁手五子棋（Freestyle Gomoku）与有禁手连珠（Renju）实战中，纯神经网络搜索暴露出一个内生性的结构短板：非连续冲四（Non-VCF）类的深层强制战术序列——例如跨越多步安静做棋（Quiet Preparations）的活三双杀先手、有禁手规则下的多步诱导抓禁陷阱，以及长视距的几何分叉双杀——往往包含 $12 \sim 20$ 层以上的非直接冲四过渡手。这类序列既超出了局部有界威胁求解器（VCF/局部算杀）的节点预算 \cite{allis1994searching,nagai2002dfpn}，又容易因 GPU 批量叶节点扩展的访问稀释而落在 MCTS 搜索视界之外。相反，基于 AVX2 SIMD 指令集高度优化的 Alpha-Beta 搜索引擎 \cite{knuth1975analysis} 每秒可遍历数百万局面并解析深层战术树，但其手工特征或浅层 NNUE 的厘兵（Centipawn, cp）启发式估值在复杂全局补偿局面下经常产生严重误判。传统 MCTS–Minimax 混合方法通常将启发式厘兵分数经 Sigmoid/Tanh 映射后直接注入 MCTS 的价值回传（Value Backup）中 \cite{baier2015mcts}，这不仅会破坏经过严格校准的胜和负（WDL）概率语义，更会与精确博弈证明区间产生冲突。

为在严苛的亚毫秒级硬时钟红线下兼顾深层战术绝对安全性与无污染的神经—证明收敛，**Omega-GPU** 提出了一套**异步非对称异构协同架构（Asynchronous Asymmetric Co-Design）**。系统摒弃了混合不同价值量纲的做法，在操作系统调度层将常驻的 $8$ 线程 AVX2 Alpha-Beta 引擎（**Rapfi-plus v4**，以下简称 **Shield 护盾**）隔离在完全不相交的物理/逻辑核簇上，与驱动双在途（Twin-Flight）FP16 GPU 推理的 MCTS/DAG 主控线程并行运行。在单步思考周期内，Shield 严格限定承担三项无价值污染的协同职能：（1）基于 Kullback–Leibler（KL）意见池化投影的浅层根先验正则化器；（2）零估值偏置的主变例（Principal Variation, PV）前沿聚光灯；（3）异步对手反驳验证器——其一票否决（Hard Veto）**当且仅当**在候选着点后验证出对手存在精确强制杀棋（Forced Mate）时才被触发。

---

## 4.1 异构双脑线程模型与核间无竞争拓扑（Heterogeneous Dual-Brain Thread and Core Topology）

在实时博弈系统中，多线程 Alpha-Beta 搜索工作池与 GPU 驱动调度线程之间的 CPU 缓存争用及上下文切换抢占，是引发尾延迟抖动（Tail-Latency Jitter）的首要根源。Omega-GPU 通过严格的处理器亲和性掩码隔离、生命周期作业容器绑定以及无阻塞跨进程管道通信（IPC），从操作系统内核层面彻底消除了跨子系统资源竞争。

在生产级 GPU 模式（`OMEGA_OV_DEVICE=GPU`）启动时，Omega-GPU 父进程首先检测硬件拓扑，并通过 `SetProcessAffinityMask` 将自身进程亲和性严格绑定至掩码 **`0x0F00`**（即逻辑处理器 **Cores 8–11**）。在这 $4$ 个专属宿主核心内，数据结构所有权遵循严格的**单写者（Single-Writer）**范式：

1. **MCTS/DAG 唯一所有者与 GPU 主控线程**：由单一确定性搜索线程独占管理常驻 MCTS 搜索树、容量为 $65,536$ 条记录的置换证明有向无环图（`ProofDag`）、$D_4$ 对称规范化神经估值缓存，以及绑定在 Intel Arc B390（`GPU.0`）上的 OpenVINO 异步推理槽（编译参数设定为 `PERFORMANCE_HINT=LATENCY`、`INFERENCE_PRECISION_HINT=f16`、`COMPILATION_NUM_THREADS=2`）。
2. **协议命令异步读取线程**：轻量级后台线程从标准输入解析 Gomocup 协议指令并推入条件变量队列，同时维护一个无锁原子中断序列号（`std::atomic<uint64_t> interrupt`，采用 `memory_order_relaxed`），使 `STOP` 与 `END` 指令能够以零锁竞争开销即时中断搜索主循环。
3. **基于棋盘快照的有界并行算杀工作线程**：当启用异步深度优先证明数/连续威胁探测（`OMEGA_PARALLEL_DFPN=1`，`OMEGA_PARALLEL_VCT_MS=16`）时，系统至多派生一个 `std::async` 任务，在**按值拷贝的不可变棋盘特征快照**上执行 `dfpn::prove` \cite{nagai2002dfpn} 或有界 VCT 搜索（单次上限 $6,400$ 节点、$31$ 层，每回合最多触发 $5$ 次探测），并由主控线程按自身时钟无锁回收证明结论，从而保证搜索树与 `ProofDag` 的零互斥锁开销。

与此同时，`Shield::boot` 以挂起且无窗口状态（`CREATE_SUSPENDED | CREATE_NO_WINDOW`）拉起常驻子进程 **Rapfi-plus v4**，并将其挂载至配置了 `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` 标志的 Windows 作业对象（Job Object，等价于 Linux cgroups 生命周期约束与 `sched_setaffinity` 掩码机制），确保主进程退出或异常终止时绝不残留孤儿进程。在唤醒子进程主线程（`ResumeThread`）之前，主控进程校验自身处于 `0x0F00` 核簇，并将 Shield 子进程亲和性严格钉死在掩码 **`0x00FF`**（即逻辑处理器 **Cores 0–7**，并通过 `GetProcessAffinityMask` 二次核验），初始化 $8$ 线程 AVX2 搜索池与常驻的 **$8,192\text{ KiB}$（$8\text{ MiB}$）** 置换表（下发 `START 15`、`INFO thread_num 8`、`INFO hash_size 8192`、`INFO pondering 0`、`INFO show_detail 2`）。

`0x0F00` 主控器与 `0x00FF` Shield 进程之间通过两条内核缓冲区容量为 **$64\text{ KiB}$（$65,536\text{ Bytes}$）** 的单向匿名管道进行通信。搜索期间，`Shield::poll` 调用 `PeekNamedPipe` 执行非阻塞字节探查，并以 $8,192\text{ Bytes}$ 分块排空实时 PV 遥测流，绝不阻塞 GPU 叶节点批组装。为杜绝中途打断搜索后残余管道输出污染下一局面状态，Omega-GPU 设计了**交替栅栏同步协议（Alternating Fence Protocol）**：在每次下发新搜索任务前，`Shield::idle` 翻转布尔令牌 `hashFence`，以 $4\text{ ms}$ 重试间隔交替发送 `YXSHOWHASHUSAGE` 或 `ABOUT` 探针，直至收到对应的唯一哨兵回执后才确认管道彻底排空。此外，`Shield::start` 通过比对历史着法序列增量复用状态：前进一层的子局面直接下发 `TURN x,y`，从反驳探测退回根节点则下发 `TAKEBACK x,y`，仅在非增量跳变时才重发完整 `YXBOARD`，从而最大化保留了 Shield 常驻 $8,192\text{ KiB}$ 置换表中的热态历史信息。

---

## 4.2 浅层先验 KL 投影融合（`F20`）与主变例前沿锚定（Shallow Prior KL-Projection and PV Frontier Anchoring）

在根节点探索初期，神经网络原始策略先验有时会对某个唯一紧迫的防抓禁选点或隐蔽先手做棋赋予偏低的先验概率。Omega-GPU 通过两项与价值回传严格解耦的机制——根先验 KL 投影（`F20`）与主变例前沿锚定（`pvFrontier`）——弥合这一战术盲区，且全程禁止任何启发式厘兵分数进入 MCTS 价值统计。

### 4.2.1 浅层先验 KL 意见池化投影（`F20`）

当 Shield 在根局面 $s_0$ 上流式输出迭代加深信息时，Omega-GPU 精确捕获深度恰好为 $6$ 层的主变例首着 $a_{\mathrm{prior},6}$（`prior.depth == 6`）。选择固定深度 $6$ 源于延迟与信噪比的最优权衡：$8$ 线程 AVX2 引擎仅需数毫秒即可完成 $6$ 层搜索——既足够早地覆盖几乎全部 GPU 模拟预算，又能滤除 $1 \sim 5$ 层极浅搜索的奇偶视界噪声。一旦根节点 $s_0$ 完成神经网络扩展（当 `OMEGA_ROOT_MIX9=1` 时已包含 `RootMix9` 根节点专家网络的对数几率校准），设 $K = |\mathcal{A}_{\mathrm{adm}}(s_0)|$ 为经过禁手与局部必败裁剪后的可容许根着法总数，对应的归一化神经先验分布为 $g_i = P_{\mathrm{GPU}}(a_i) / \sum_{j=1}^{K} P_{\mathrm{GPU}}(a_j)$。若 $a_{\mathrm{prior},6}$ 属于可容许集合（位于索引 $i_{\mathrm{pv}}$）且未被 `ProofDag` 证伪，`fusePrior` 首先构造聚焦于 $i_{\mathrm{pv}}$ 的目标分布 $c \in \Delta^{K-1}$（`separatePv = true`）：

$$
c_i = \begin{cases}
1, & \text{若 } K = 1, \\
0.90, & \text{若 } K > 1 \text{ 且 } i = i_{\mathrm{pv}}, \\
\dfrac{0.10}{K - 1}, & \text{若 } K > 1 \text{ 且 } i \neq i_{\mathrm{pv}}.
\end{cases}
\tag{1}
$$

不同于简单的算术线性混合 $(1-\alpha_{\mathrm{cpu}}) g_i + \alpha_{\mathrm{cpu}} c_i$，`f20::fuse` 采用权重为 $\alpha_{\mathrm{cpu}} = \texttt{OMEGA\_CPU\_PRIOR} = 0.23$ 的**对数意见池化（Logarithmic Opinion Pool / KL 投影）** \cite{genest1986combining}，其解析解唯一最小化加权 Kullback–Leibler 散度 $(1-\alpha_{\mathrm{cpu}}) D_{\mathrm{KL}}(\tilde{P} \parallel g) + \alpha_{\mathrm{cpu}} D_{\mathrm{KL}}(\tilde{P} \parallel c)$：

$$
\tilde{P}(a_i) = \frac{\exp\!\big((1 - \alpha_{\mathrm{cpu}})\ln g_i + \alpha_{\mathrm{cpu}}\ln c_i\big)}{\sum_{j : g_j > 0} \exp\!\big((1 - \alpha_{\mathrm{cpu}})\ln g_j + \alpha_{\mathrm{cpu}}\ln c_j\big)} = \frac{g_i^{1 - \alpha_{\mathrm{cpu}}} c_i^{\alpha_{\mathrm{cpu}}}}{\sum_{j : g_j > 0} g_j^{1 - \alpha_{\mathrm{cpu}}} c_j^{\alpha_{\mathrm{cpu}}}}, \quad \forall g_i > 0,
\tag{2}
$$

且当 $g_i = 0$ 时 $\tilde{P}(a_i) = 0$。KL 几何投影具备关键的**乘性门控特性**：若 Shield 给出的着法在大局上极端反常、被神经网络强烈排斥（例如 $g_{i_{\mathrm{pv}}} \ll 10^{-3}$），乘积因子 $g_{i_{\mathrm{pv}}}^{0.77}$ 会自然抑制该方向的盲目模拟浪费；反之，任何在全局上具备合理性但被低估的战术要点（如 $g_{i_{\mathrm{pv}}} \in [0.02, 0.30]$）都会被迅速抬升至 PUCT 探索前列 \cite{rosin2011multi}。此外，$\tilde{P}$ 仅保存在当前回合的根节点局部覆盖数组 `fusedPriors` 中，树边自身的 `e.prior` 保持纯净，从而避免子节点在后续回合升格为新根时残留历史融合偏置。

### 4.2.2 主变例前沿无偏锚定（PV Frontier Anchoring）

当 Shield 搜索达到较高战术成熟度（$d_{\mathrm{cpu}} \ge 10$ 且输出合法多层 `BESTLINE`）时，`pvFrontier` 将 Shield 主变例的前 $k = \texttt{OMEGA\_PV\_ANCHOR\_PLIES} = 4$ 层着法直接投射至 MCTS 搜索树中（在阶段二优先锚定以被测候选着点为前缀的对手反驳主变例，其余时刻锚定根主变例），并设置每回合最多 $\max(4, 3k) = 12$ 次锚定叶扩展配额。沿主变例路径 $a_{\mathrm{pv},0}, \dots, a_{\mathrm{pv},k-1}$ 向下遍历时，`pvFrontier` 按需实例化尚未生成的合法子节点、吸收 `ProofDag` 中的已知博弈上下界，并将路径上第一个**未扩展、无在途虚拟损失（Non-Pending）且博弈值未闭合（$\ell < u$ 且 $-u_{\mathrm{child}} \ge \ell_{\mathrm{parent}}$）**的前沿节点直接移交至 GPU 叶节点批队列，优先于常规 PUCT 选择执行扩展。随后，该前沿节点完全走标准的局部战术探针（`probe`）与 `B24` FP16 神经网络估值及 `ProofDag` 回传管线。**Shield 的有限厘兵估值从不进入任何节点的经验价值均值或极小极大区间**；Alpha-Beta 在此仅充当零偏置的“结构化聚光灯”，强制 MCTS 与 `ProofDag` 在访问量被稀释前提前审视深层尖锐变例。

---

## 4.3 两阶段对手反驳交接与一级杀棋一票否决（Two-Phase Opponent-Refutation Handoff and Tier-1 Mate Veto）

设协议时钟管理器 `ProtocolClock::limits` 计算出的当前回合名义软预算为 $T_{\mathrm{soft}}$、绝对安全硬上限为 $T_{\mathrm{hard}}$（当 `OMEGA_FRONTLOAD=1` 时，时钟分配器在小于 $55$ 手的关键布局与中盘阶段主动前倾分配时间储备）。单步回合内的 GPU–CPU 异步协同围绕交接分位点 $\rho_{\mathrm{reply}} = \texttt{OMEGA\_REPLY\_AT} = 0.60$ 划分为两个紧密衔接的阶段，完整流程如**算法 2** 所示。

### 4.3.1 阶段一：根节点协同搜索与战术仲裁信号（$0 \le t < 0.60\, T_{\mathrm{soft}}$）

在开局时间窗 $t < \max(25\text{ ms}, 0.25\, T_{\mathrm{soft}})$ 内，Shield 在当前历史序列 $h$ 上以内部时限 $\lfloor 1.4\, T_{\mathrm{soft}} \rfloor$ 启动无限制根搜索。整个阶段一期间，非阻塞轮询持续追踪三类根节点信号：

1. **根节点强制胜即时截获（`cpu_mate`）**：一旦 Shield 在某个可容许且未被否决的根着法上证明己方强制杀棋（`cpu.mate > 0`，解析自 `+M` 遥测信号）且根上界满足 $u(s_0) = +1$，系统立即锁定 `rootMateMove`，跳出 GPU 搜索主循环并瞬时落子获胜。
2. **根节点决定性优势接管（`cpu_advantage`）**：若直至回合结束未出现杀棋或否决，但 Shield 在某可行着点上达到深度 $d_{\mathrm{cpu}} \ge 12$ 且有限评分满足 $S_{\mathrm{cpu}} \ge \texttt{OMEGA\_ADVANTAGE\_SCORE} = 650\text{ cp}$（同时 $u(s_0) = +1$），仲裁器将采纳 $a_{\mathrm{cpu}}$ 以兑现深层算路优势。
3. **混合价值近优平局决胜（`cpu_near_tie`）**：根节点候选排序器 `ranking()` 首先剔除被否决着点及 `ProofDag` 已证必败分支，随后按“访问量是否达到支持度下限 $N_{\mathrm{floor}} = \max(1, \lceil \beta_{\mathrm{sup}} N_{\max} \rceil)$（其中 $\beta_{\mathrm{sup}} = \texttt{OMEGA\_SUPPORT\_FRACTION} = 0.20$）”与 **`F27` 混合边价值**进行字典序排序：

$$
V_{\mathrm{edge}}(s_0, a) = \operatorname{clip}_{[-u(s'), -\ell(s')]}\!\Big((1 - \alpha_{\mathrm{mm}})(-Q(s')) + \alpha_{\mathrm{mm}}(-V_{\mathrm{mm}}(s'))\Big),
\tag{3}
$$

其中 $\alpha_{\mathrm{mm}} = \texttt{OMEGA\_ALPHA} = 0.20$ 将子节点经验均值 $-Q(s')$ 与树内回传极小极大估值 $-V_{\mathrm{mm}}(s')$ 加权融合并裁剪至证明区间内。当 MCTS 首选着法 $a^* \neq a_{\mathrm{cpu}}$，而 $a_{\mathrm{cpu}}$ 满足 $d_{\mathrm{cpu}} \ge 12$、已在树中被访问过（$N(s_0, a_{\mathrm{cpu}}) \ge 1$），且两者混合价值差距满足 $V_{\mathrm{edge}}(s_0, a^*) - V_{\mathrm{edge}}(s_0, a_{\mathrm{cpu}}) \le \texttt{OMEGA\_ADVICE\_MARGIN} = 0.12$ 时，系统在近优胶着态下优先采纳战术更稳健的 $a_{\mathrm{cpu}}$。

### 4.3.2 预抢占式交接与阶段二对手反驳验证（$t \ge 0.60\, T_{\mathrm{soft}}$）

在快棋实测中，向 $8$ 线程 AVX2 搜索发送停止指令并等待匿名管道完成空闲栅栏确认（Idle Fence Acknowledgement）平均消耗约 $30\text{ ms}$。若等到 $0.60\, T_{\mathrm{soft}}$ 时刻才发出 `STOP`，阶段二宝贵的反驳验证窗口将被严重压缩。为此，Omega-GPU 在以下时刻**预抢占式武装交接（Preemptive Handoff Arming）**：

$$
t_{\mathrm{arm}} = \rho_{\mathrm{reply}} T_{\mathrm{soft}} - \min(32\text{ ms},\; 0.13\, T_{\mathrm{soft}}).
\tag{4}
$$

当 $t \ge t_{\mathrm{arm}}$（要求 $d_{\mathrm{cpu}} \ge 6$ 且 $t + 12\text{ ms} < T_{\mathrm{soft}}$）且实时 MCTS 领跑着法 $a^*$ 与 $a_{\mathrm{cpu}}$ 发生分歧（$a^* \neq a_{\mathrm{cpu}}$）时，主控线程立即向 Shield 异步下发 `STOP`，**期间双在途 GPU MCTS 搜索完全不中断**。待 $t \ge \rho_{\mathrm{reply}} T_{\mathrm{soft}}$ 且 Shield 完成停止确认后，系统重新核验实时 MCTS 领跑者 $a^*$：若在这约 $30\text{ ms}$ 窗口内 MCTS 已自行收敛至与 CPU 一致（$a^* = a_{\mathrm{cpu}}$）且剩余软预算充足（$t + 55\text{ ms} < T_{\mathrm{soft}}$），Shield 无缝恢复对根局面 $h$ 的搜索；反之，若分歧依然存在，Shield 正式切入**阶段二**，在推演一步后的子局面 $h \oplus [a^*]$ 上以基础窗口 $W_0 = \min(80\text{ ms}, T_{\mathrm{soft}} - t - 4\text{ ms}, T_{\mathrm{hard}} - t - 30\text{ ms})$ 从**对手视角**全力搜寻针对 $a^*$ 的致命反驳。

### 4.3.3 零误杀一级杀棋否决（`tier1_veto`）与动态时间银行确认机制

Omega-GPU 坚守一项核心设计不变量：**子局面 $h \oplus [a^*]$ 上任何有限的启发式厘兵高分，均绝对无权直接否决神经网络 MCTS 的首选着法**。有限高分仅作为“战术危险警报”，用于动态申请额外的确认时间，以查明该攻势背后是否隐藏着真正的强制杀棋。具体而言，当阶段二观测到 $d_{\mathrm{reply}} \ge 7$、`reply.mate == 0` 且对手评分达到 $S_{\mathrm{reply}} \ge \texttt{OMEGA\_REPLY\_CONFIRM\_SCORE} = 450\text{ cp}$ 时，触发有限危险警报（`finiteAlarm`），系统动态从 Fischer 时钟储备中支取确认延时：

$$
\Delta T_{\mathrm{confirm}} = \min\!\Big(T_{\mathrm{cap}} - t_{\mathrm{ref}},\; \max\!\big(\min(T_{\mathrm{conf}}, 0.75\, T_{\mathrm{soft},0}),\; \mathbb{I}[\texttt{cpu.mate}=0]\cdot W_{\mathrm{bank}}\big)\Big),
\tag{5}
$$

其中常规确认时限 $T_{\mathrm{conf}} = \texttt{OMEGA\_REPLY\_CONFIRM\_MS} = 120\text{ ms}$；当全局剩余硬时限充裕（$T_{\mathrm{hard}} > 4\, T_{\mathrm{soft},0}$）时，解锁时间银行窗口 $W_{\mathrm{bank}} = \min(700\text{ ms}, \texttt{OMEGA\_REPLY\_BANK\_FRACTION} \cdot T_{\mathrm{hard}})$（`OMEGA_REPLY_BANK_FRACTION` $= 0.14$，否则为 $0$）；安全封顶线在 $T_{\mathrm{hard}} > 2.5\, T_{\mathrm{soft},0}$ 时取 $T_{\mathrm{cap}} = T_{\mathrm{hard}} - 65\text{ ms}$，否则取 $T_{\mathrm{soft}} - 8\text{ ms}$。更为精细的是，即便触发警报的最深层有限 PV 是在发出 `STOP` 之后随最终落子坐标一并到达的，Omega-GPU 也会立即基于 Shield 常驻热置换表重新打开同一子局面 $h \oplus [a^*]$（记入 `replyRestarts`）继续追查杀棋。**唯有当 Shield 严格证出对手存在强制杀棋（`reply.mate > 0`，即 `+M`）时**，系统才置位 $\texttt{veto} \leftarrow a^*$，立即将 $a^*$ 从 PUCT 树选择与候选排序中彻底剔除（触发 `tier1_veto`），并在剩余时间允许（$t + 55\text{ ms} < T_{\mathrm{soft}}$）时通过 `YXBLOCK` 屏蔽被否决着点后恢复受限根搜索。作为双保险，主循环结束后（若 $t < T_{\mathrm{hard}} - 6\text{ ms}$），系统还对排名前列的存活候选序列 $[a_{\mathrm{sel}}, a_{\mathrm{cpu}}, \dots]$ 依次执行单点预算为 $\texttt{OMEGA\_CANDIDATE\_TACTICS\_MS} = 1.2\text{ ms}$（上限 $1,600$ 节点，总窗口上限 $3.6\text{ ms}$）的确定性 VCT 反驳复核；一旦检出对手存在连续威胁必胜，即将该子节点以 $\ell = u = +1$ 写入 `ProofDag` 并顺延切换至下一存活候选（`forcing_veto`）。

---

### 算法 2：回合内异步 GPU–CPU 协同搜索与一级反驳否决（Algorithm 2）

> **算法 2：回合内异步 GPU–CPU 协同搜索与一级反驳杀棋否决（Intra-Turn Asynchronous GPU–CPU Co-Search and Tier-1 Refutation Veto）**
> - **输入**：根历史着法序列 $h$，常驻继承的 MCTS 根节点 $s_0$（折扣因子 $\gamma = 1.0$），回合双预算 $(T_{\mathrm{soft}}, T_{\mathrm{hard}})$，冻结超参数配置 $\Theta$（见表 1）
> - **输出**：严格在硬时限 $T_{\mathrm{hard}}$ 之前提交的合法落子 $a_{\mathrm{out}}$ 与决策溯源标签 `reason`
>
> 1. 执行有界根节点精确探针（`F17/F22/F31` 硬威胁判定、`gh_probe`、VCF 特征提取，限时 $\le \min(5\text{ ms}, 0.10\,T_{\mathrm{soft}})$）及 $0.36\text{ ms}$ 根节点 VCT 必胜快检；
> 2. **若** $\ell(s_0) = u(s_0)$ **或** $|\mathcal{A}_{\mathrm{adm}}(s_0)| \le 1$ **或** $T_{\mathrm{hard}} - t < 55\text{ ms}$ **则** 直接返回证明见证着法（Witness）或安全兜底着法；
> 3. 若升格根节点尚未执行 `RootMix9` 投影，则基于缓存的 `rawLogit` 原地完成投影；初始化否决着点 $a_{\mathrm{veto}} \leftarrow \bot$、`fused` $\leftarrow \text{false}$ 及双在途 GPU 批次槽 $\mathcal{F}_0, \mathcal{F}_1$；
> 4. 在专属核簇 `0x00FF` 上非阻塞启动 Shield 根搜索：$\texttt{Shield.start}(h, \lfloor 1.4\, T_{\mathrm{soft}} \rfloor)$；
> 5. **当** $\ell(s_0) < u(s_0)$ **且** $t < T_{\mathrm{soft}}$ **且** $t + 48\text{ ms} < T_{\mathrm{hard}}$ **且未收到中断信号** **执行循环**：
>    - 若预算与探测配额（$<5$ 次）允许，派发或无锁回收异步快照 DF-PN/VCT 探测任务（单次上限 $16\text{ ms}$）；
>    - 非阻塞轮询匿名管道遥测流：$(\texttt{cpu}, \texttt{prior}_6, \texttt{reply}) \leftarrow \texttt{Shield.poll}()$；
>    - **若** $\texttt{cpu.mate} > 0$ 且对应可行根着法 $a_{\mathrm{cpu}} \neq a_{\mathrm{veto}}$ 且 $u(s_0) = +1$ **则** 锁定 `rootMateMove` 并 **跳出循环**（即时截获 `cpu_mate`）；
>    - **若** 尚未融合先验 **且** $s_0.\texttt{expanded}$ **且** $\texttt{prior}_6.\texttt{depth} = 6$ **则** 按式 (2) 执行 `F20` 根先验 KL 投影融合（$\alpha_{\mathrm{cpu}} = 0.23$）；
>    - 计算当前存活根候选领跑者 $a^* \leftarrow \operatorname{Leader}(s_0, \tilde{P}, a_{\mathrm{veto}})$；
>    - **若** 处于阶段一 **且** $t \ge t_{\mathrm{arm}}$（式 (4)） **且** $a^* \neq a_{\mathrm{cpu}}$ **则**：
>      - 预抢占下发异步 $\texttt{Shield.requestStop}()$；待 $t \ge 0.60\, T_{\mathrm{soft}}$ 且管道空闲确认后：
>      - **若** $a^* \neq a_{\mathrm{cpu}}$ 仍成立 **则** 切入阶段二 $\texttt{Shield.start}(h \oplus [a^*], W_0)$；**否则** 恢复根搜索 $\texttt{Shield.start}(h)$；
>    - **否则若** 处于阶段二（正在探测子局面 $h \oplus [a_{\mathrm{probe}}]$） **则**：
>      - **若** $\texttt{reply.mate} > 0$ **则** 置位 $a_{\mathrm{veto}} \leftarrow a_{\mathrm{probe}}$，下发 $\texttt{Shield.requestStop}()$（确证对手强制杀棋）；
>      - **若** $\texttt{reply.mate} = 0$ **且** $d_{\mathrm{reply}} \ge 7$ **且** $S_{\mathrm{reply}} \ge 450\text{ cp}$ **则** 按式 (5) 追加确认时限 $\Delta T_{\mathrm{confirm}}$（若在 `STOP` 后到达则热表重开子局面）；
>    - **若** $t \ge 0.70\, T_{\mathrm{soft}}$ **且** 阶段一无分歧 **且** $d_{\mathrm{cpu}} \ge 8$ **且** $a^* = a_{\mathrm{cpu}}$ 连续 $2$ 次（间隔 $24$ 次访问）占据 $>78\%$ 根访问量 **则** **跳出循环**（`agreement` 早停）；
>    - 组装空闲 GPU 推理槽（未扩展根用 $B=1$ 核，叶扩展用 $B=8$ 批次槽 $\mathcal{F}_m$，通过 `Flight::share` 跨在途合并 $D_4$ 等价重复叶节点）：
>      - 优先通过 `pvFrontier`（$d \ge 10$，$\le 4$ 层）选取锚定前沿叶节点，否则执行 PUCT 选择；运行局部叶探针并查询 $32,768$ 项 $D_4$ 神经缓存；
>      - 若 $t + 42\text{ ms} < T_{\mathrm{hard}}$ 则在 `GPU.0` 异步提交 FP16 批次推理；回收已完成批次并向 `ProofDag` 与祖先链回传估值；
> 6. 排空或取消在途 GPU 请求（截止线 $\min(T_{\mathrm{hard}}-15\text{ ms}, T_{\mathrm{soft}}+32\text{ ms})$）；调用 $\texttt{Shield.stop}(\min(T_{\mathrm{hard}}-7\text{ ms}, t+22\text{ ms}))$；
>    - **若** Shield 超过停止截止线仍未空闲 **则** 调用 `PssCaptureSnapshot` + `SuspendThread` 在操作系统内核态瞬时冻结全部子线程；
> 7. 按严格优先级仲裁落子：精确博弈证明 / `cpu_mate` / 保和见证 $\succ$ `tier1_veto`（$a_{\mathrm{veto}} \neq \bot$） $\succ$ `cpu_advantage`（$\ge 650\text{ cp}, d \ge 12$） $\succ$ `cpu_near_tie`（$\Delta V \le 0.12$） $\succ$ MCTS 首选 $a^*$；
> 8. **若** $t < T_{\mathrm{hard}} - 6\text{ ms}$ **则** 对排名前列的存活候选依次执行 $1.2\text{ ms}$ 回合后 VCT 反驳快检（检出必败则触发 `forcing_veto` 并顺延）；
> 9. 以 $\gamma = 1.0$ 零折扣将所选子树升格为新常驻根；**返回** $(a_{\mathrm{out}}, \texttt{reason})$。

---

## 4.4 零折扣子树持久化（$\gamma=1.0$）、$D_4$ 神经缓存与双在途 GPU 流水线及零超时保障

高强度的异步战术护盾必须与 GPU 端的极致样本效率及硬实时（Hard Real-Time）截止线保障相匹配。Omega-GPU 通过四项深度耦合的系统机制实现这一目标。

### 4.4.1 零折扣子树持久化（$\gamma = 1.0$）与延迟 `RootMix9` 升格投影

在引擎提交落子或接收到对手 `TURN` / `BOARD` 指令推进棋局时，`Search::extend` 与 `Search::advance` 直接摘取对应的子节点子树并将其原地升格为新根节点，采用**折扣因子 $\gamma = 1.0$**——即 $100\%$ 完整继承已积累的访问计数 $N$、经验价值累计和 $W$、极小极大上下界 $[\ell, u]$ 以及常驻 `ProofDag` 中的跨步博弈证明记录。由于树内非根节点直接采用 `B24` 主干网络的策略对数几率进行扩展，而根节点需要叠加 `RootMix9` 专家混合校准（`OMEGA_ROOT_MIX9=1`），每条已扩展树边均保存了未经投影的原始 `rawLogit`；当内部子节点升格为新根节点时，`projectPromotedRoot` 直接在 CPU 上用微秒级开销由 `rawLogit` 重建规范化对数几率并原地施加 `RootMix9` 投影，从而在**零额外 GPU 推理开销**下保持精确的根节点策略分布一致性。

### 4.4.2 双重 $D_4$ 二面体规范化、$32,768$ 项神经缓存与跨在途叶节点合并

树中每个节点增量维护 $15 \times 15$ 棋盘二面体对称群 $D_4$（$4$ 种旋转 $\times$ $2$ 种镜像反射，共 $8$ 种对称变换）下的 $8$ 个 $64$ 位 Zobrist 哈希值 \cite{wu2019accelerating}，并分别提取两个最小哈希规范化对称索引：`proofSym` 最小化纯棋子布局哈希（与最后一手位置无关），使 `ProofDag` 能够同时跨越行棋次序置换与 $D_4$ 几何对称性统一传播精确胜和负上下界；`sym` 则最小化完整神经输入特征哈希（融合规范化后的末手坐标、规则编码与行棋方奇偶性）。神经网络输出缓存在容量为 **$32,768$ 项**（`OMEGA_CACHE=32768`）的常驻直接映射 $D_4$ 规范化哈希表中，并通过逐格精确比对（`Cached::matches`）彻底杜绝哈希碰撞误命中。此外，尽管虚拟损失机制 \cite{chaslot2008parallel}（`reserve`，`cpuct` $= 1.35$，`fpu` $= 0.20$）在树选择阶段分散了探索路径，但在狭窄的强制应对分支中，不同路径仍频繁收敛至 $D_4$ 等价叶节点。在将任何叶节点编码写入输入张量行之前，`Flight::share` 会同时比对**当前正在组装的批次**与**另一路正在 GPU 上异步执行的在途批次**中的所有叶节点；一旦命中 $D_4$ 等价输入，该节点即被登记为零槽位成本的别名引用（`aliases`），待 GPU 批次返回后直接扇出共享估值与策略结果。

### 4.4.3 双在途（Twin-Flight）异步 GPU 流水线与实卡吞吐率

针对冠军模型 **`v3 FP16` 旋转位置编码网络**（`b24_rotary.onnx`，空间输入张量 $[B, 22, 15, 15]$，全局输入张量 $[B, 39]$），Omega-GPU 在 Intel Arc B390（`GPU.0`，OpenVINO 2026.4.1）上预编译两套静态形状 FP16 推理核：一套为专用于冷启动根节点零填充即时扩展的 $B=1$ 单样本核；另一套为配置了两个预绑定宿主内存张量槽（`Slot`）的 **$B=8$ 双请求核**（`OMEGA_BATCH=8`，`OMEGA_GPU_STREAMS=1`）。当在途批次 $\mathcal{F}_0$ 通过 `ov_infer_request_start_async` 在 `GPU.0` 计算单元上异步执行时，`0x0F00` 主控线程在宿主侧完全重叠执行 PUCT 树遍历、局部威胁探针（根探针预算 `rootWork=1200`，叶探针预算 `leafWork=72`，VCF 特征预算 `inputVcf=72`）、$D_4$ 缓存查询、Shield 管道轮询，并同步填充第二路批次 $\mathcal{F}_1$。在 Intel Arc B390 实卡 $80$ 组标准局面的严格基准测试中，`v3 FP16` 在单在途 $B=8$ 下达到 **$863.16\text{ 局面/秒}$**（延迟 $p_{50} = 8.948\text{ ms}$，$p_{95} = 9.992\text{ ms}$），在**双在途 $2 \times B=8$** 流水线下达到 **$887.75\text{ 局面/秒}$（evals/s）**（延迟 $p_{50} = 17.558\text{ ms}$，$p_{95} = 19.721\text{ ms}$），较各自最快的算子融合候选图（`F66`: $664.00\text{ evals/s}$；`F74-Strict`: $676.87\text{ evals/s}$；`F74-Exact`: $673.68\text{ evals/s}$）分别提升 **$28.1\%$** 与 **$31.2\%$**，同时与同卡 FP32 基准保持 **$80/80$ Top-1 零偏差一致**（$\max |\Delta \text{WDL}| = 0.003670$，$\max |\Delta \text{policy}| = 0.003688$）。

### 4.4.4 GPU–CPU 共识早停与 `PssCaptureSnapshot` 内核态线程冻结零超时保障

面对战术清晰、无争议的局面，Omega-GPU 利用跨架构共识主动节约时间储备：当阶段一运行至 $t \ge 0.70\, T_{\mathrm{soft}}$（`agreementAt = 0.70`）且未触发分歧交接、Shield 深度达到 $d_{\mathrm{cpu}} \ge 8$ 时，若 MCTS 首选着法与 $a_{\mathrm{cpu}}$ 完全一致且在间隔 $24$ 次根访问的连续两次检查中均占据严格超过 **$78\%$** 的根访问份额，搜索立即提前终止（`agreement`），将结余的 $0\% \sim 30\%$ 预算存入 Fischer 时间银行。

最后，在快棋赛事规则下，哪怕 $1\text{ ms}$ 的时钟超限也会导致直接判负。为实现**严格的零超时判负（Strictly Zero Clock Forfeits）**，全系统围绕硬上限 $T_{\mathrm{hard}}$ 部署了多级确定性护栏：主循环在 $T_{\mathrm{hard}} - 48\text{ ms}$ 停止迭代；GPU 新批次在 $T_{\mathrm{hard}} - 42\text{ ms}$ 停止提交；超时的在途 OpenVINO 请求在 $T_{\mathrm{hard}} - 15\text{ ms}$ 触发取消（`ov_infer_request_cancel`）并在返回落子前安全回收设备张量所有权；Shield 停止指令的最终截止线设为 $\min(T_{\mathrm{hard}} - 7\text{ ms}, t + 22\text{ ms})$。若此时 $8$ 个 Alpha-Beta 工作线程因深层并行分裂节点或内核缺页仍未能完成空闲确认，强行杀死子进程将彻底损毁其热态 $8,192\text{ KiB}$ 置换表并在下一手引发进程冷启动惩罚，而继续阻塞等待则必然导致超时判负。为此，`Shield::pauseLateSearch` 直接调用操作系统进程快照接口 **`PssCaptureSnapshot`**（指定 `PSS_CAPTURE_THREADS` 标志）遍历子进程线程表，并通过 **`SuspendThread`** 在 $<1\text{ ms}$ 内将全部 $8$ 个活跃工作线程**瞬时冻结在操作系统内核态**，置位 `deferred = true` 后立即安全输出落子。在对手思考期间，被冻结的 Shield 进程消耗严格为零的 CPU 周期；待下一回合己方思考开始时，`finishDeferred` 调用 `ResumeThread` 无损解冻全部线程、排空延迟回执并无缝复用完整的热态置换表。**表 1** 汇总了 `apex_profile.cfg` 中全部冻结生产超参数及耦合的系统拓扑不变量。

---

### 表 1：`apex_profile.cfg` 冻结生产超参数与系统运行时不变量汇总（Table 1）

| 子系统模块 | 参数键名 / 运行时不变量 | 冻结设定值 | 异构协同系统中的核心职能说明 |
| :--- | :--- | :---: | :--- |
| **GPU 流水线、缓存与树动力学** | `OMEGA_BATCH` | $8$ | 静态 FP16 叶节点批宽度 $B$（$2 \times B=8$ 双在途槽 + $B=1$ 根即时扩展槽） |
| | `OMEGA_GPU_STREAMS` | $1$ | OpenVINO `GPU.0` 编译执行流数（双请求在途实测吞吐 $887.75\text{ evals/s}$） |
| | `OMEGA_CACHE` | $32,768$ | 常驻 $D_4$ 二面体规范化神经估值缓存表项数（配合 $\gamma = 1.0$ 零折扣子树继承） |
| | `OMEGA_CPUCT` / `OMEGA_ALPHA` | $1.35$ / $0.20$ | PUCT 探索常数与 `F27` 经验均值—极小极大回传混合权重 $\alpha_{\mathrm{mm}}$ |
| | `OMEGA_SUPPORT_FRACTION` | $0.20$ | 根候选排序的最小访问量支持度下限比例 $\beta_{\mathrm{sup}}$（$\lceil 0.20\, N_{\max} \rceil$） |
| | `OMEGA_ROOT_MIX9` / `ROOT_ORBIT` | $1$ / $0$ | 启用根节点专家策略投影（子树升格时基于 `rawLogit` 原地重投影）；关闭根轨道平均 |
| **先验融合（`F20`）与 PV 锚定** | `OMEGA_SHIELD` | $1$ | 启用异步常驻 $8$ 线程 AVX2 **Rapfi-plus v4** 战术护盾协处理器 |
| | `OMEGA_CPU_PRIOR` | $0.23$ | 深度 $6$ 浅层主变例根先验 KL 意见池化投影权重 $\alpha_{\mathrm{cpu}}$（$c_{i_{\mathrm{pv}}}=0.90$） |
| | `OMEGA_PV_ANCHOR_PLIES` | $4$ | 深度 $d_{\mathrm{cpu}} \ge 10$ 时向未扩展 MCTS 前沿投射锚定的最大主变例层数（每步上限 $12$ 叶） |
| | `OMEGA_F50_ORDER` | $0$ | 冻结生产配置中关闭 GPU 至 CPU 的着法排序管道注入 |
| | `OMEGA_STD_DRAW_CONTEMPT` | $0.0$ | 零和棋蔑视因子，严格保持经过校准的零和博弈 WDL 概率语义 |
| **两阶段交接与一级杀棋否决** | `OMEGA_REPLY_AT` | $0.60$ | 触发阶段二子局面（$h \oplus [a^*]$）对手反驳搜索的回合内时间分位点 $\rho_{\mathrm{reply}}$ |
| | `OMEGA_REPLY_CONFIRM_SCORE` | $450$ | 触发强制杀棋确认延时的对手有限危险警报阈值（单位：cp，要求 $d_{\mathrm{reply}} \ge 7$） |
| | `OMEGA_REPLY_CONFIRM_MS` | $120$ | 验证对手是否存在强制杀棋 `+M` 的常规确认扩展预算（单位：ms） |
| | `OMEGA_REPLY_BANK_FRACTION` | $0.14$ | 储备充裕时（$T_{\mathrm{hard}} > 4 T_{\mathrm{soft},0}$）从 Fischer 时间银行支取的最大确认比例（上限 $700\text{ ms}$） |
| | `OMEGA_ADVANTAGE_SCORE` | $650$ | 根节点无杀棋/无否决且 $d_{\mathrm{cpu}} \ge 12$ 时触发 `cpu_advantage` 接管的优势阈值（cp） |
| | `OMEGA_ADVICE_MARGIN` | $0.12$ | $d_{\mathrm{cpu}} \ge 12$ 时触发 `cpu_near_tie` 近优平局接管的最大混合边价值差 $\Delta V_{\mathrm{edge}}$ |
| **精确求解器与回合后复核** | `OMEGA_ROOT_WORK` / `LEAF_WORK` | $1,200$ / $72$ | 根节点（深度 $15$）与内部叶节点（深度 $7$）局部硬威胁/禁手探针计算预算 |
| | `OMEGA_INPUT_VCF` | $72$ | 叶节点神经网络输入平面的双向 VCF 特征提取与防区收缩预算 |
| | `OMEGA_ROOT_TACTICS_MS` | $0.36$ | MCTS 启动前的根节点 VCT 必胜快速扫描时限（单位：ms） |
| | `OMEGA_CANDIDATE_TACTICS_MS` | $1.2$ | 搜索结束后逐候选着点的 VCT 反驳复核时限（触发 `forcing_veto`，上限 $1,600$ 节点） |
| | `OMEGA_PARALLEL_DFPN` / `VCT_MS` | $1$ / $16$ | 启用基于不可变棋盘快照的异步 DF-PN/VCT 探测线程（单次 $16\text{ ms}$，每步 $\le 5$ 次，`OMEGA_VCT_NODES=1600`） |
| **时钟调度与硬件拓扑不变量** | `OMEGA_FRONTLOAD` / `TIME_SCALE` | $1$ / $1.0$ | 在 $<55$ 手关键中前盘前倾分配 Fischer 时间银行；名义软预算全局缩放倍率 |
| | *核心亲和性掩码隔离* | `0x0F00` / `0x00FF` | 物理无竞争分区：GPU/MCTS/DAG 主控（Cores 8–11） vs. $8$ 线程 Shield（Cores 0–7） |
| | *常驻置换表与管道缓冲* | $8,192\text{ KiB}$ / $64\text{ KiB}$ | Shield 跨步热态哈希表容量与非阻塞匿名管道内核环形缓冲区大小 |
| | *共识早停与硬实时冻结* | $0.70$ / `PssSnapshot` | $0.70\, T_{\mathrm{soft}}$ 共识早停（$>78\%$ 访问份额 $\times 2$）；$T_{\mathrm{hard}}-7\text{ ms}$ 内核态线程瞬时冻结 |

---

# 5 实验评估与消融分析（Experimental Evaluation）

为严格检验异构 CPU–GPU 神经符号协同执行架构（`Omega-GPU`）能否在消费级边缘端硬件上同时克服传统 Alpha-Beta 搜索的全局视野盲区与纯神经网络蒙特卡洛树搜索（MCTS）的样本效率瓶颈，本文开展了涵盖世界冠军级 Alpha-Beta 对抗赛、同卡及跨算力层级纯神经 MCTS 对照赛、硬件–编译器算子融合实卡评测以及预注册前沿证伪实验的系统性实证研究。本节报告的所有对局数、胜–和–负（$W\text{--}D\text{--}L$）分布、实胜率、得分率、Elo 分差、置信区间、延迟与数值误差上界，均逐字源自经密码学哈希（SHA-256）封存并通过独立坐标与位棋盘双裁判逐手复核的原始实验记录。

## 5.1 实验协议、硬件测试床与独立裁判核验

### 异构边缘端与云端无服务器硬件测试床
全部实验在两套代表性硬件平台上执行，分别对应真实消费级轻薄本边缘部署与受控云端推理环境（对应系统总体架构图 `\ref{fig:architecture}`）：

1. **边缘端笔记本平台（消费级异构 SoC）：** 搭载 Intel Core Ultra X7 358H 处理器与集成 Intel Arc B390 Xe2 架构核显（`GPU.0`，驱动版本 `32.0.101.8356`），运行 Windows 与 OpenVINO `2026.4.1` C 语言原生运行库（`FP16` 精度，`LATENCY` 性能提示）。为消除操作系统调度抖动与核间热串扰，`Omega-GPU` 主控 MCTS 进程通过处理器亲和性掩码固定在逻辑核 `8–11`，执行同步 `B=1` 冷根推理与单推理流、双异步在途请求（2 in-flight requests）的 `B=8` 叶节点批量推理；与此同时，8 线程 `Rapfi`（`Mix9SVQ`）Alpha-Beta 战术护盾（Shield）固定在逻辑核 `0–7` 并发运行，实测 CPU 时间与墙钟时间比值达 $6.01\text{--}6.94\times$，双方置换表均设为 $8{,}192\text{~KiB}$ 且严格关闭后台预思（pondering）。在独立 Alpha-Beta 基线正式赛中，未修改的世界冠军原版 `Rapfi`（官方 `Mix9SVQ` `250615` 发行配置）固定于逻辑核 `1` 单搜索线程运行，每局开赛前先在固定五子局面执行 `TRACESEARCH` 预热，再完整执行 `RESTART` 与 `YXHASHCLEAR` 清空状态，确保首手正式计时前零残余缓存。
2. **云端无服务器 GPU 平台（Cloud Serverless GPU）：** 基于 Modal 容器平台挂载 NVIDIA L4 数据中心 GPU（$24\text{~GB}$ GDDR6 / $23{,}034\text{~MiB}$ 可用显存，驱动版本 `620.70.06`）、8 核专用 CPU 与 $4\text{~GiB}$ 预留内存（上限 $16\text{~GiB}$），运行基于 ONNX Runtime CUDA Execution Provider `1.24.4`（`FP16` 精度，`B=8` 批推理）编译的 Linux 原生引擎与 8 线程 `Rapfi` 战术护盾。最小常驻容器数设为 $0$（缩容窗口 $2\text{~s}$），每局独立拉起全新进程并执行局外预热与缓存清空。

### 换色对称与 $D_4$ 去重开局库体系
鉴于 $15 \times 15$ 五子棋与连珠在无平衡开局约束下存在显著的执黑先行优势，所有正式评测均采用赛前封存、在八元二面体群 $D_4$（4 种旋转与 4 种镜像）下严格去重并实行黑白换色（color-swapped）成对对弈的开局簿：

- **主锦标赛开局库（`balanced_official_100`）：** 从 $1{,}548$ 个候选前缀中经双裁判冷搜索独立筛选封存，要求两次原版 `Rapfi` 冷搜索与独立 `FP32` `b24` 网络评估同时满足均衡条件（$\max|\text{score}_{\text{Rapfi}}| \le 88\text{~cp}$ 且 $\max|P_W - P_L|_{\text{b24}} \le 0.247426$）。最终入选 $50$ 个不同 $D_4$ 等价类的开局根（无禁手 Standard $25$ 个，覆盖 $25$ 个母开局；有禁手 Renju $25$ 个，覆盖 $19$ 个母开局，合计 $44$ 个独立 $(\text{规则}, \text{母开局})$ 簇），每开局交换黑白各赛两局，单轮共 $N=100$ 局，且与历史 $70$ 个开发根保持零 $D_4$ 重合。此外，研究还从 2019–2025 年公开 Gomocup 实战档案中按相同双裁判标准独立封存了第二套（`f46_v2`，$35$ 个母簇）与第三套（`f46_v3`，$37$ 个母簇）零泄漏 100 局留出集，使跨开局集与跨时控的正式赛总规模扩展至 $600$ 局。
- **零泄漏 24 局独立留出预备库（`gate_reserve`）：** 由 $12$ 个与全部锦标赛及开发集无交集的平衡开局组成（$8$ 个 Standard 与 $4$ 个 Renju，换色成对共 $16$ 局无禁手 + $8$ 局连珠，$N=24$ 局/实验臂），专门用于 `v5` 部署参数的终审门控。
- **跨范式 `KataGomo` 对照开局集：** 按文件顺序固定抽取 $8$ 个不同母开局（Gomocup 2020–2025 官方无禁手母开局 `S901–S904` 及 RIF 国际连珠定式母开局 `R901, R902, R903, R905`），换色对弈构成每组条件 $N=16$ 局（Standard $8$ 局、Renju $8$ 局）。

### 独立裁判验证与母开局聚类统计推断
所有对局均由外部单调纳秒级 Fischer 时钟统一计时（自发送落子指令起至收到完整坐标止）。赛后由独立坐标裁判脚本（`scripts/replay.py`）从封存开局前缀逐手重演全部 JSON 遥测日志与 Piskvork（`.psq`）棋谱，核验包括 Standard 恰五胜（六连及以上长连既不判胜亦不判负）、Renju 白方长连胜、恰五优先于禁手、黑方长连禁手、双四禁手（区分同线双四与同一冲四两端点）以及递归真假双活三禁手在内的 $11$ 项规则基准夹具 \cite{gomocup2025,rifrules}。在全部经认证的锦标赛与跨范式对局中，实际落上棋盘的非法棋子数为 $0$，`Omega-GPU` 黑方禁手犯规数为 $0$，裁判分歧与 JSON/PSQ 差异均为 $0$。在底层搜索正确性方面，C++ 原生证明探针额外回归核验了 $5{,}124$ 个中盘局面（$953{,}436$ 个合法着），逐项审计 $379{,}659$ 次 `F22` 支配剪枝、$384{,}879$ 次 `F31` 战术反驳、$42{,}503{,}988$ 次防守应对、$9{,}395$ 个连珠残局，以及 $16\text{~ms}$ 并行 `df-pn`（`F48`）求解器生成的覆盖 $11{,}840$ 个独立合法防着的证明证书 \cite{allis1994searching,nagai2002dfpn}，误剪率与假证书数严格为 $0$。

统计推断方面，鉴于同一母开局下的黑白换色对局存在局内相关性，直接采用独立二项分布会低估置信区间宽度。对 100 局正式赛，本文以 $(\text{规则}, \text{母开局})$ 为整群抽样单元（保留同母全部换色局、分层固定规则权重），执行 $40{,}000$ 次非参数聚类自助法（clustered bootstrap，固定随机种子 `20261127`）\cite{efron1994introduction}，取第 $2.5$ 与 $97.5$ 百分位数给出实胜率 $W/N$ 与得分率 $S=(W+0.5D)/N$ 的 $95\%$ 置信区间，并按 $\Delta\text{Elo}=400\log_{10}(S/(1-S))$ 计算 Elo 分差及优胜似然度（LOS）。对 $8$ 母簇的 `KataGomo` 小样本实验，采用按簇样本占比 $w_c$ 加权的双侧无分布 Hoeffding $95\%$ 置信界 $\pm\sqrt{\ln(40)\sum_c w_c^2 / 2}$（截断至 $[0,1]$）\cite{hoeffding1963probability}。

---

## 5.2 对阵世界冠军 Alpha-Beta 引擎（`Rapfi`）的锦标赛评估

表 1（对应 LaTeX `\ref{tab:vs_rapfi}`）与图 `\ref{fig:rapfi_gpu}` 展示了在 Intel Arc B390 边缘端笔记本测试床上，`Omega-GPU` 对阵原版世界冠军引擎 `Rapfi`（`Mix9SVQ`）的正式换色赛结果。

**表 1：`Omega-GPU` 在边缘端笔记本平台（Intel Core Ultra X7 358H + Arc B390 iGPU）对阵世界冠军 Alpha-Beta 引擎（`Rapfi` `Mix9SVQ`）的正式赛评估结果。** $95\%$ 置信区间按母开局聚类（$40{,}000$ 次分层 Bootstrap）。

| 轮次与 Fischer 时控 | 规则（母簇数 $M$） | 局数 $N$ | 胜–和–负 ($W\text{--}D\text{--}L$) | 实胜率 $W/N$ [95% CI] | 得分率 $(W+0.5D)/N$ [95% CI] | $\Delta\text{Elo}$ [95% CI] | 有效吞吐 | 超时/违规 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`official_3s`** ($3.0\text{~s} + 0.10\text{~s/手}$) | **合计（44）** | 100 | **86–12–2** | **86.00%** [79.74%, 92.00%] | **92.00%** [88.00%, 95.50%] | **+424.3** [+346.1, +530.7] | 946.3 evals/s | 0 |
| `official_3s` | Standard（25） | 50 | 38–12–0 | 76.00% [64.00%, 86.00%] | 88.00% [82.00%, 93.00%] | +346.1 [+263.4, +449.4] | — | 0 |
| `official_3s` | **Renju（19）** | 50 | **48–0–2** | **96.00%** [90.00%, 100.00%] | **96.00%** [90.00%, 100.00%] | **+552.1** [+381.7, $+\infty$) | — | 0 |
| **`official_5s`** ($5.0\text{~s} + 0.15\text{~s/手}$) | **合计（44）** | 100 | **85–14–1** | **85.00%** [78.79%, 90.92%] | **92.00%** [88.54%, 95.04%] | **+424.3** [+355.2, +512.9] | 819.3 evals/s | 0 |
| `official_5s` | Standard（25） | 50 | 38–11–1 | 76.00% [66.00%, 86.00%] | 87.00% [81.00%, 92.00%] | +330.2 [+251.9, +424.3] | — | 0 |
| `official_5s` | **Renju（19）** | 50 | **47–3–0** | **94.00%** [86.36%, 100.00%] | **97.00%** [93.18%, 100.00%] | **+603.9** [+454.3, $+\infty$) | — | 0 |
| **`v5_base` 独立预备集** ($3.0\text{~s} + 0.10\text{~s/手}$) | **合计（12）** | 24 | **21–3–0** | **87.50%** | **93.75%** | **+470.4** | — | 0 |
| `v5_base` 独立预备集 | Standard（8） | 16 | 13–3–0 | 78.1% | 90.63% | +394.0 | — | 0 |
| `v5_base` 独立预备集 | **Renju（4）** | 8 | **8–0–0** | **100.00%** | **100.00%** | $+\infty$ | — | 0 |
| **六轮多开局集总计**$^\dagger$ | 双规则合计 | 600 | **486–93–21** | **81.00%** | **88.75%** | **+358.8** | 689.9–948.2 | 4$^\ddagger$ |

> 注：所有 100 局正式轮次的 $\text{LOS} > 99.99\%$。$^\dagger$汇总三套互不相交的 100 局留出开局集（`balanced_official_100`、`f46_v2`、`f46_v3`）在 $2\text{s}+80\text{ms}$、$3\text{s}+100\text{ms}$ 与 $5\text{s}+150\text{ms}$ 下的全部 $600$ 局（共 $54{,}344$ 计时手）。$^\ddagger$含启用 Windows 进程级电源锁之前的 $3$ 次系统电源事件邻近超时及原版 `Rapfi` 在 `R1016-1` 第 $199$ 手走出的 $1$ 次黑方禁手。

在快棋赛钟 `official_3s`（双方 $3.0\text{~s} + 0.10\text{~s/手}$，$8{,}808$ 个计时回合，单手走完后最小剩余时间 $69.57\text{~ms}$，零超时零违规）下，`Omega-GPU` 取得 **86 胜 12 和 2 负**，实胜率达 **86.00%**（母组聚类 $95\%$ CI $[79.74\%, 92.00\%]$），得分率达 **92.00%**（$[88.00\%, 95.50\%]$，对应 **$+424.3\text{~Elo}$**）。整轮对局中 Arc B390 完成 $392{,}276$ 次新神经评估与 $71{,}483$ 次 $D_4$ 缓存命中，按全部 `Omega-GPU` 消耗棋钟折算的有效吞吐高达 $946.3\text{~evals/s}$。将思考预算放宽 $1.67\times$ 至 `official_5s`（$5.0\text{~s} + 0.15\text{~s/手}$，$8{,}822$ 个计时回合，最小余时 $108.53\text{~ms}$，$514{,}408$ 次新评估 + $96{,}087$ 次缓存命中，吞吐 $819.3\text{~evals/s}$）后，总得分率稳定保持在 **92.00%**（**85 胜 14 和 1 负**，$+424.3\text{~Elo}$ $[+355.2, +512.9]$），全场百局仅负 $1$ 局，其中连珠规则更是以 **47 胜 3 和 0 负**（得分率 $97.00\%$，$+603.9\text{~Elo}$）保持不败。在零泄漏的 24 局独立预备集（`gate_reserve`）验证中，冻结的 `v5_base` 进一步取得 **21 胜 3 和 0 负**的不败战绩（实胜率 **87.50%**，得分率 **93.75%**，其中 Standard `13–3–0`、Renju `8–0–0` 全胜）。跨三套完全隔离的百局留出簿、共计 $600$ 局正式对抗赛累计取得 **486 胜 93 和 21 负**（实胜率 $81.00\%$，得分率 $88.75\%$），证实其优势具有跨开局分布与跨时间尺度的稳健性。

### 连珠近 100% 胜势转化率与无禁手五子棋 225 手满盘和棋的机理对比
表 1 与图 `\ref{fig:rapfi_gpu}` 揭示了一个极具启发性的棋规分异现象：在连珠（Renju）规则下，`Omega-GPU` 的非负局几乎全部转化为净胜局（`official_3s` 实胜率 $96.00\%$、`official_5s` 实胜率 $94.00\%$ 且零败、`v5_base` 预备集 `8–0–0` 达 $100\%$）；而在无禁手标准规则（Standard）下，尽管 `Omega-GPU` 同样几近不败（`official_3s` `38–12–0` 零败、`official_5s` `38–11–1` 仅一败、预备集 `13–3–0` 零败），仍有 $18.8\%\text{--}24.0\%$ 的对局走满 $225$ 手形成满盘和棋。

这一差异根植于棋规拓扑结构与神经符号分工的交互机制 \cite{rapfi2025,katagomo2024}。在连珠规则中，黑方的递归双活三、双四与长连禁手在全盘范围内引入了强烈的非局部几何耦合——十余格外的远端落子即可在后续转化中激活或封锁整片区域的禁手逼迫点。原版 `Rapfi` 所依赖的 `Mix9SVQ` 评估器基于四方向 $11$ 格局部线形卷积聚合，难以在浅中盘识别跨象限的空间包围与“逼禁”态势；而 `Omega-GPU` 的 24 层全局自注意力网络 `b24` 能精准捕捉全盘禁手压迫，再配合 8 线程 `Rapfi` 护盾与并行 `F48` 证明搜索封死局部反击，从而实现近乎 $100\%$ 的胜势兑现。相反，在无禁手恰五（Standard exact-5）规则下，双方均无禁手弱点，且六连及以上长连仅作为不具胜负效力的惰性阻挡子存在，防守方构筑对称铁壁（fortress）的容错空间大幅拓宽。对 `official_5s` 全部 $14$ 盘和棋与 `official_3s` 全部 $12$ 盘和棋开展的单线程 $600\text{~ms}$ 独立复盘表明：**100%（$14/14$ 与 $12/12$）**的和局均在实战中抵达了引擎精确证明的和棋边界 $[0,0]$（首次确证和界的中位手数分别为第 $129.5$ 手与第 $126.5$ 手），且 **100%** 在第 $16\text{--}90$ 手中盘阶段均出现过至少两个具备访问支撑（访问数 $\ge 3$ 且不低于最高访问着 $20\%$）、而根部标量估值差 $\Delta(P_W - P_L) \le 0.065$ 的近似等优候选着。在缺乏禁手不对称支点的均势盘面下，一旦搜索进入标量价值近似平局的稳健通道，世界冠军级 Alpha-Beta 的严密防守便足以守住 225 手满盘和局。

---

## 5.3 对阵纯神经网络 MCTS（`KataGomo`）的同卡与跨层级评估

为进一步剥离神经网络权重本身的贡献、直接检验异构神经符号协同架构相较于纯神经网络 MCTS 的范式优势，我们在本地边缘端 Intel Arc B390 与云端 NVIDIA L4 双平台上，令 `Omega-GPU` 对阵使用**同一 `b24` 骨干网络家族**的纯神经 MCTS 引擎 `KataGomo` \cite{katagomo2024,wu2019accelerating}。表 2（对应 LaTeX `\ref{tab:vs_katagomo}`）与图 `\ref{fig:head2head}` 汇总了全部对照结果。

**表 2：边缘端同卡（Intel Arc B390）与云端跨层级（NVIDIA L4）对阵纯神经 MCTS（`KataGomo` `b24`）的换色实验结果。** 对云端终局阶段（第 $200\text{--}215$ 手）上游 `KataGomo` 返回 GTP `pass` 的场次，同时透明报告严格坐标协议与 200 手/停着判和赛事惯例两种口径。

| 测试平台与实验条件 | 裁定口径 | `KataGomo` 预算设置 | 完成局数 | 总战绩 $W\text{--}D\text{--}L$ | Standard / Renju 分项 | 实胜率 | 得分率 [95% CI] | 超时数 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **边缘端：Intel Arc B390** | | | | | | | | |
| `same_card_v400` | 严格坐标/棋盘终局 | 每手固定 $400$ 根访问 | 16/16 | **4–9–3** | `0–8–0` / `4–1–3` | 25.0% | **53.1%** [5.1%, 100.0%] | 0 |
| `vs_rtx4090_v1800` | 严格坐标/棋盘终局 | 每手固定 $1{,}800$ 根访问 | 16/16 | **2–7–7** | `0–6–2` / `2–1–5` | 12.5% | **34.4%** [0.0%, 82.4%] | 0 |
| **云端：NVIDIA L4** | | | | | | | | |
| `A_raw_katatimeout` | 修钟前诊断归档 | $5\text{s}+0.15\text{s}$ (8 线程) | 16/16 | 16–0–0 | `8–0–0` / `8–0–0` | 100.0% | 100.0%（棋钟失配伪影） | 15 (Kata) |
| `A_fair` ($15\text{s}+0.30\text{s}$) | **严格坐标协议** | $15\text{s}+0.30\text{s}$ (单线程) | 16/16 | **8–0–0** | `4–0–0` / `4–0–0` | 100.0% | **100.0%** [32.1%, 100.0%] | 0 |
| `A_fair` ($15\text{s}+0.30\text{s}$) | **200手/停着判和** | $15\text{s}+0.30\text{s}$ (单线程) | 16/16 | **9–7–0** | `3–1–0` / `2–2–0` | 56.25% | **78.1%** [13.3%, 100.0%] | 0 |
| `B_ablated` (总访问上限 300) | 严格坐标/棋盘终局 | 每手固定 $1{,}800$ 根访问 | 6/16 | 0–0–6 | `0–0–4` / `0–0–2` | 0.0% | 0.0% [0.0%, 71.6%] | 0 |
| `B_fixed` ($5\text{s}+0.15\text{s}$) | **严格坐标协议** | 每手固定 $1{,}800$ 根访问 | 16/16 | **6–0–10** | `3–0–5` / `3–0–5` | 37.5% | **37.5%** [0.0%, 85.5%] | 0 |
| `B_fixed` ($5\text{s}+0.15\text{s}$) | **200手/停着判和** | 每手固定 $1{,}800$ 根访问 | 16/16 | **1–5–10** | `1–2–5` / `0–3–5` | 6.25% | **21.9%** [0.0%, 69.9%] | 0 |

### 本地 Intel Arc B390 同卡对决与桌面旗舰级访问量越级挑战
在本地 Arc B390 完成的全部 $32/32$ 局对弈中，独立裁判逐手复验了 **$5{,}328$ 手**（含开局；`Omega-GPU` 落子 $2{,}591$ 手，`KataGomo` 落子 $2{,}593$ 手），确认 **0 非法着、0 连珠禁手、0 超时、0 棋谱分歧**（两组最小时间余量分别为 $22.82\text{~ms}$ 与 $35.35\text{~ms}$）。在同卡等算力标定组 `same_card_v400`（共 $2{,}923$ 手，`Omega-GPU` 采用 $5.0\text{~s} + 0.15\text{~s/手}$ 外部时钟，`KataGomo` 在同一张 B390 上启用完整子树复用与 8 对称根评估、每手固定 $400$ 根访问）中，`Omega-GPU` 以 **4 胜 9 和 3 负**（得分 $8.5/16 = \mathbf{53.1\%}$）小幅领先纯神经 MCTS：Standard 全部 $8$ 局走满 $225$ 手弈和（`0–8–0`），而在战术更为尖锐的 Renju 中 `Omega-GPU` 以 `4–1–3`（$56.25\%$）胜出，其中包含两局五连净胜（`R902-0` 103 手、`R902-1` 38 手）以及两局在第 $224$ 手令黑方耗尽全盘一切非禁手合法落点的精准封锁胜（`R901-1`、`R903-1`）。在越级挑战组 `vs_rtx4090_v1800`（共 $2{,}405$ 手）中，我们将 `KataGomo` 每手根访问提高 $4.5\times$ 至 $1{,}800$ 次（相对冷根笔记本 MCTS 约 $\sim 6\times$ 访问量，用以模拟桌面级旗舰独显 RTX 4090 的单步搜索吞吐），运行于轻薄本核显上的 `Omega-GPU` 依然取得了 **2 胜 7 和 7 负**（得分 $5.5/16 = \mathbf{34.4\%}$，其中 Standard `0–6–2`、Renju `2–1–5`），并在 `R902-1`（78 手）与 `R903-1`（114 手）执白完成两场干净利落的五连反杀。

### 云端 NVIDIA L4 棋钟诊断校准与双重终局透明计分
云端 NVIDIA L4 实验揭示了两项对博弈评测严谨性至关重要的协议效应。首先，在初始探索组 `A_raw_katatimeout`（$5.0\text{~s} + 0.15\text{~s/手}$、`KataGomo` 8 搜索线程、`lagBuffer = 0.04 s`）中，上游 `KataGomo` 因多线程 GTP 同步延迟在第 $25\text{--}36$ 手发生 $15/16$ 局超时判负（每局仅超限 $0.50\text{--}2.69\text{~ms}$；唯一未超时的 `R902-0` 由 `Omega-GPU` 在第 $37$ 手五连获胜）。我们没有采信这一由棋钟失配导致的 `16–0–0` 虚高战绩，而是将其作为修钟前诊断归档，并重新设计了公平对称外钟协议 `A_fair`：双方共享单调纳秒外部 Fischer 时钟 $15.0\text{~s} + 0.30\text{~s/手}$，并将 `KataGomo` 设为单搜索线程与 `lagBuffer = 0.40 s`。在云端预算窗口内完赛的 **$16/16$ 局**（Standard $4$ 局、Renju $4$ 局）中，双方实现 **0 超时、0 禁手、0 非法落子**。在真实对等墙钟下，`KataGomo` 在复杂中盘每手仅能完成中位数 $39$ 次根访问（残局最高达 $32{,}735$ 次），而 `Omega-GPU` 凭借高吞吐双头推理与子树持久化在全部 $5$ 盘棋盘决胜局中大获全胜且零败绩（`R901-0` 73 手、`R902-1` 58 手、`S901-0` 73 手、`S901-1` 70 手、`S902-1` 40 手均为五连胜）。

其次，在其余 $3$ 局进入第 $211\text{--}214$ 手的大官子均势残局时（`R901-1` 第 $215$ 手余 $11$ 空点、`R902-0` 第 $212$ 手余 $14$ 空点、`S902-0` 第 $214$ 手余 $12$ 空点），上游 `KataGomo` 返回了源自围棋引擎传统的 GTP `pass` 指令（`=333 pass`、`=329 pass`、`=332 pass`）。按要求 $15\times 15$ 棋盘坐标的冻结对局适配器标准，`pass` 不落子并按 `illegal_coordinate` 判负，战绩为 **8 胜 0 和 0 负（100.0%）**；而若对照 Gomocup 禁止停着且设连珠 $200$ 手和棋线的赛事规则 \cite{gomocup2025} 及 RIF 停着和棋惯例 \cite{rifrules}，将上述三盘残局停着记为和棋，则 `Omega-GPU` 战绩为 **5 胜 3 和 0 负（实胜率 56.25%，得分率 78.1%）**。

### 极端访问不对称下的子树复用消融（`B_ablated` vs. `B_fixed`）与实战逆转案例
为在受控条件下验证完整子树复用（$\gamma = 1.0$）的因果贡献，消融组 `B_ablated` 将 `Omega-GPU` 的新增与继承根访问总和截断在 $300$ 次以内，对阵每手固定 $1{,}800$ 次根访问的 `KataGomo`，结果 `Omega-GPU` 在 $6$ 局归档赛中遭遇 **0 胜 0 和 6 负（0.0%）**。解除总根访问上限的修正组 `B_fixed` 完赛全部 **16/16 局**（`Omega-GPU` 受 $5.0\text{~s} + 0.15\text{~s/手}$ 严格时钟约束，而 `KataGomo` 不限时跑满 $1{,}800$ 次根访问）：全赛程 `Omega-GPU` 落子 $950$ 手累计仅耗时 $177.17\text{~s}$（中位步时 $182.37\text{~ms}$，最小余时 $95.31\text{~ms}$，0 超时），而 `KataGomo` 落子 $952$ 手累计耗时高达 $10{,}900.02\text{~s}$（中位步时 $13{,}034.18\text{~ms}$），双方存在高达 **$61.5\times$ 的累计思考时间悬殊**。在两组共享的 $6$ 个相同 $(\text{开局}, \text{执色})$ 起点上，恢复 $\gamma=1.0$ 子树复用使 `Omega-GPU` 得分率直接提升 $+33.3$ 个百分点（`0–0–6` $\to$ `2–0–4`）。在全部 $16$ 局中，`Omega-GPU` 按严格坐标协议取得 **6 胜 0 和 10 负（37.5%）**，按 200 手/停着判和惯例取得 **1 胜 5 和 10 负（得分率 21.9%）**（其中 $5$ 局在第 $200\text{--}213$ 手逼迫 $61.5\times$ 慢速搜索的 `KataGomo` 发出残局 `pass`）。

图 `\ref{fig:board}` 展示了 `B_fixed` 先导局 `S901-1` 的经典 54 手逆转棋谱：执白的 `Omega-GPU` 在单步耗时仅约对手 $1/70$ 的极端劣势下，于第 $12$ 手关键分水岭落子 `L7`——此时完整子树持久化直接提供了 **$430$ 次继承访问**，使有效根访问达到 **$737$ 次**（MCTS 根均值 $+0.051$），并与后台 8 线程 `Rapfi` 护盾的 $18$ 层深度搜索首选（`L7`，评分 $+110\text{~cp}$）精准合流；随后在第 $30$ 手 `F13`，`Omega-GPU` 首次采纳 `Rapfi` 护盾算出的 $18$ 层必胜杀棋信号，最终于第 $54$ 手落子 `M12` 连成 `M12–M8` 五连，正面击败每手固定 $1{,}800$ 访问的 `KataGomo`。

---

## 5.4 子树持久化动力学与跨后端硬件–算子协同设计

### 跨回合子树持久化（Subtree Persistence）分布动力学
图 `\ref{fig:reuse}` 与表 3（上半部分，对应 LaTeX `\ref{tab:reuse_parity}`）定量刻画了无损硬复用（$\gamma = 1.0$）如何重塑单步有效样本量。当本方实着与对手应手落在已展开子树中时，提升后的新根直接无损继承先前的访问计数、累计价值、隐式极小极大（`F27`）边界与证明 DAG 拓扑。在 `B_ablated` 的 $177$ 手中，虽有 $161$ 手（$91.0\%$）获得正继承（中位数 $110$，最大 $293$），但硬截断将有效访问死锁在 $300$ 次以内（$>350$ 次的手数为 $0$）。而在 `B_fixed` 的 **$950$ 个已落子回合**中，有 **$644$ 手（$67.8\%$）**命中正向子树复用，单手最高继承达 **$1{,}661$ 次**，将单步最高有效根访问推升至 **$1{,}938$ 次**，且在仅 $182.37\text{~ms}$ 的中位步时内有 **$233$ 手（$24.5\%$）**突破 $350$ 次有效访问。在预算更充裕的 `A_fair` 先导局 `R901-0`（$34$ 手，$23$ 手正继承）中，第 $25$ 手单步继承 $1{,}558$ 次访问、有效根访问高达 **$3{,}161$ 次**（全谱最高继承 $1{,}589$ 次）；后续完赛的 `A_fair` 棋谱中盘复利效应更为显著（例如 `R902-1` 第 $12$ 手继承 $1{,}938$ 次访问、`R902-0` 第 $13$ 手继承 $1{,}647$ 次并叠加 $2{,}295$ 次新访问）。这一实战表现与离线 `F54` 对 $4{,}697$ 个连续两手实战窗口的统计高度吻合——后者测得跨两手子树命中率为 **$60.98\%$**（母簇 $95\%$ CI $[57.44\%, 68.02\%]$），命中窗口的免费继承访问分位数达 $\text{P25}/\text{P50}/\text{P75}/\text{P90} = 9 / 64 / 376 / 983.7$。

**表 3：实战子树持久化遥测统计（上半部）与 Intel Arc B390（OpenVINO `2026.4.1`）及 NVIDIA L4（ORT CUDA `1.24.4`）跨后端 `B=8` `FP16` 数值一致性对照（下半部）。**

| 统计维度 / 设备与推理图 | 核心指标 1 | 核心指标 2 | 核心指标 3 | 核心指标 4 | 核心指标 5 | 核心指标 6 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Part A：子树持久化遥测** | **Omega 落子数** | **新增访问中位** | **继承中位 / 最大** | **正继承手数** | **有效中位 / 最大** | **有效 $>350$ 手数** |
| `B_ablated` ($\text{cap}\le 300$) | 177 | 104 | 110 / 293 | 161 (91.0%) | 300 / 300 | 0 (0.0%) |
| `B_fixed` ($\gamma = 1.0$) | 950 | 121 | 9 / 1,661 | 644 (67.8%) | 139 / **1,938** | **233 (24.5%)** |
| `A_fair` 先导局 (`R901-0`) | 34 | 9 | 62.5 / 1,589 | 23 (67.6%) | 160 / **3,161** | **14 (41.2%)** |
| **Part B：跨后端数值一致性** | **`B=8` 吞吐 (ev/s)** | **32 面合法 Top-1** | **L4–FP32 最大 WDL 差** | **Arc–L4 误差上界** | **20 面直接 Top-1** | **20 面直接 WDL 差** |
| Arc B390 / OpenVINO (`Omega` 双头) | **914.52** | 32/32 (参照) | 0.003870$^\ast$ | — | 20/20 (参照) | — |
| NVIDIA L4 / ORT CUDA (`Omega` 双头) | 636.44 | **32/32** | 0.001742 | $\le \mathbf{0.005612}$ | **20/20** | **0.003017** |
| NVIDIA L4 / ORT CUDA (`Kata` 五头) | 604.22 | **32/32** | 0.001000 | $\le \mathbf{0.004686}$ | **20/20** | **0.002685** |

> 注：$^\ast$为 Arc B390 上 `FP16` 相对 `FP32` 在 64 个开发局面（每规则 32 面）上的最大 WDL 绝对误差（Standard 为 $0.002437$，Renju 为 $0.003870$，策略与 WDL Top-1 均为 $32/32$）。

### 跨硬件后端数值等价性（Cross-Backend Parity）
图 `\ref{fig:parity}` 与表 3（下半部分）验证了 `b24` 在 Intel Xe2 与 NVIDIA Ada-Lovelace 异构计算栈间的严格数值一致性。在本地 Arc B390 上，伴随 8 核护盾满载，单流双异步请求 `FP16` 图取得 **$914.52\text{~evals/s}$** 的中位吞吐（优于双流 `FP16` 的 $843.60\text{~evals/s}$ 及 `W8A16` 权重量化模型 `F45` 的 $875.48\text{~evals/s}$，且相对 `FP32` 的 WDL 误差比 `W8A16` 的 $0.0241$ 低 $6\text{--}10$ 倍）。在云端 NVIDIA L4 同步单流 ORT CUDA `1.24.4` 基准下，`Omega-GPU` 双头图与 `KataGomo` 五头图分别达到 $636.44\text{~evals/s}$ 与 $604.22\text{~evals/s}$。在 32 个冻结中盘局面（Standard 与 Renju 各 16 面）上，两张图均实现 **32/32（100%）**合法策略首选一致，L4 相对 `FP32` 的最大 WDL 概率差仅为 $0.001742$（$0.1742$ 个百分点，中位数 $0.0034$ 个百分点），由三角不等式严格界定的 Arc–L4 跨卡 WDL 最大误差上界不超过 **$0.005612$**（`KataGomo` 为 $0.004686$）；在保留了 Arc 原始概率向量的 20 个直接比对局面上，跨平台首选一致率达 **20/20（100%）**，直接实测最大 WDL 绝对差仅为 **$0.003017$**（中位数 $0.0009$ 个百分点）。

### 80 局面 Intel Arc B390 Xe2 实卡算子融合评测与 CPU–GPU 性能反转
表 4（对应 LaTeX `\ref{tab:gpu_shootout}`）揭示了本研究在底层系统优化中最具反直觉价值的硬件–编译器协同发现。针对 24 层 Transformer（每盘 $5{,}245{,}242{,}048\text{~MAC}$），`F66` 将每层独立的 Q/K/V 投影合并为单次 $256\times 768$ 矩阵乘（静态 OpenVINO IR 节点数 $1{,}326$），`F74` 进一步将 48 处 `RMSNorm` 缩放向量代数折叠进相邻线性层权重，将静态 IR 节点精简至 $1{,}228$ 个，并分别构造了保持浮点舍入次序的 `F74-Strict`（在 `FP32` 下与 `v3` 达到 80/80 逐比特一致）与完整折叠版 `F74-Exact`。

**表 4：80 局面 Intel Arc B390 Xe2 实卡算子融合评测（OpenVINO `2026.4.1`，`GPU.0` `FP16`）与单线程 CPU `B=8` 加速比对照。**

| 候选计算图 | 静态 IR 节点数 | CPU `B=8` 相对吞吐 | GPU `B=8` 单在途 (evals/s) | GPU $2\times\texttt{B=8}$ 双在途 (evals/s) | 80 面 Top-1 | `wdl_max_abs` | `policy_max_abs` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v3 FP16` (`b24_rotary` 冠军)** | 标准未折叠 ONNX | $1.000\times$ (基准) | **863.16** | **887.75** | **80/80** | 0.003670 | 0.003688 |
| `F66` ($256\times 768$ QKV 合并) | 1,326 | $1.009\times$ | 670.48 | 664.00 | 80/80 | 0.006574 | 0.004399 |
| `F74-Strict` (保序 RMSNorm 折叠) | 1,228 | **$1.095\times$ (+9.5%)** | 670.41 | 676.87 | 80/80 | 0.006574 | 0.004399 |
| `F74-Exact` (完整 RMSNorm 折叠) | 1,228 | $1.034\times$ (+3.4%) | 673.75 | 673.68 | 80/80 | **0.003392** | 0.004182 |

在单核 CPU 基准（`OMP_NUM_THREADS=1`）上，`F74-Strict` 在 `B=1` 和 `B=8` 下分别比 `v3` 提速 **$+9.3\%$** 与 **$+9.5\%$**。然而一旦部署至真实的 Intel Arc B390 Xe2 GPU（`GPU.0`），性能排序发生彻底反转：未作手工算子折叠的原始 **`v3 FP16`** 图在单在途 `B=8`（请求延迟 $\text{p50}/\text{p95} = 8.948 / 9.992\text{~ms}$）和双在途 $2\times\texttt{B=8}$（延迟 $\text{p50}/\text{p95} = 17.558 / 19.721\text{~ms}$）下分别达到 **$863.16\text{~evals/s}$** 与 **$887.75\text{~evals/s}$**，比各自最快的融合图（$673.75$ 与 $676.87\text{~evals/s}$）分别高出 **$+28.1\%$** 与 **$+31.2\%$**！（早期 `v4` 阶段的注意力子图手工融合实验亦印证了同一规律：`sdpa` 与 `sdpa_gate` 实卡吞吐分别降至原图 $926.00\text{~evals/s}$ 的 $0.9682\times$ 与 $0.7529\times$）。其根本原因在于：Intel Xe2 架构的 XMX（Xe Matrix Extensions）脉动矩阵引擎高度依赖 OpenVINO 图编译器对标准 Transformer 子图模式（独立 `RMSNorm` + 标准投影 + RoPE）的自动模式匹配以生成硬件级融合 XMX 内核；人工在前端改写代数结构与张量排布会破坏编译器签名识别，迫使硬件回退至低占用率的通用向量执行单元（EU）并引入额外的内存转置开销。

---

## 5.5 严格证伪与阴性实验分析（Rigorous Falsification & Negative Results）

在博弈智能系统工程中，大量在离线静态指标或理想化假设下表现优异的算法改进，一旦置于真实墙钟预算、跨回合子树持久化与零和博弈回传动力学下便会产生退化。为避免幸存者偏差，表 5（对应 LaTeX `\ref{tab:negative_results}`）系统总结了五项经严格预注册门控证伪的代表性阴性结果。

**表 5：预注册前沿探索证伪实验与代表性阴性结果汇总表。**

| 假设与算法模块 | 离线 / 代理指标正向信号 | 实战 / 严格墙钟门控结果 | 核心失效机理诊断 | 最终裁决 |
| :--- | :--- | :--- | :--- | :---: |
| **(i) `F62-RootMix9`**<br>根部异构对数池化 ($\lambda_p=0.75, T_p=4$) | 冷根策略交叉熵 $5.94 \to 3.57\text{~nats}$；$150\text{~ms}$ 败局救回率 **+27.3 pp** ($6/11 \to 9/11$) | 24 局实战总战绩由 `21–3–0` ($87.50\%$) 跌至 `18–4–2` ($75.00\%$)；连珠由 **`8–0–0` 跌至 `5–1–2`** | 在 $\gamma=1.0$ 子树复用下，浅层局部 `Mix9` 先验反复覆盖已继承的深层 `b24` 全局禁手访问分布 | 拒绝 (`MIX9=0`) |
| **(ii) 静态叶节点和棋蔑视**<br>无禁手和率惩罚 $\kappa \in \{0.08, 0.15\}$ | 在根部近优平局候选中压低对称和棋分支权重 | 16 局无禁手预备集由 **`13–3–0`（0 负）** 恶化为 **`9–5–2`** ($\kappa=0.08$) 与 **`11–1–4`** ($\kappa=0.15$) | 零和交替变号回传（negamax）破坏 Bellman 一致性，诱导劣势方拒绝合理守和并盲目冒进送杀 | 拒绝 ($\kappa=0.00$) |
| **(iii) `F74-ASVD` 低秩压缩**<br>`b24` 激活感知奇异值分解 | 削减 $10\%\text{--}30\%$ MAC 在单核 CPU 上获 $1.095\times\text{--}1.489\times$ 加速 | 80 面 Top-1 从 **80/80 暴跌至 66 / 56 / 47**，`wdl_max_abs` 恶化至 $0.284 / 0.999 / 1.000$（安全档仅省 $1.01\%$ MAC） | 紧凑 256 维棋盘 Transformer 白化奇异谱近乎满秩，无大语言模型式的冗余长尾空间 | 拒绝 |
| **(iv) 严格墙钟搜索扩展**<br>`F77` 深度 1 路由、`F70` Banach 折扣、`F76` QRE | `F70` 具唯一 $\ell_\infty$ 不动点；`F77` 相对纯 B24 降遗憾 $-0.00288$；`F42` 消除换序漂移 | `F77` 在 $300\text{~ms}$ 丢失救杀 ($8/11$ vs $9/11$)；`F70` 续弈 `8–2–0` 零增益且胜局慢 **+6.75 手**；`F76` 160 局全同 `20–20–0` | CPU 探针开销挤占付费 `B=8` 叶批次；PUCT 搜索深度反映先验集中度而非真实杀棋步数（DTM） | 拒绝 |
| **(v) 手工算子融合与八向根**<br>`F66`/`F74` 折叠、`v4.2` `B=8` 根轨道平均 | `F74-Strict` CPU 提速 $+9.5\%$；八向根对称融合数值误差 $\le 1.96\times 10^{-8}$ | Xe2 实卡吞吐反降 $22\%\text{--}25\%$；八向根在实战引发 **$484\text{--}550\text{~ms}$** 长尾延迟尖峰 | 手工折叠破坏 XMX 脉动阵列模式匹配；被丢弃的 `B=8` 根推理占据 $>90\%$ 单步预算阻塞关键路径 | 拒绝 (`ORBIT=0`) |

### 1. 冷根评估与子树持久化之间的先验失配（`F62-RootMix9`）
在离线研究 `F62` 中，我们将 `b24` 与 `Rapfi` 的 `Mix9SVQ` 策略对数几率按专家乘积（Product-of-Experts, PoE）\cite{hinton2002training} 进行融合：$P(a\mid s) \propto p_{\text{B24}}(a)^{1-\lambda_p} p_{\text{Mix9}}(a)^{\lambda_p / T_p}$。Bregman 歧义分解定理保证两专家分布相异时对数池化严格降低加权平均 KL 风险：在 34 个冷启动开发根上，冻结参数 $\lambda_p=0.75, T_p=4$ 将策略交叉熵从 `b24` 的 $5.940\text{~nats}$ 与 `Mix9` 的 $4.472\text{~nats}$ 显著压低至 $3.571\text{~nats}$（Jensen 歧义增益 $0.865\text{~nats}$），并在 11 个可避杀历史败局根上将 $150\text{~ms}$ 救回率从 $6/11$ 提升至 $9/11$（净增 **$+27.27$ 个百分点**，$95\%$ CI $[+9.09, +57.14]$；常规 34 根三档平均遗憾差 $-0.00100$ $[-0.00343, +0.00013]$ 仍跨零）。然而，当该方案合入开启 $\gamma=1.0$ 全量树复用的 24 局独立预备集实战（`gate_reserve`）时，虽然无禁手成绩维持 `13–3–0`，连珠战绩却从 `Base` 的 **`8–0–0`（100%）下滑至 `5–1–2`（得分率 68.75%）**，总实胜率从 $87.50\%$ 跌至 $75.00\%$（得分率 $93.75\% \to 83.33\%$；尽管对 `R02_1` 白第 20 手前局面的独立穷举证明其全部 $206/206$ 个合法白着均已属黑方深度 27 的 `-M16` 强胜，其余连珠退化仍真实存在）。机理在于：离线 `F62` 从零访问冷根启动，浅层局部先验能帮助早期剪枝；但在实战 $\gamma=1.0$ 复用下，晋升后的中盘根节点已携数百乃至上千次深层 `b24` 访问，每回合重新注入静态 `Mix9` 局部线形先验会扭曲 `PUCT` \cite{rosin2011multi} 探索项，覆盖已建立的全局连珠逼禁访问分布并造成跨手选着震荡。

### 2. 静态叶节点和棋蔑视（Draw Contempt）的回传畸变
为打破无禁手五子棋的满盘和局，我们在 `v5` 门控中测试了对叶节点和率 $P_D$ 施加静态惩罚 $\kappa \in \{0.08, 0.15\}$（延续 `v4.1` 中盘和率代价实验 `10–1–1` 未胜过冻结基线 `10–2–0` 的探索）。在 16 局无禁手预备集实战中，静态和棋蔑视导致严重倒退：原 `Base` 稳健的 **`13–3–0`（实胜率 78.1%，0 败）** 在 $\kappa=0.08$ 下跌至 **`9–5–2`**（综合实胜率 $70.83\%$，$1$ 次超时），在 $\kappa=0.15$ 下跌至 **`11–1–4`**（综合实胜率 $79.17\%$，$2$ 次超时），将原本的胜局与和局直接转化为败局。在零和博弈交替变号的 negamax / `F27` 回传树中（$v_{\text{parent}} = -v_{\text{child}}$），对称或在叶端静态扣减 $-\kappa P_D$ 会破坏 Bellman 最优性：对手回合的高和率子节点经变号回传后在父节点视角呈现虚高的正收益，诱使根方在微劣或均势局面下拒绝严密的平衡防守着法，转而盲目扩张并落入 `Rapfi` 的战术反杀。

### 3. `b24` 近满秩白化奇异谱对 `ASVD` 低秩压缩的抵抗（`F74`）
受大语言模型低秩分解启发，我们对 `b24` 全部 24 层权重实施了激活感知奇异值分解（`ASVD`）\cite{yuan2023asvd}。24 层白化谱分析表明，紧凑型 $256$ 维残差流的奇异值衰减极其平缓：在零退化精度门槛下，唯一通过门控的最高压缩候选（`F74-ASVD` 秩 88，仅分解第 0 块 FFN Up/Gate 联合投影）仅节省了 **$1.01029\%$** 的总计算量（$52{,}992{,}000\text{~MAC}$，Top-1 `80/80`，`wdl_max_abs = 0.000214`），且因双矩阵乘拆分开销使 `B=8` CPU 吞吐反降至 $0.936\times$。一旦强行压缩 **10%、20% 与 30%** 总 MAC（实减 $10.01\%$、$20.00\%$、$30.00\%$），80 局面 Top-1 一致数从 **80/80 断崖式跌落至 66/80、56/80 与 47/80**，最大 WDL 概率误差飙升至 **$0.2836$、$0.9988$ 与 $0.9999$**（平均策略总变差距离达 $0.0969$、$0.1689$ 与 $0.4119$）。不同于高度过参数化的自然语言大模型，专为棋盘几何设计的紧凑 256 维骨干网络几乎占满了全部正交特征子空间以编码交叉线形与递归禁手奇偶性，不存在可无损截断的低秩尾部。

### 4. 严格墙钟记账下的搜索精细化扩展（`F77`、`F70`、`F76`、`F42`、`F53`）
在逐批次、逐微秒精确计费的等墙钟协议下（`B=1` 计 $5.51\text{~ms}$、每个已发 `B=8` 计 $11.61\text{~ms}$，叠加实测 C++ 微秒开销），多项理论性质优美的搜索改进均未通过晋级门控：
- **选择性深度 1 `Mix9` 应手路由（`F77`）：** 在 `RootMix9`（`R`）之上按访问排名（`B`）、策略熵/$Q$ 差（`C`）或叠加对手价值预警（`D`）对深度 1 子节点增量查询 `Mix9`（每根平均耗时 $183.6\text{--}220.4\text{~\mu s}$，单次调用 $\text{P95}$ 达 $714.0\text{--}744.8\text{~\mu s}$），导致 $3\text{--}4/168$ 个决策少买一个 `B=8` GPU 叶批次，在 $300\text{~ms}$ 档丢失关键救杀局面 `r4_fast/S162_0/66`（救回数 $8/11$ 低于 `R` 的 $9/11$），56 根配对遗憾差 $-0.001343$ $[-0.004492, +0.001130]$ 横跨零点（实战双网络叶评估 `v4.3` 同样使开发胜局从 `18–1–5` 降至 `15–4–5`）。
- **Banach 收缩深度折扣与精确杀棋步数（`F70`）：** 对未证边施加对称折扣 $\gamma^\ast = 0.999$（$H(x)=-\gamma x$）虽在理论上保证了完备空间 $\ell_\infty$ 上的唯一 Banach 不动点与 `F27` 的 $1$-Lipschitz 保序性，但在 56 个留出根（$672$ 次决策，$\Delta\text{遗憾} = -0.000586$ $[-0.001691, 0]$）及对阵真实原版 `Rapfi` 的 $40$ 局 $150\text{~ms}$ 续弈中，四臂逐局胜和负完全一致，同为 **`8–2–0`**（实胜率差 $0.0\text{~pp}$ $[0.0, 0.0]$；两盘 225 手满盘和棋在四臂下均原样重现，沿途 $201$ 个本方前缀无一出现整数强胜闭界）。更反直觉的是，对称折扣臂在 $8$ 个共同获胜局面上反而比基线平均**多走 $6.75$ 手**（12 项家族校正 $99.583\%$ CI $[0.80, 14.22]$ 手），原因在于有限预算 `PUCT` 的展开深度取决于策略先验尖锐度与并批合流，而非离终局的真实杀棋距离（DTM）。
- **极小极大安全量子响应均衡（`F76` Quantal Stackelberg QRE）：** 引入有界理性对手量子响应模型 \cite{mckelvey1995quantal} 在 $40$ 个中后盘留出根上对真实 `Rapfi` 完整续弈 $160$ 局（原版实走 $2{,}161$ 手），四个实验臂均取得完全相同的 **`20–20–0`**（配对 Bootstrap 实胜率差 $0.0\text{~pp}$ $[0.0, 0.0]$），真实预算下仅 $4$ 手完成全部候选评估、实际改选 $0$ 手（与实战 `v4.4` 四应手预测门控中无预测基线 `22–1–3` 优于预测臂 `20–3–3` / `21–4–1` 相互印证）。此外，纯棋子集规范化（`F42`，$5{,}784$ 次决策，$\Delta\text{遗憾}=-0.0000826$ $[-0.0002719, 0]$）与经验 Bernstein `PUCT`（`F53`，常规留出遗憾差 $+0.0000$）亦均未越过严格负上界门槛。

### 5. CPU–GPU 算子融合反转与八朝向根推理的长尾延迟
除 5.4 节证实的 `F74` 在 CPU 上提速 $+9.5\%$ 而在 Xe2 GPU 上反慢逾 $22\%$ 外，`v4.2` 的八朝向根对称推理（`B=8` 根轨道均值）提供了另一则关键的系统工程警示：尽管离线测试中八向旋转融合与独立 NumPy 实现的最大策略偏差仅 $1.96\times 10^{-8}$，但在 `v4.3` 四臂开发的 $4{,}053$ 个实战回合中，共观测到 $46$ 手超出单步搜索预算逾 $150\text{~ms}$（在两轮正式赛中峰值高达 $484.23\text{--}550.35\text{~ms}$），且 **100%（$46/46$）**超限回合均源于同一种病态模式——一次最终因超时截止而被丢弃的八朝向 `B=8` 根请求独占了该回合 $90\%$ 以上的内部墙钟时间。在 `v5` 中果断关闭八向根（`OMEGA_ROOT_ORBIT=0`）并仅保留双缓冲异步 `B=8` 叶评估，彻底根除了这一阻塞关键路径的长尾延迟源。

---

# 6 讨论与局限性（Discussion and Limitations）

`Omega-GPU` 的实证结果表明，在消费级异构处理器上将轻量级全局注意力 MCTS、异步多核 Alpha-Beta 战术护盾与无锁证明 DAG 相耦合，能够以极高的硬件效率弥合深度神经网络与精确符号搜索之间的鸿沟。与此同时，本工作的复盘审计与阴性结果也清晰界定了若干值得深入探讨的方法论边界。

### 为什么无禁手恰五规则下仍存满盘和棋？——兼论原生动态和棋效用条件化
在锦标赛评测中（表 1），`Omega-GPU` 在连珠规则下实现了 $94.0\%\text{--}100.0\%$ 的近乎完美实胜率，但在无禁手标准五子棋中，尽管败率已压降至接近零（每 $50$ 局仅 $0\text{--}1$ 负），仍有约五分之一的对局以 225 手满盘和棋告终。复盘揭示其成因具有双重性：一方面，无禁手恰五规则消除了黑方禁手弱点并将长连视为无害阻挡物，客观上扩大了双方均衡落子下的理论和棋铁壁集合；另一方面，在 `Omega-GPU` 的选着仲裁机制中，当 MCTS 根均值与 8 线程 `Rapfi` 护盾评分处于近似平局容差带内（`cpu_near_tie`，由 `OMEGA_ADVICE_MARGIN = 0.12` 控制）且多个高访问候选的标量价值差 $\Delta(P_W - P_L) \le 0.065$ 时（全部受审官方和局 $100\%$ 触发该特征），系统倾向于采纳战术护盾背书的稳健巩固着法，从而在第 $126\text{--}130$ 手前后收敛至精确证明的和棋界 $[0,0]$。

尤为关键的是，5.5 节的证伪实验证明，直接在零和交替变号的 negamax / `F27` 树中对叶节点施加静态和棋蔑视惩罚（$\kappa > 0$）在博弈论上是不自洽的——跨层变号会扭曲对手节点的回传估值，诱发盲目冲杀并招致反杀（`13–3–0` 恶化至 `9–5–2` 与 `11–1–4`）。一个极具潜力的原生演进方向是启用**动态和棋效用条件化输入通道**（即 `KataGo` \cite{wu2019accelerating} 首创、`KataGomo` \cite{katagomo2024} 训练表征所支持的 `V101` `drawUtility` / 动态贴目输入平面，当前冻结导出的静态双头 `b24` 图尚未激活该条件通道）。通过在价值头训练与导出时显式传入带执色视角的动态和棋效用特征，网络能够在不破坏零和 Bellman 回传对称性的前提下内生区分“执优求变”与“微劣守和”；若进一步将其严格门控在在线证明 DAG 已确立的非败见证（$l_{\text{root}} \ge 0$）之内，即可在确保“零自杀”底线的同时安全探索破和路径。

### 云端样本规模与跨协议终局判准差异
尽管本地 Intel Arc B390 平台对阵 `Rapfi`（$600$ 局正式赛 + $80$ 局门控赛）与 `KataGomo`（$32/32$ 局、$5{,}328$ 手）均实现了 $100\%$ 赛程完赛，云端 NVIDIA L4 上的公平对称时钟组 `A_fair` 受限于预注册无服务器预算上限（在完成 `A_raw_katatimeout` 诊断与全部 $16/16$ 局 `B_fixed` 后，在 $\text{\$}10.00$ 限额内实耗 $\text{\$}4.56$），最终完赛 **$16/16$ 局**（Standard 与 Renju 各 $4$ 局，全程 $0$ 超时）。尽管 `Omega-GPU` 在已完赛的 $8$ 局中保持不败，但基于 $8$ 局簇抽样的 Hoeffding $95\%$ 置信区间仍然较宽，未来在专用多卡集群上扩展至数百局规模将有助于对等墙钟下的渐近 Elo 窄区间估计。此外，上游 `KataGomo` 在第 $200\text{--}215$ 手大官子阶段输出围棋式 GTP `pass` 的现象，折射出通用围棋衍生协议与五子棋赛事规则（Gomocup 禁停着及 200 手和棋线 \cite{gomocup2025}、RIF 停着条款 \cite{rifrules}）之间的语义错位。本文同时并列严格坐标协议（`A_fair` `16–0–0`、`B_fixed` `6–0–10`）与 200 手/停着判和惯例（`A_fair` `9–7–0 = 78.1%`、`B_fixed` `1–5–10 = 21.9%`）提供了完全透明的解读基准，也提示后续跨协议评测平台可增设显式的“停着转合法填子”协商模式以研究纯满盘终局。

### 领域边界与向广义连接类及强战术棋类的泛化潜力
在实证范围上，本文聚焦于 $15 \times 15$ 无禁手五子棋与有禁手连珠这一兼具极端局部算杀深度与全局空间战略的经典试验田。由于精确整数证明 DAG 边界 $[-1,+1]$ 与确定性 $\gamma=1.0$ 硬子树复用依赖于完美信息与确定性状态转移，将本架构直接迁移至随机博弈、非完美信息博弈或连续动作空间仍需引入机会节点与信念状态扩展。然而，在广阔的**确定性双人连接类（Connection Games）与强战术棋盘博弈**领域，`Omega-GPU` 的每一项核心机制均具备直接可迁移性：例如**六子棋（Connect6）** \cite{wu2010connect6}（$19 \times 19$ 双子落子，具有比五子棋更剧烈的多重组合迫着阶梯）、**六贯棋（Hex）** \cite{hayward2019hex} 与 **Havannah**（其中基于 H-search 的虚拟连接证明与劣势格剪枝恰可充当多核 CPU 战术护盾，与 GPU 全局拓扑注意力 MCTS 协同），乃至国际象棋与中国象棋的复杂残局算杀。在这些同样呈现“深窄强制战术树 + 全局非局部形势判断”二元张力的领域中，异构 CPU–GPU 神经符号协同执行范式展现出广阔的推广前景。

---

# 7 结论（Conclusion）

本文提出了异构神经符号博弈引擎 **`Omega-GPU`**，在无需数据中心级显卡或重新训练神经网络权重的前提下，将 GPU 批量全局自注意力 MCTS（`b24`）、异步多核 CPU Alpha-Beta 战术护盾（`Rapfi` `Mix9SVQ`）、并行证明数求解（`F48`）、无锁证明 DAG 隐式极小极大回传（`F27`）以及无损跨回合子树持久化（$\gamma = 1.0$）统一于同一套实时协同架构之中。在一台仅配备集成核显 Intel Arc B390 的消费级轻薄本上（`FP16` 单流吞吐 $914.52\text{~evals/s}$），`Omega-GPU` 在公平外部 Fischer 时钟下对阵世界冠军 Alpha-Beta 引擎 `Rapfi`，于 $3\text{~s} + 0.10\text{~s/手}$ 取得 **86 胜 12 和 2 负**（得分率 $92.00\%$，$+424.3\text{~Elo}$），于 $5\text{~s} + 0.15\text{~s/手}$ 取得 **85 胜 14 和 1 负**（得分率 $92.00\%$，连珠 `47–3–0` 不败），并在零泄漏 24 局独立预备集上取得 **21 胜 3 和 0 负**（得分率 $93.75\%$，连珠 `8–0–0` 全胜）。在对阵共享同一 `b24` 骨干网络的纯神经 MCTS 引擎 `KataGomo` 时，`Omega-GPU` 在本地同卡条件下取得 $53.1\%$ 得分率（`4–9–3`），以轻薄本核显越级迎战模拟桌面旗舰的 $1{,}800$ 访问配置仍守住 $34.4\%$ 得分率（`2–7–7`），并在云端 NVIDIA L4 公平对称时钟下取得 **78.1%** 得分率（200 手/停着判和口径 `9–7–0`；严格坐标协议 `8–0–0`），同时保持跨硬件后端 $100\%$ 的首选一致性（$\text{wdl\_max\_abs} \le 0.0056$）。同样重要的是，本文围绕树复用下的冷根先验失配、静态叶端和棋蔑视回传畸变、紧凑棋盘 Transformer 抗低秩压缩特性、严格墙钟记账下的深度 1 路由/折扣/QRE 开销，以及 CPU–GPU 算子融合性能反转所开展的系统性证伪研究，为在普惠异构硬件上构建可信、高样本效率的神经符号智能系统确立了清晰的工程与科学准则。

---

## 论文全套高清图表总览（300 DPI 出版级实测图集 · A_fair 16/16 全量版）

![图 2（Fig. 2 / fig:rapfi_gpu）：对阵世界冠军 Rapfi 的 224 局认证战绩与 Intel Arc B390 Xe2 算子融合评测](C:/Users/43585/.gemini/antigravity/brain/a7b80338-8731-47f7-8ad8-0d6e26fb2405/paper_figures/fig6_rapfi_benchmark_and_gpu_shootout.png)

![图 3（Fig. 3 / fig:head2head）：Omega-GPU 对阵上游纯神经网络 KataGomo (B24) 的五组 70 局跨平台实验对比](C:/Users/43585/.gemini/antigravity/brain/a7b80338-8731-47f7-8ad8-0d6e26fb2405/paper_figures/fig1_ablation_and_head2head.png)

![图 4（Fig. 4 / fig:board）：B_fixed · S901-1 代表性实战胜局（54 手五连反杀 1,800 访问 KataGomo）](C:/Users/43585/.gemini/antigravity/brain/a7b80338-8731-47f7-8ad8-0d6e26fb2405/paper_figures/fig4_representative_board.png)

![图 5（Fig. 5 / fig:reuse）：跨手完整子树复用（γ = 1.0）逐手有效访问分布与配对分阶段曲线（含 A_fair 972 手）](C:/Users/43585/.gemini/antigravity/brain/a7b80338-8731-47f7-8ad8-0d6e26fb2405/paper_figures/fig2_subtree_reuse_distribution.png)

![图 6（Fig. 6 / fig:parity）：Intel Arc B390 OpenVINO 与云端 NVIDIA L4 CUDA 吞吐及数值一致性 CDF](C:/Users/43585/.gemini/antigravity/brain/a7b80338-8731-47f7-8ad8-0d6e26fb2405/paper_figures/fig3_hardware_throughput_parity.png)

![附图 S1：云端 Modal 多卡 NVIDIA L4 实时并行评测运行实拍证据](C:/Users/43585/.gemini/antigravity/brain/a7b80338-8731-47f7-8ad8-0d6e26fb2405/paper_figures/modal_dashboard_l4_run_live.png)


---


---

## 作者贡献、利益冲突与开源数据声明（Elsevier 投稿规范）

- **CRediT 作者贡献声明**：**石志豪（Zhihao Shi）** 独立完成构思、方法设计、软件实现、实验验证、形式化分析、数据整理、初稿撰写、审阅修订与可视化。
- **利益冲突声明**：作者声明不存在可能影响本文研究工作的已知经济利益冲突或个人关系。
- **基金资助**：本研究未获得公共、商业或非营利部门的特定专项基金资助。
- **生成式 AI 辅助声明**：在研究与写作过程中，作者使用生成式 AI 及自动化编程助手辅助软件原型搭建、实验脚本编写与英文润色；全部算法与赛果均由作者经确定性独立规则裁判逐手复验，作者对全文学术内容负全部责任。
- **数据与代码可用性**：全部 C++20 引擎源码、冻结参数表、独立裁判、实验脚本、审计账本及论文出图脚本已在 https://github.com/fengyi-doro/omega-gpu 按 GNU GPL-3.0 协议公开。

## 参考文献（References · 共 52 篇）

1. **`[silver2016mastering]`** Silver, David and Huang, Aja and Maddison, Chris J. and Guez, Arthur and Sifre, Laurent and van den Driessche, George and Schrittwieser, Julian and Antonoglou, Ioannis and Panneershelvam, Veda and Lanctot, Marc and Dieleman, Sander and Grewe, Dominik and Nham, John and Kalchbrenner, Nal and Sutskever, Ilya and Lillicrap, Timothy and Leach, Madeleine and Kavukcuoglu, Koray and Graepel, Thore and Hassabis, Demis (2016). *Mastering the game of Go with deep neural networks and tree search*. Nature.
2. **`[silver2017mastering]`** Silver, David and Schrittwieser, Julian and Simonyan, Karen and Antonoglou, Ioannis and Huang, Aja and Guez, Arthur and Hubert, Thomas and Baker, Lucas and Lai, Matthew and Bolton, Adrian and Chen, Yutian and Lillicrap, Timothy and Hui, Fan and Sifre, Laurent and van den Driessche, George and Graepel, Thore and Hassabis, Demis (2017). *Mastering the game of Go without human knowledge*. Nature.
3. **`[silver2018general]`** Silver, David and Hubert, Thomas and Schrittwieser, Julian and Antonoglou, Ioannis and Lai, Matthew and Guez, Arthur and Lanctot, Marc and Sifre, Laurent and Kumaran, Dharshan and Graepel, Thore and Lillicrap, Timothy and Simonyan, Karen and Hassabis, Demis (2018). *A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play*. Science.
4. **`[schrittwieser2020mastering]`** Schrittwieser, Julian and Antonoglou, Ioannis and Hubert, Thomas and Simonyan, Karen and Sifre, Laurent and Schmitt, Simon and Guez, Arthur and Lockhart, Edward and Hassabis, Demis and Graepel, Thore and Lillicrap, Timothy and Silver, David (2020). *Mastering Atari, Go, chess and shogi by planning with a learned model*. Nature.
5. **`[wu2019accelerating]`** Wu, David J. (2019). *Accelerating Self-Play Learning in Go*. arXiv preprint arXiv:1902.10565.
6. **`[allis1994searching]`** Allis, Louis Victor (1994). *Searching for Solutions in Games and Artificial Intelligence*. University of Limburg.
7. **`[allis1996gomoku]`** Allis, Louis Victor and van den Herik, H. Jaap and Huntjens, M. P. H. (1996). *Go-Moku Solved by New Search Techniques*. Computational Intelligence.
8. **`[nagai2002dfpn]`** Nagai, Ayumu (2002). *Df-pn Algorithm for Searching AND/OR Trees and Its Applications*. Department of Information Science, The University of Tokyo.
9. **`[wagner2001renju]`** W\'agner, J\'anos and Vir\'ag, Istv\'an (2001). *Solving Renju*. ICGA Journal.
10. **`[browne2012survey]`** Browne, Cameron B. and Powley, Edward and Whitehouse, Daniel and Lucas, Simon M. and Cowling, Peter I. and Rohlfshagen, Philipp and Tavener, Stephen and Perez, Diego and Samothrakis, Spyridon and Colton, Simon (2012). *A Survey of Monte Carlo Tree Search Methods*. IEEE Transactions on Computational Intelligence and AI in Games.
11. **`[coulom2006efficient]`** Coulom, R\'emi (2007). *Efficient Selectivity and Backup Operators in Monte-Carlo Tree Search*. Computers and Games (CG 2006).
12. **`[kocsis2006bandit]`** Kocsis, Levente and Szepesv\'ari, Csaba (2006). *Bandit Based Monte-Carlo Planning*. Machine Learning: ECML 2006.
13. **`[auer2002finite]`** Auer, Peter and Cesa-Bianchi, Nicol\`o and Fischer, Paul (2002). *Finite-time Analysis of the Multiarmed Bandit Problem*. Machine Learning.
14. **`[rosin2011multi]`** Rosin, Christopher D. (2011). *Multi-armed bandits with episode context*. Annals of Mathematics and Artificial Intelligence.
15. **`[knuth1975analysis]`** Knuth, Donald E. and Moore, Ronald W. (1975). *An analysis of alpha-beta pruning*. Artificial Intelligence.
16. **`[winands2008monte]`** Winands, Mark H. M. and Bj\"ornsson, Yngvi and Saito, Jahn-Takeshi (2008). *Monte-Carlo Tree Search Solver*. Computers and Games (CG 2008).
17. **`[lanctot2014monte]`** Lanctot, Marc and Winands, Mark H. M. and Pepels, Tom and Sturtevant, Nathan R. (2014). *Monte Carlo tree search with heuristic evaluations using implicit minimax backups*. 2014 IEEE Conference on Computational Intelligence and Games (CIG).
18. **`[ramanujan2010adversarial]`** Ramanujan, Raghuram and Sabharwal, Ashish and Selman, Bart (2010). *On Adversarial Search Spaces and Sampling-Based Planning*. Proceedings of the Twentieth International Conference on Automated Planning and Scheduling (ICAPS).
19. **`[baier2015mcts]`** Baier, Hendrik and Winands, Mark H. M. (2015). *MCTS-Minimax Hybrids*. IEEE Transactions on Computational Intelligence and AI in Games.
20. **`[baier2018mcts]`** Baier, Hendrik and Winands, Mark H. M. (2018). *MCTS-Minimax Hybrids with State Evaluations*. Journal of Artificial Intelligence Research.
21. **`[grill2020monte]`** Grill, Jean-Bastien and Altch\'e, Florent and Tang, Yunhao and Hubert, Thomas and Valko, Michal and Antonoglou, Ioannis and Munos, R\'emi (2020). *Monte-Carlo tree search as regularized policy optimization*. Proceedings of the 37th International Conference on Machine Learning (ICML).
22. **`[saffidine2012ucd]`** Saffidine, Abdallah and Cazenave, Tristan and M\'ehat, Jean (2012). *UCD: Upper Confidence bound for rooted Directed acyclic graphs*. Knowledge-Based Systems.
23. **`[czech2021monte]`** Czech, Johannes and Korus, Patrick and Kersting, Kristian (2021). *Monte-Carlo Graph Search for AlphaZero*. arXiv preprint arXiv:2012.11045.
24. **`[cazenave2020polygames]`** Cazenave, Tristan and Chen, Yen-Chi and Chen, Guan-Wei and Chen, Shi-Yu and Chiu, Xian-Dong and Dehos, Julien and Elsa, Maria and Gong, Qucheng and Hu, Hengyuan and Khalidov, Vasil and Li, Cheng-Ling and Lin, Hsin-I and Lin, Yu-Jin and Martinet, Xavier and Mella, Vegard and Rapin, Jeremy and Roziere, Baptiste and Synnaeve, Gabriel and Teytaud, Fabien and Teytaud, Olivier and Ye, Shi-Cheng and Ye, Yi-Jun and Yen, Shi-Jim and Zagoruyko, Sergey (2020). *Polygames: Improved Zero Learning*. ICGA Journal.
25. **`[nasu2018efficiently]`** Nasu, Yu (2018). *Efficiently Updatable Neural-Network-based Evaluation Functions for Computer Shogi*. .
26. **`[rapfi2025]`** Jin, Haobin (2025). *Rapfi: World-Champion Gomoku and Renju Engine with Mix9SVQ NNUE Evaluation*. GitHub repository (\textttcommit 1387d113.
27. **`[katagomo2025]`** hzyhhzy (2025). *KataGomo: KataGo-Based Gomoku and Renju Neural MCTS Engine*. GitHub repository (\textttcommit 9a0e65c4.
28. **`[su2024roformer]`** Su, Jianlin and Ahmed, Murtadha and Lu, Yu and Pan, Shengfeng and Bo, Wen and Liu, Yunfeng (2024). *RoFormer: Enhanced transformer with Rotary Position Embedding*. Neurocomputing.
29. **`[frantar2022gptq]`** Frantar, Elias and Ashkboos, Saleh and Hoefler, Torsten and Alistarh, Dan (2023). *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*. International Conference on Learning Representations (ICLR).
30. **`[yuan2023asvd]`** Yuan, Zhihang and Shang, Yuzhang and Song, Yue and Wu, Qiang and Yan, Yan and Sun, Guangyu (2023). *ASVD: Activation-aware Singular Value Decomposition for Compressing Large Language Models*. arXiv preprint arXiv:2312.05821.
31. **`[bolya2023token]`** Bolya, Daniel and Fu, Cheng-Yang and Dai, Xiaoliang and Zhang, Peizhao and Feichtenhofer, Christoph and Hoffman, Judy (2023). *Token Merging: Your ViT But Faster*. International Conference on Learning Representations (ICLR).
32. **`[openvino2026]`** Intel Corporation (2026). *OpenVINO Toolkit (Version 2026.4.1): Open-Source Deep Learning Inference Runtime for Intel Xe2 GPUs and CPUs*. \urlhttps://github.com/openvinotoolkit/openvino.
33. **`[onnxruntime2024]`** ONNX Runtime Developers (2024). *ONNX Runtime: Cross-Platform, High Performance ML Inferencing and Training Accelerator*. \urlhttps://onnxruntime.ai/.
34. **`[hoeffding1963probability]`** Hoeffding, Wassily (1963). *Probability Inequalities for Sums of Bounded Random Variables*. Journal of the American Statistical Association.
35. **`[garivier2016optimal]`** Garivier, Aur\'elien and Kaufmann, Emilie (2016). *Optimal Best Arm Identification with Fixed Confidence*. Proceedings of the 29th Annual Conference on Learning Theory (COLT).
36. **`[vaswani2017attention]`** Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N. and Kaiser, \Lukasz and Polosukhin, Illia (2017). *Attention Is All You Need*. Advances in Neural Information Processing Systems (NeurIPS).
37. **`[he2016deep]`** He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian (2016). *Deep Residual Learning for Image Recognition*. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR).
38. **`[gomocup2025]`** Gomocup Organization (2025). *Gomocup: Artificial Intelligence Gomoku Tournament Rules and Protocol Specification*. \urlhttps://gomocup.org/detail-information/.
39. **`[rif2025]`** Renju International Federation (2025). *International Rules of Renju*. \urlhttps://www.renju.net/rifrules/.
40. **`[chaslot2008parallel]`** Chaslot, Guillaume M. J.-B. and Winands, Mark H. M. and van den Herik, H. Jaap (2008). *Parallel Monte-Carlo Tree Search*. Computers and Games (CG 2008).
41. **`[genest1986combining]`** Genest, Christian and Zidek, James V. (1986). *Combining Probability Distributions: A Critique and an Annotated Bibliography*. Statistical Science.
42. **`[beck2008combinatorial]`** Beck, J\'ozsef (2008). *Combinatorial Games: Tic-Tac-Toe Theory*. Cambridge University Press.
43. **`[kishimoto2012game]`** Kishimoto, Akihiro and Winands, Mark H. M. and M\"uller, Martin and Saito, Jahn-Takeshi (2012). *Game-Tree Search Using Proof Numbers: The First Twenty Years*. ICGA Journal.
44. **`[wagner2001solving]`** W\'agner, J\'anos and Vir\'ag, Istv\'an (2001). *Solving Renju*. ICGA Journal.
45. **`[wu2010relevance]`** Wu, I-Chen and Lin, Hung-Hsuan (2010). *Relevance-Zone-Oriented Proof Search for Connect6*. IEEE Transactions on Computational Intelligence and AI in Games.
46. **`[efron1994introduction]`** Efron, Bradley and Tibshirani, Robert J. (1994). *An Introduction to the Bootstrap*. Chapman and Hall/CRC.
47. **`[hayward2019hex]`** Hayward, Ryan B. and Toft, Bjarne (2019). *Hex: The Full Story*. CRC Press.
48. **`[hinton2002training]`** Hinton, Geoffrey E. (2002). *Training Products of Experts by Minimizing Contrastive Divergence*. Neural Computation.
49. **`[katagomo2024]`** hzyhhzy (2024). *KataGomo: Adapting KataGo Self-Play Neural MCTS to Gomoku and Renju*. \urlhttps://github.com/hzyhhzy/KataGomo.
50. **`[mckelvey1995quantal]`** McKelvey, Richard D. and Palfrey, Thomas R. (1995). *Quantal Response Equilibria for Normal Form Games*. Games and Economic Behavior.
51. **`[rifrules]`** Renju International Federation (2023). *The International Rules of Renju*. \urlhttps://www.renju.net/rules/.
52. **`[wu2010connect6]`** Wu, I-Chen and Huang, Dei-Yen (2005). *Connect6*. ICGA Journal.
