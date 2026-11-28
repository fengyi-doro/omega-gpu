# Omega-GPU v4 对 KataGomo B24 的换色对局实验

在 NVIDIA L4 上按冻结赛规完成并独立复验 **32/32 局**。B_fixed 的 Omega 战绩为 6–0–10、A_fair 的 Omega 战绩为 16–0–0（胜–和–负）。修正组共记录 12 次非法坐标应答（其中 12 次为 `pass`）、1 次黑方禁手、0 局棋钟超时、0 项复核分歧。实际放上棋盘的非法棋子为 1 枚。32 局未通过零违规、零超时、零分歧的联合验收。 [逐局裁判记录](results/replay_corrected.json)

## 比赛条件与先导

15×15 棋盘使用冻结开局簿。Standard、Renju 各按文件顺序取四个不同母开局，每个起点交换黑白。同一局中两引擎在一张 L4 上轮流行棋，关闭后台思考。每局新启引擎，使用局外局面预热，再清空搜索及缓存。Rapfi v4 设置 8 个搜索线程。护盾证据同时包含子进程存活线程数、建议着法和搜索深度。 [冻结开局与构建指纹](results/design.json) · [护盾初始化](shield_io.hpp)

|条件|Omega|KataGomo|覆盖范围|
|---|---|---|---|
|B_ablated_totalcap300|新增与继承根访问合计最多 300，每手 15 s 搜索兜底|每手 1,800 根访问|归档 6 局|
|B_fixed|完整继承，γ=1.0，Fischer 5 s + 0.15 s/手|每手 1,800 根访问，独立计算看门狗|16/16 局|
|A_fair|完整继承，γ=1.0，Fischer 15 s + 0.30 s/手|相同 Fischer 外钟，单搜索线程，lagBuffer 0.40 s|16/16 局|
|same_card_v400|归档 Arc B390，Fischer 5 s + 0.15 s/手|同卡每手 400 根访问|归档 16 局|

B_fixed 取消了总根访问上限。已展开的实际应手成为新根时，节点保留先前访问，新落在未展开分支上可得到零继承。两条修正轨均使用 8 个根对称变换。A_fair 给 Omega 下发向下取整的毫秒余额，给 Kata 下发九位小数的秒余额。双方共用同一计时标准，裁判以单调时钟按纳秒计算从发送请求到收到应答的时间。准时应答时记入加秒，再核对坐标是否合法。 [修正协议](experiment.py) · [搜索遥测与外钟](games.py) · [Arc 基线设计](../vs_4090_katagomo/measured/design.json)

旧 A 协议使用 5 s + 0.15 s/手、Kata 8 搜索线程和 0.04 s 滞后余量。其 16 局中 15 局由棋钟判负。这批归档作为修钟前对照。 [A_raw_katatimeout 原始棋谱](results/A_raw_katatimeout) · [归档 SHA-256](results/archived_sha256.json)

|先导局|Omega 执色|终局 / 手数|护盾存活线程 / 最大搜索深度|复用 > 0 的 Omega 手数|关键手（手数 / 继承 / 有效）|外钟超时|
|---|---|---|---:|---:|---|---:|
|[B_fixed · S901-1](results/pilot_B_fixed.json)|白|五连 / 54|9 / 20|15 / 26|12 / 430 / 737|0|
|[A_fair · R901-0](results/pilot_A_fair.json)|黑|五连 / 73|9 / 23|23 / 34|25 / 1558 / 3161|0|

## 胜负、得分与重复开局

|条件|规则|局数|胜–和–负|实胜率|得分率|得分率 95% CI|
|---|---|---:|---:|---:|---:|---:|
|B_ablated|合计|6|0–0–6|0.0%|0.0%|[0.0%, 71.6%]|
|B_ablated|Standard|4|0–0–4|0.0%|0.0%|[0.0%, 96.0%]|
|B_ablated|Renju|2|0–0–2|0.0%|0.0%|[0.0%, 96.0%]|
|B_fixed|合计|16|6–0–10|37.5%|37.5%|[0.0%, 85.5%]|
|B_fixed|Standard|8|3–0–5|37.5%|37.5%|[0.0%, 100.0%]|
|B_fixed|Renju|8|3–0–5|37.5%|37.5%|[0.0%, 100.0%]|
|A_fair|合计|16|16–0–0|100.0%|100.0%|[52.0%, 100.0%]|
|A_fair|Standard|8|8–0–0|100.0%|100.0%|[32.1%, 100.0%]|
|A_fair|Renju|8|8–0–0|100.0%|100.0%|[32.1%, 100.0%]|
|same_card_v400|合计|16|4–9–3|25.0%|53.1%|[5.1%, 100.0%]|
|same_card_v400|Standard|8|0–8–0|0.0%|50.0%|[0.0%, 100.0%]|
|same_card_v400|Renju|8|4–1–3|50.0%|56.2%|[0.0%, 100.0%]|

按 Omega 视角，胜得 1 分、和得 ½ 分。95% 区间假设不同（规则，母开局）簇独立，同起点换色局可相关。对簇均值按其局数占比 w 加权，双侧 Hoeffding 半宽为 √[log(40) Σw² / 2]，端点截在 0 与 1。区间覆盖已观测赛程所代表的母开局条件均值。前缀抽取、母开局数少以及消融归档缺局限制了外推。

按母开局与执色取交集，6 个相同起点分别得到 B_ablated 0–0–6、B_fixed 2–0–4，Omega 的得分率差为 +33.3 个百分点。交集包括 R901-1, R902-1, S901-0, S901-1, S902-0, S902-1。这批相同起点的 Omega 有效根访问中位数分别为 300（177 手）与 189.5（288 手）。对弈展开后两组局面会分叉。这项配对比较同时包含根截断与棋钟的改变。消融归档只覆盖原定赛程的一部分，长局能否完赛也可能影响样本组成。

B_fixed 与 A_fair 的比较还包含双方搜索预算和时控的变化。Arc 基线沿用换色开局，其 Kata 每手访问目标为 400，硬件与推理后端也同时变化。四组战绩各自对应表列比赛条件。

### LaTeX 汇总表

~~~latex
\begin{tabular}{lrrrrrr}
\hline
Condition & $n$ & $W$ & $D$ & $L$ & Score (\%) & 95\% CI (\%) \\
\hline
B\_ablated & 6 & 0 & 0 & 6 & 0.0 & [0.0, 71.6] \\
B\_fixed & 16 & 6 & 0 & 10 & 37.5 & [0.0, 85.5] \\
A\_fair & 16 & 16 & 0 & 0 & 100.0 & [52.0, 100.0] \\
same\_card\_v400 & 16 & 4 & 9 & 3 & 53.1 & [5.1, 100.0] \\
\hline
\end{tabular}
~~~

## 逐手搜索、棋钟与数值一致性

有效根访问 = 本手新增访问 + 落子前已继承的根访问。统计覆盖全部正式 Omega 落子，包括证明搜索或强制着造成的零新增手。图 2 上排纳入两组全部已落子，下排逐 10 手分箱，只纳入同开局、同执色且两组都走到该区间的局对。先平均局内着手，再平均同母开局的换色局，按母开局成对重采样 3,000 次。每箱至少覆盖两个母开局。

|条件|Omega 已落子|新增中位|继承中位 / 最大|有继承的手数|有效中位 / 最大|有效 > 350 的手数|
|---|---:|---:|---:|---:|---:|---:|
|B_ablated|177|104|110 / 293|161|300 / 300|0|
|B_fixed|950|121|9 / 1661|644|139 / 1938|233|
|A_fair|972|202.5|7 / 4805|594|225 / 6362|302|

|条件 / 引擎|已落子|累计落子耗时（s）|每手耗时中位（ms）|加秒前最小余时（ms）|根访问中位［范围］|
|---|---:|---:|---:|---:|---:|
|B_fixed / omega|950|177.17|182.37|95.308|139 ［0–1938］|
|B_fixed / kata|952|10900.02|13034.18|固定访问|1800 ［1800–1800］|
|A_fair / omega|972|338.32|315.47|606.172|225 ［0–6362］|
|A_fair / kata|965|316.50|296.25|9258.412|26 ［8–72022］|

|设备与后端|网络输出|B=8 eval/s|合法 Top-1，32 面|32 面 Arc–L4 WDL 最大误差上界|直接 Top-1，20 面|直接 WDL 最大绝对误差|
|---|---|---:|---:|---:|---:|---:|
|Arc B390 / OpenVINO|Omega 双头|914.52|冻结参照|—|归档参照|—|
|NVIDIA L4 / ORT CUDA|Omega 双头|636.44|32/32|0.005612|20/20|0.003017|
|NVIDIA L4 / ORT CUDA|KataGomo 五头|604.22|32/32|0.004686|20/20|0.002685|

吞吐来自冻结的 Arc B390 单流基准和 Modal L4 的批 8 前向计时，ORT 版本 1.24.4。两设备使用各自后端，单位是网络评估次数/秒。32 面来自每种规则各 16 个中盘，逐面取胜、和、负三分量的最大绝对差。Arc 对 FP32 只留有分规则最大值，故 Arc–L4 逐面使用三角不等式上界。另 20 面保留了 Arc 原始概率，可逐面直接相减。Arc 吞吐取 4 次测量的中位数，使用 1 个推理流、2 个异步请求，护盾同期运行。L4 吞吐取每图连续同步前向至少 12 秒的总评估数除以耗时。在各自的测试设置下，Omega 双头的 L4/Arc 吞吐比为 0.696。硬件、后端和请求并行度共同影响吞吐。这次云端硬件测量的范围为 NVIDIA L4。 [L4 逐面数据与 profiler](results/gate.json) · [Arc 冻结基准](../v4/evidence/gpu_gate.json) · [20 面 Arc 概率原值](../../omega_katagomo_ov/results/arc02-performance.json)

|推理图|逐局面指标|局面数|中位数（百分点）|P95（百分点）|最大值（百分点）|
|---|---|---:|---:|---:|---:|
|Omega|L4–FP32 实测|32|0.0034|0.1314|0.1742|
|Omega|Arc–L4 上界|32|0.3835|0.4382|0.5612|
|Omega|Arc–L4 直接实测|20|0.0009|0.2348|0.3017|
|KataGomo|L4–FP32 实测|32|0.0029|0.0802|0.1000|
|KataGomo|Arc–L4 上界|32|0.3653|0.4235|0.4686|
|KataGomo|Arc–L4 直接实测|20|0.0013|0.1657|0.2685|

## 独立规则复验与逐局数据

云端位棋盘裁判在实战中逐着判定，本地坐标裁判从冻结开局重放每手。11 个夹具覆盖 Standard 恰五及长连，Renju 黑方长连、双四、同线双四、递归真假活三与恰五优先，以及白方长连。复验另查首个终局、无合法黑着、坐标、每手协议余额、加秒和 PSQ 的落子耗时。修正组逐着复核 3,983 手（含开局），从 Modal Volume 独立读回 32 份完赛封包。服务重启时的 100 份棋谱文件已逐一核对 SHA-256，其中包括最先完赛的 6 局 B_fixed 的 12 份 JSON 与 PSQ。本地调度、裁判和 Matplotlib Agg 进程以 Idle 优先级固定在逻辑核 15。本次 Arc 数据来源均为归档。 [坐标裁判](../../scripts/replay.py) · [独立复验](verify.py) · [Volume 封包指纹](results/volume_corrected.json) · [重启时棋谱指纹](results/restart_games_sha256.json)

|条件|开局 / 母开局|规则|Omega 执色|Omega 结果|手数|终局|对局秒|原始记录|
|---|---|---|---|---|---:|---|---:|---|
|B_fixed|S901-0 / 202202|Standard|黑|负|98|五连|230.6|[JSON](results/B_fixed/S901-0.json) · [PSQ](results/B_fixed/S901-0.psq)|
|B_fixed|S901-1 / 202202|Standard|白|胜|54|五连|184.8|[JSON](results/B_fixed/S901-1.json) · [PSQ](results/B_fixed/S901-1.psq)|
|B_fixed|S902-0 / 202309|Standard|黑|胜|207|非法坐标（=221 pass）|1561.6|[JSON](results/B_fixed/S902-0.json) · [PSQ](results/B_fixed/S902-0.psq)|
|B_fixed|S902-1 / 202309|Standard|白|负|107|五连|275.5|[JSON](results/B_fixed/S902-1.json) · [PSQ](results/B_fixed/S902-1.psq)|
|B_fixed|S903-0 / 202003|Standard|黑|负|112|五连|497.5|[JSON](results/B_fixed/S903-0.json) · [PSQ](results/B_fixed/S903-0.psq)|
|B_fixed|S903-1 / 202003|Standard|白|负|73|五连|241.6|[JSON](results/B_fixed/S903-1.json) · [PSQ](results/B_fixed/S903-1.psq)|
|B_fixed|S904-0 / 202512|Standard|黑|胜|209|非法坐标（=223 pass）|1552.7|[JSON](results/B_fixed/S904-0.json) · [PSQ](results/B_fixed/S904-0.psq)|
|B_fixed|S904-1 / 202512|Standard|白|负|75|五连|326.0|[JSON](results/B_fixed/S904-1.json) · [PSQ](results/B_fixed/S904-1.psq)|
|B_fixed|R901-0 / 14|Renju|黑|胜|213|非法坐标（=227 pass）|1531.6|[JSON](results/B_fixed/R901-0.json) · [PSQ](results/B_fixed/R901-0.psq)|
|B_fixed|R901-1 / 14|Renju|白|负|75|五连|278.5|[JSON](results/B_fixed/R901-1.json) · [PSQ](results/B_fixed/R901-1.psq)|
|B_fixed|R902-0 / 11|Renju|黑|负|124|五连|843.3|[JSON](results/B_fixed/R902-0.json) · [PSQ](results/B_fixed/R902-0.psq)|
|B_fixed|R902-1 / 11|Renju|白|负|61|五连|190.4|[JSON](results/B_fixed/R902-1.json) · [PSQ](results/B_fixed/R902-1.psq)|
|B_fixed|R903-0 / 18|Renju|黑|负|96|五连|392.8|[JSON](results/B_fixed/R903-0.json) · [PSQ](results/B_fixed/R903-0.psq)|
|B_fixed|R903-1 / 18|Renju|白|胜|200|非法坐标（=214 pass）|1435.7|[JSON](results/B_fixed/R903-1.json) · [PSQ](results/B_fixed/R903-1.psq)|
|B_fixed|R905-0 / 21|Renju|黑|负|60|五连|131.4|[JSON](results/B_fixed/R905-0.json) · [PSQ](results/B_fixed/R905-0.psq)|
|B_fixed|R905-1 / 21|Renju|白|胜|210|非法坐标（=224 pass）|1479.3|[JSON](results/B_fixed/R905-1.json) · [PSQ](results/B_fixed/R905-1.psq)|
|A_fair|S901-0 / 202202|Standard|黑|胜|73|五连|29.5|[JSON](results/A_fair/S901-0.json) · [PSQ](results/A_fair/S901-0.psq)|
|A_fair|S901-1 / 202202|Standard|白|胜|70|五连|25.7|[JSON](results/A_fair/S901-1.json) · [PSQ](results/A_fair/S901-1.psq)|
|A_fair|S902-0 / 202309|Standard|黑|胜|213|非法坐标（=332 pass）|68.4|[JSON](results/A_fair/S902-0.json) · [PSQ](results/A_fair/S902-0.psq)|
|A_fair|S902-1 / 202309|Standard|白|胜|40|五连|10.9|[JSON](results/A_fair/S902-1.json) · [PSQ](results/A_fair/S902-1.psq)|
|A_fair|S903-0 / 202003|Standard|黑|胜|45|五连|12.0|[JSON](results/A_fair/S903-0.json) · [PSQ](results/A_fair/S903-0.psq)|
|A_fair|S903-1 / 202003|Standard|白|胜|210|非法坐标（=328 pass）|69.3|[JSON](results/A_fair/S903-1.json) · [PSQ](results/A_fair/S903-1.psq)|
|A_fair|S904-0 / 202512|Standard|黑|胜|209|非法坐标（=326 pass）|69.0|[JSON](results/A_fair/S904-0.json) · [PSQ](results/A_fair/S904-0.psq)|
|A_fair|S904-1 / 202512|Standard|白|胜|214|非法坐标（=333 pass）|68.4|[JSON](results/A_fair/S904-1.json) · [PSQ](results/A_fair/S904-1.psq)|
|A_fair|R901-0 / 14|Renju|黑|胜|73|五连|22.2|[JSON](results/A_fair/R901-0.json) · [PSQ](results/A_fair/R901-0.psq)|
|A_fair|R901-1 / 14|Renju|白|胜|214|非法坐标（=333 pass）|70.0|[JSON](results/A_fair/R901-1.json) · [PSQ](results/A_fair/R901-1.psq)|
|A_fair|R902-0 / 11|Renju|黑|胜|211|非法坐标（=329 pass）|73.3|[JSON](results/A_fair/R902-0.json) · [PSQ](results/A_fair/R902-0.psq)|
|A_fair|R902-1 / 11|Renju|白|胜|58|五连|16.0|[JSON](results/A_fair/R902-1.json) · [PSQ](results/A_fair/R902-1.psq)|
|A_fair|R903-0 / 18|Renju|黑|胜|73|五连|26.2|[JSON](results/A_fair/R903-0.json) · [PSQ](results/A_fair/R903-0.psq)|
|A_fair|R903-1 / 18|Renju|白|胜|35|黑方双三禁手|7.1|[JSON](results/A_fair/R903-1.json) · [PSQ](results/A_fair/R903-1.psq)|
|A_fair|R905-0 / 21|Renju|黑|胜|63|五连|22.1|[JSON](results/A_fair/R905-0.json) · [PSQ](results/A_fair/R905-0.psq)|
|A_fair|R905-1 / 21|Renju|白|胜|208|非法坐标（=324 pass）|71.7|[JSON](results/A_fair/R905-1.json) · [PSQ](results/A_fair/R905-1.psq)|

### 违规、超时与胜负归因

|对局|执子方 / 引擎|请求手数|原始应答|剩余空点|停着时合法落点|是否落子|正式判定|
|---|---|---:|---|---:|---:|---|---|
|[A_fair / R901-1](results/A_fair/R901-1.json)|黑 / kata|215|`=333 pass`|11|11|否|非法坐标|
|[A_fair / R902-0](results/A_fair/R902-0.json)|白 / kata|212|`=329 pass`|14|14|否|非法坐标|
|[A_fair / R903-1](results/A_fair/R903-1.json)|黑 / kata|35|`=63 F4`|190|—|是|黑方双三禁手|
|[A_fair / R905-1](results/A_fair/R905-1.json)|黑 / kata|209|`=324 pass`|17|17|否|非法坐标|
|[A_fair / S902-0](results/A_fair/S902-0.json)|白 / kata|214|`=332 pass`|12|12|否|非法坐标|
|[A_fair / S903-1](results/A_fair/S903-1.json)|黑 / kata|211|`=328 pass`|15|15|否|非法坐标|
|[A_fair / S904-0](results/A_fair/S904-0.json)|白 / kata|210|`=326 pass`|16|16|否|非法坐标|
|[A_fair / S904-1](results/A_fair/S904-1.json)|黑 / kata|215|`=333 pass`|11|11|否|非法坐标|
|[B_fixed / R901-0](results/B_fixed/R901-0.json)|白 / kata|214|`=227 pass`|12|12|否|非法坐标|
|[B_fixed / R903-1](results/B_fixed/R903-1.json)|黑 / kata|201|`=214 pass`|25|25|否|非法坐标|
|[B_fixed / R905-1](results/B_fixed/R905-1.json)|黑 / kata|211|`=224 pass`|15|15|否|非法坐标|
|[B_fixed / S902-0](results/B_fixed/S902-0.json)|白 / kata|208|`=221 pass`|18|18|否|非法坐标|
|[B_fixed / S904-0](results/B_fixed/S904-0.json)|白 / kata|210|`=223 pass`|16|16|否|非法坐标|

冻结的 KataGomo 上游可以返回 GTP 的 `pass`。云端对局适配器要求 15×15 棋盘上的坐标，收到该应答即保留原文、记录未落子，并按 `illegal_coordinate` 判负。两套裁判对这类终局一致。下表仍按全赛程计分，并另列只凭棋盘达成终局的描述性子集。 [对局适配器](games.py) · [冻结的云端构建](build_linux.py) · [上游棋盘合法性](https://github.com/hzyhhzy/KataGomo/blob/9a0e65c4fc1cf999b3f61cd1f5606cd8d41ecba6/cpp/game/board.cpp)

|条件|全部正式局的胜–和–负|Kata 停着判负|超时判负（Omega / Kata）|棋盘终局数|该子集胜–和–负|
|---|---:|---:|---|---:|---:|
|B_fixed|6–0–10|5|0 / 0|11|1–0–10|
|A_fair|16–0–0|7|0 / 0|8|8–0–0|

子集按终局类型筛选，可能偏向较短对局。主战绩计入每一局已裁定的结果。

按棋谱时间戳，最后一局 B_fixed 结束后 27.5 秒，第一局 A_fair 开钟。

### Renju 赛事规则对照

本实验在冻结开局后要求逐手给出坐标，按五连、禁手、满盘及黑方无合法着等条件终局。RIF 国际规则第 5、10.3 和 12.9 条允许前三手之后声明停着，双方连续停着可和棋。Gomocup 的 Renju 赛事禁止停着，并设 200 手和棋线。 [RIF 国际规则](https://www.renju.net/rifrules/) · [Gomocup 赛事细则](https://gomocup.org/detail-information/)

以同一批棋谱另行核对 Gomocup 的 200 手界限，16 局 Renju 中有 6 局应在第 200 手提前判和，其中 6 局的胜负会改变。

|对局|冻结赛规终局|冻结赛规手数|Gomocup 200 手判定|
|---|---|---:|---|
|A_fair / R901-1|胜，非法坐标|214|和棋|
|A_fair / R902-0|胜，非法坐标|211|和棋|
|A_fair / R905-1|胜，非法坐标|208|和棋|
|B_fixed / R901-0|胜，非法坐标|213|和棋|
|B_fixed / R903-1|胜，非法坐标|200|和棋|
|B_fixed / R905-1|胜，非法坐标|210|和棋|

按 RIF 停着条款，归档中单方首次停着后的 Renju 局还需对手应手。该段续谱缺失，无法据此给出 RIF 终局。

## 图表

|图|内容|300 DPI PNG|矢量 SVG|
|---|---|---|---|
|1|四种条件的胜率、得分率、和棋率与开局簇 95% 区间|[PNG](paper_figures/fig1_ablation_and_head2head.png)|[SVG](paper_figures/fig1_ablation_and_head2head.svg)|
|2|消融与恢复组的逐手有效根访问、继承访问及对局阶段|[PNG](paper_figures/fig2_subtree_reuse_distribution.png)|[SVG](paper_figures/fig2_subtree_reuse_distribution.svg)|
|3|批 8 吞吐、32 面数值误差与 20 面直接对照|[PNG](paper_figures/fig3_hardware_throughput_parity.png)|[SVG](paper_figures/fig3_hardware_throughput_parity.svg)|
|4|15×15 实战终局与护盾搜索着法|[PNG](paper_figures/fig4_representative_board.png)|[SVG](paper_figures/fig4_representative_board.svg)|

图 4 取 B_fixed 的 S901-1，第 54 手 M12 连成 M12–M8。图中另标记 Omega 第 12 手 L7，该手有效根访问 737，其中继承 430。Rapfi 建议 L7，深度 18。这局是事先确定的 B_fixed 先导局。 [逐手记录](results/B_fixed/S901-1.json)
第 30 手 F13 是本局首次实际采用的 Rapfi 胜势搜索着，深度 18。两引擎继续行棋，裁判在第 54 手五连后判胜。

镜像目录为 C:\Users\43585\.gemini\antigravity\brain\a7b80338-8731-47f7-8ad8-0d6e26fb2405\paper_figures。两处图表逐文件核对 SHA-256。 [双份图表校验清单](results/paper_figure_sources.json)

## Modal 实际费用与容器退出

本轮准入上限 **$14.00**，包含服务重启前已经发起的修正先导。截取于 2026-11-27T13:08:36.472096+00:00 的 Modal 分应用、分小时账单公布了 **$5.10042021**，尚未返回费用行的应用有 0 个。下表均为 USD，UTC 时段按小时起算。[Modal 用量回执](results/billing_corrected.json)

|Modal 应用|UTC 小时|L4|CPU|内存|其他资源|计量金额|
|---|---|---:|---:|---:|---:|---:|
|ap-JkpZGe6HmRvvzFoRpQasjd|2026-11-27T08h|0.69349555|0.32802339|0.02773982|0.00000000|1.04925876|
|ap-g1hZlW9AyjOGeGqiqskYgR|2026-11-27T08h|0.10289168|0.04866776|0.00411567|0.00000000|0.15567511|
|ap-JkpZGe6HmRvvzFoRpQasjd|2026-11-27T09h|0.27999990|0.13243995|0.01120000|0.00000000|0.42363984|
|ap-asXfvTlkj7TBnXlRyVzMkn|2026-11-27T09h|0.62311129|0.29473164|0.02492445|0.00000000|0.94276738|
|ap-qOiiOXjpdv84LbhjF0NICC|2026-11-27T09h|0.03333336|0.01576668|0.00133333|0.00000000|0.05043337|
|ap-asXfvTlkj7TBnXlRyVzMkn|2026-11-27T10h|1.48835842|0.70399401|0.05953434|0.00000000|2.25188677|
|ap-asXfvTlkj7TBnXlRyVzMkn|2026-11-27T11h|0.05466674|0.02585737|0.00218667|0.00000662|0.08271741|
|ap-4LLSGToJ3xk8ZUbptf3t8L|2026-11-27T12h|0.07608650|0.03598960|0.00304346|0.00000436|0.11512392|
|ap-4LLSGToJ3xk8ZUbptf3t8L|2026-11-27T13h|0.01911279|0.00904035|0.00076451|0.00000000|0.02891765|
|**合计**|全部已公布时段|3.37105623|1.59451075|0.13484225|0.00001098|**5.10042021**|

该工作区的 L4 单价为 $0.80000/卡时，CPU 为 $0.04730/核时，内存为 $0.00800/GiB·h。

同一查询中，工作区本账期计量总额为 $6.14011455，其中免费额度已抵扣 $6.14，按本月 $30 额度计算尚余 $23.86。计入其他调整后已列账 $0.00000000。这两个金额覆盖整个工作区。本实验的资源用量以表中应用 ID 为口径。

历史构建、门控和消融等应用另有 14 条已公布的小时明细，合计 $1.01733086，另有 1 个历史应用未返回费用行。这部分计入历史轮次；本轮 10 美元限额从修正先导起算。 [历史与本轮逐资源账单](results/billing_corrected.json)

恢复运行的同一个 Modal 应用依次承载 B_fixed 和 A_fair。上表按 Modal 提供的应用与小时结算，下表按带有组别的函数回执统计执行时间。

|条件|本轮函数提交数|有回执的 L4 函数秒数|所有可核对容器的并发峰值|完赛棋谱中同时行棋的 L4 峰值|
|---|---:|---:|---:|---:|
|B_fixed|28|13645.8|6|4|
|A_fair|20|853.5|4|3|

调度账本保留 $9.4705 的执行与启动预算，另预留 $0.35。续跑前，旧应用最后一次八路全部排队且零容器的采样距应用停止不足 310 秒。按每项调用都占满这 310 秒、并各加 135 秒启动余量收紧预留。其余未结调用继续保留预算。续跑的两组各限 4 路，先 B 后 A。每局在单次使用的 L4 容器内执行，申请 8 核 CPU、4 GiB 内存，内存上限 16 GiB。最小容器和备用容器均为 0，缩容窗口 2 秒。对局并发按重叠的实际开钟区间和 GPU UUID 计算。[预算账本](results/budget.json) · [旧队列与断点指纹](results/old_queue_cleanup.json) · [资源配置](cloud.py)

|应用|末次生命周期状态|仍在运行的容器数|停止时间（UTC）|
|---|---|---:|---|
|ap-4LLSGToJ3xk8ZUbptf3t8L|APP_STATE_STOPPED|0|2026-11-27T13:07:15+00:00|
|ap-JkpZGe6HmRvvzFoRpQasjd|APP_STATE_STOPPED|0|2026-11-27T09:11:41+00:00|
|ap-asXfvTlkj7TBnXlRyVzMkn|APP_STATE_STOPPED|0|2026-11-27T11:15:14+00:00|
|ap-g1hZlW9AyjOGeGqiqskYgR|APP_STATE_STOPPED|0|2026-11-27T08:31:09+00:00|
|ap-qOiiOXjpdv84LbhjF0NICC|APP_STATE_STOPPED|0|2026-11-27T09:40:12+00:00|

按容器的服务端退出时间与棋谱结束时间对齐，32 局从结束记录到容器退出的中位时间为 2.95 秒，最大 6.58 秒。该时段包括回传与清理。

Modal 已确认本轮 5 个应用全部停止，活动容器合计为 0。最后一个容器退出后，常驻 GPU、CPU 和内存的闲置费用为 $0。棋谱保存在持久卷。

对于每次提交都能映射到已退出容器的应用，按工作区 L4 单价把正式账单折算为 GPU 秒，并与服务端容器起止时间相互核对。

|应用|已核对容器|生命周期合计（s）|账单折算 L4（s）|差额（s）|
|---|---:|---:|---:|---:|
|ap-4LLSGToJ3xk8ZUbptf3t8L|7|428.63|428.40|-0.23|

未产生正式胜负的调用保留独立记录。

|预定对局|应用|调用记录|
|---|---|---|
|B_fixed/S901-1|ap-g1hZlW9AyjOGeGqiqskYgR|未收到终局回执|
|B_fixed/R901-0|ap-JkpZGe6HmRvvzFoRpQasjd|[容器达到执行上限，中断前 165 手，1150.2 秒](results/failures/B_fixed-R901-0-49.json)|
|B_fixed/S902-0|ap-JkpZGe6HmRvvzFoRpQasjd|[容器达到执行上限，中断前 157 手，1150.2 秒](results/failures/B_fixed-S902-0-51.json)|
|B_fixed/S903-0|ap-JkpZGe6HmRvvzFoRpQasjd|[排队 29.6 分钟，0 活动容器时转入续跑队列](results/requeue_B_fixed_S903-0.json)|
|B_fixed/R901-0|ap-qOiiOXjpdv84LbhjF0NICC|[旧队列已停止，Volume 无本次终局封包](results/old_queue_cleanup.json)|
|B_fixed/S902-0|ap-qOiiOXjpdv84LbhjF0NICC|[旧队列已停止，Volume 无本次终局封包](results/old_queue_cleanup.json)|
|B_fixed/S903-0|ap-qOiiOXjpdv84LbhjF0NICC|[旧队列已停止，Volume 无本次终局封包](results/old_queue_cleanup.json)|
|B_fixed/S903-1|ap-qOiiOXjpdv84LbhjF0NICC|[旧队列已停止，Volume 无本次终局封包](results/old_queue_cleanup.json)|
|B_fixed/R903-0|ap-qOiiOXjpdv84LbhjF0NICC|[旧队列已停止，Volume 无本次终局封包](results/old_queue_cleanup.json)|
|B_fixed/R903-1|ap-qOiiOXjpdv84LbhjF0NICC|[旧队列已停止，Volume 无本次终局封包](results/old_queue_cleanup.json)|
|B_fixed/S904-0|ap-qOiiOXjpdv84LbhjF0NICC|[旧队列已停止，Volume 无本次终局封包](results/old_queue_cleanup.json)|
|B_fixed/S904-1|ap-qOiiOXjpdv84LbhjF0NICC|[旧队列已停止，Volume 无本次终局封包](results/old_queue_cleanup.json)|
|A_fair/S903-1|ap-asXfvTlkj7TBnXlRyVzMkn|未收到终局回执|
|A_fair/R903-0|ap-asXfvTlkj7TBnXlRyVzMkn|未收到终局回执|
|A_fair/R903-1|ap-asXfvTlkj7TBnXlRyVzMkn|未收到终局回执|
|A_fair/S904-0|ap-asXfvTlkj7TBnXlRyVzMkn|未收到终局回执|

B_fixed 的容器执行时限从 1,150 延长至 2,200 秒。因计算时限中断的场次从原定开局及执色重赛。准入仍沿用同一先导、冻结二进制、搜索参数和棋钟协议。

## 复现

冻结的 B24 模型、Linux 二进制和开局文件均由 SHA-256 标识。以下命令从仓库根目录执行。 [资产清单](results/assets.json) · [构建产物](results/build.json) · [调度器](controller.py)

如遇客户端中断，运行 `./run.ps1 resume` 会回收已提交的调用并继续缺局。以下步骤可从持久卷重新核对和出图。

~~~powershell
cd omega_gpu/modal_vs_4090
./run.ps1 fetch
./run.ps1 replay
./run.ps1 usage
./run.ps1 figures
./run.ps1 report
~~~
