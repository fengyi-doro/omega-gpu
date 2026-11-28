**v5 已部署，纯 CPU 验收通过。** 所需运行 DLL 已放在 EXE 同目录。[可执行文件](<C:/Users/43585/.gemini/antigravity/scratch/rapfi-plus/omega_gpu/v5/bin/pbrain-omega-gpu-v5.exe>) · [构建指纹、编译参数、环境变量与验收报告](<C:/Users/43585/.gemini/antigravity/scratch/rapfi-plus/omega_gpu/v5/BUILD_REPORT.md>)

构建与测试均限定在逻辑核 **12–13**、`0x3000`、`Idle`、`OMP_NUM_THREADS=1`。**GPU 调用为 0，两个指定禁区的读写均为 0。**

- **v4 对齐与协议。** `OMEGA_ROOT_ORBIT=0`，关闭 Mix9 和和棋偏好后，标准／连珠 **10/10** 组固定工作量对照一致，**6/6** 组原计时对照的着点和证明区间一致。对照使用冻结 v4 源码的 CPU 构建。Gomocup 验收中，8 个协议进程全部正常退出，独立裁判复核 56 手，**0 崩溃、0 非法着**。
- **F62-RootMix9。** 已用 `-DOMEGA_F68_ARM=2` 编译。进程内 `0→1→0` 热切换通过，搜索遥测记录 **5 次根融合、0 次内部调用**。关闭后，候选先验和根均值恢复。
- **Safe WDL Draw-Contempt。** 默认 `0.0`。设为 `0.10` 时，纯和线从 `0` 降至 `−0.10`，和率 75% 的安全均势线在实际搜索中约为 `−0.075`。高败率、已证边界及连珠的偏移均为精确 `0`。
- **B24 模型热切换。** `OMEGA_B24_MODEL_PATH` 和进程内切换均通过。故意缺少 B8 文件时，引擎保留原模型与棋盘并继续走棋。

EXE SHA-256 为 `01e27190ef4495e533977d8e5894658724f8b228d30088c4ce1fd71821fe5d5d`。