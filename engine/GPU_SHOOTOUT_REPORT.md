**冠军是 v3 FP16，已装配为 Omega-GPU v5 的 GPU 默认模型。** 在 Intel Arc B390 `GPU.0`、OpenVINO 2026.4.1 上，v3 的 B=8 单在途和双在途吞吐分别比各自最快的融合图高 **28.1%** 和 **31.2%**。

| 候选图 | B=8 局面/秒 | 2×B=8 局面/秒 | Top-1 | `wdl_max_abs` | `policy_max_abs` |
|---|---:|---:|---:|---:|---:|
| **v3 FP16** | **863.16** | **887.75** | 80/80 | 0.003670 | 0.003688 |
| F66 | 670.48 | 664.00 | 80/80 | 0.006574 | 0.004399 |
| F74-Strict | 670.41 | 676.87 | 80/80 | 0.006574 | 0.004399 |
| F74-Exact | 673.75 | 673.68 | 80/80 | 0.003392 | 0.004182 |

四张图在全部五种配置下均通过严格门槛，同卡 FP32 复核也全部通过。冠军 B=8 的请求延迟 p50/p95 为 **8.948 / 9.992 ms**，双在途为 **17.558 / 19.721 ms**。测试进程限定在逻辑核 0–11，Windows 抽样中仅本测试使用 GPU Compute 引擎，另有少量 3D 活动。

[冠军模型 b24_rotary.onnx](C:/Users/43585/.gemini/antigravity/scratch/rapfi-plus/omega_gpu/v5/models/b24_rotary.onnx) 的 SHA-256 为 `10240d3b4547bd052a38fed7584bc48e3ca724755791afdd9b08415a8d8a351b`。B=1、B=8 原生缓存均回报 `GPU.0 / f16 / LOADED_FROM_CACHE=YES`。显式设置 `OMEGA_B24_MODEL_PATH` 和使用 GPU 默认模型均已实走验证，返回合法着点 `7,5`。

裸 EXE 的默认设备仍为 CPU。直接运行 [run_gpu.cmd](C:/Users/43585/.gemini/antigravity/scratch/rapfi-plus/omega_gpu/v5/run_gpu.cmd) 即可使用冠军模型和 `GPU.0`。

[完整实卡报告，含 B=1、B=12、延迟分布及 80 局面逐盘对照](C:/Users/43585/.gemini/antigravity/scratch/rapfi-plus/omega_gpu/v5/GPU_SHOOTOUT_REPORT.md) · [原始数据、缓存回执与复现源码](C:/Users/43585/.gemini/antigravity/scratch/rapfi-plus/omega_gpu/v5/GPU_SHOOTOUT_EVIDENCE.zip)