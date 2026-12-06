# SnapMoE

[English](README.md) | [中文](README_CN.md)

> **面向骁龙旗舰手机的极简 NPU-First MoE 推理引擎 — 峰值 875 tok/s Prefill、128K 懒分配量化 KV（`Q8_0/Q4_0`）、95–99% 多轮 KV 前缀复用、大核 0% 占用、已在真机完整跑通 Pi Coding Agent / Claude Code 协议。**

SnapMoE 是一个轻量、零框架臃肿的独立 C++17 推理引擎，用于在骁龙旗舰 Android 手机（实测机型：**OnePlus 15 / SM8850**：Oryon Gen 3 CPU + Hexagon v81 HMX NPU + Adreno 840 GPU）上直接运行稀疏混合专家大模型（当前已完整适配并验证 **MiniCPM5-15B-A2.5B**，28 层 / 160 专家 / top-16）。

> **真实可用性与手机散热说明**
> 在切到 **`Q4_ROW + RHT`**（`cos=0.9941`）权重、默认 **`Q8_0` KV 缓存**，并补齐**静态优先 Prompt 规范化 + 动态多槽 KV 池（实测多轮前缀复用率 `95.7%–99.0%`）**后，本项目**已经可以在 OnePlus 15 上真正跑通 Pi Coding Agent 等本地编码代理**——回答连贯准确、工具调用正常、无复读循环，空闲 3 分钟后自动卸载至 `5–40 MB` 内存与 `0 MB` DSP，下次请求约 `2.7s` 透明唤醒。
> - **实际适用场景**：真实多轮 **Pi Coding Agent** 轻量编码对话、离线代码生成与单文件修改、短时工具调用、移动端 NPU/MoE 推理架构参考与 Demo 演示。
> - **手机散热限制（重要）**：即便 KV 复用率已拉满、回答质量已过关，**日常手机被动散热的物理上限依然存在**——NPU + LPDDR5X 持续推理功耗约 `10–14W`，显著高于被动散热机身 `~4–5W` 的稳态散热能力。短会话、间歇使用体验顺滑；但如果长时间连续跑几十轮重型 Agent 任务（尤其是 26K+ 上下文的 Claude Code），无外接散热（如半导体散热背夹）的裸机仍会显著升温并触发温控降频/高温保护。因此建议将其作为**轻量/离线随身助手、短时应急工具与工程参考**，不建议替代云端进行长时间高强度裸机开发。

---

## 核心特性

- **Hexagon v81 HMX NPU 优先流水线**：
  - 常驻 Dense + `F16` Router + 精确 `Q4_0` QuaRot RHT 竞技场（`666.6 MB`）+ 双缓冲乒乓 MoE（`113.2 MB`）= 总计仅 **`779.9 MB / 3,180 MB` DSP 虚存**（无 CDSP watchdog 重启风险）。
  - **单图全融合 Prefill Attention**：对任意长度 `B ≥ 32` 自动内部 32-token 对齐，单张 HTP0 计算图完成 `RMSNorm+RHT → QKV+Gate → RoPE → F16 Cast → FlashAttn → Sigmoid → RHT_4096 → O`，消除 3.76 GB Q/Gate CPU 拷贝。
  - **跨层流水线乒乓 MoE**：HTP0 原生 `ggml_get_rows`（零 CPU gather），将上一块的 `scatter` 与下一块的 NEON 权重重排同时掩藏在当前块 HMX 计算背后。
- **手机日常友好调度 & 防发热保护**：
  - 全进程工作线程锁定在中核 **`cpu0..5`**，**Prime 大核 `cpu6..7` 100% 留给 Android 前台 UI 与日常 App**。
  - **待机 `0.0%` CPU & 零功耗自动卸载（`--idle-unload 180`）**：请求结束立即 `condvar` 休眠；连续 3 分钟无请求自动卸载权重并关闭 Hexagon HTP0 `burst` 会话（`VmRSS ≈ 5–40 MB`、`VmSwap = 0 MB`、`DSP = 0 MB`），同时 `/health`、`/models`、`/v1/messages/count_tokens` 仍保持 `< 5 ms` 秒回不唤醒 NPU，下次推理请求到来时 4.5 秒透明自动重载。
  - **失控熔断保护**：内置 `1–128` token 周期复读循环检测（优雅早停，不白烧 `max_tokens`）与 SSE 客户端断连即停。
  - **零 GPU 抢占**：默认 `--no-gpu` 让 Adreno 840 保持最低频率 `0%` 负载（源码另附零依赖 OpenCL 后端 `src/mc5_opencl.h` 供研究扩展）。
- **128K 移动端懒分配量化 KV（`Q8_0` / `Q8_0+Q4_0` / `Q4_0`）**：
  - `mmap(MAP_ANONYMOUS)` 懒分配：开启 `--ctx 131072` 启动时 KV 物理内存占用 **0 MB**，会话切换自动 `madvise(MADV_DONTNEED)` 归还系统。
  - 默认 **`q8`**（`14.88 KB/tok`，比 FP16 省 **1.88×**）让 `K` 和 `V` 均保持 INT8 精度（避免 MiniCPM5 仅 2 个 KV 头 / 16:1 GQA 下 4-bit V 的精度折损）；可选 **`q8q4`**（`11.38 KB/tok`）与纯 INT4 **`q4`**（`7.88 KB/tok`）。
  - `ctx ≥ 1024` 时连 `B=1` Decode 注意力也自动卸载到 HTP0 FlashAttention（16.8K 长文注意力提速 **8×**）。
- **自适应投机解码**：
  - 内置自适应 N-gram 投机解码（`--spec ngram --draft-k 15`，代码改写实测最高 **80.0 tok/s** CLI / **62.4 tok/s** HTTP SSE）与 Self-Speculative 剪枝草稿（`--spec self`）。
- **零依赖 OpenAI & Anthropic 兼容 HTTP/SSE 服务**：
  - 支持 `/v1/chat/completions`、`/v1/messages`、`/v1/messages/count_tokens`、`/v1/models`、`/models`、`/health`，内置 MiniCPM5 原生 XML→JSON `tool_use` / `tool_result` 解析。
  - **动态按需 KV 槽位池（`--kv-slots 4`，`--kv-max-mb 1536`）+ 静态优先 Prompt 规范化**：自动剥离 Claude Code 每轮变化的 `x-anthropic-billing-header`（`cch=` 哈希）、确定性排序并置顶 `<tools>`、按 Anthropic `cache_control` 将动态提醒下沉至最新 `user` 消息，并将辅助短请求（如标题生成/探活）自动隔离到按需新建的懒分配槽位，实测将多轮 KV 前缀复用率从 `0.1%` 提升至 **`95.7%`**，超出总内存上限时自动 LRU 淘汰回收。
- **附带纯 CPU ARMv9 SME2 参考引擎**：
  - `src/mc5_engine.cpp`（编译产物仅 ~380 KB 单文件），无需 Hexagon NPU 库即可在 ARMv9 Linux 环境独立运行。

---

## OnePlus 15（SM8850）真机实测数据

以下 `mc5_hybrid` 数据均在**大核 `cpu6..7` 100% 空闲**、DSP 仅占 `779.9 MB` 的真机条件下测得：

| 测试场景 | 模型与配置 | 实测速度 | 内存 (`VmRSS`) | 备注 |
| :--- | :--- | :--- | :--- | :--- |
| **Q4 Prefill（`B=2048`，全驻留 / 4G / 2.8G）** | `q4`（推荐）, `kv=q8` | **601.7 / 493.1 / 413.9 tok/s** | 6.83 / 4.18 / 2.97 GB | 分别锁 `27/16/11` 层；全驻留首字 `0.57s`、解码 `22.5 tok/s` |
| **Pi Agent 首轮（1.7K 系统头 + 工具）** | `q4`, `kv=q8`, `--ram-mb 2800` | **353–389 tok/s** Prefill | 2.97 GB | 回答自然准确，无幻觉无复读 |
| **Pi Agent 次轮（工具调用，HTTP）** | `q4`, `kv=q8`, `--spec ngram` | 整轮 **3.04 s**（`pp=18`） | 2.97 GB | **99.0% KV 前缀命中**（`1730/1748`），正确调用 `bash` |
| **长代码生成（1023 tok 快排）** | `q4`, `kv=q8`, `--spec ngram` | **18.4 tok/s** | 2.97 GB 常驻 | 3 版本代码 + 复杂度表，零复读（比 `q3` 快 40%） |
| **代码改写（HTTP，130 tok，冷页缓存）** | `q4`, `kv=q8`, `--spec ngram` | **23.3 tok/s** | 2.94 GB 常驻 | 待机卸载后 **2.69 s** 透明自动重载 |
| **Prefill 吞吐上限（2.3K 代码 + 中文）** | `q2_rht`, `--exp-mass 0.85` | **875.6 tok/s** | 3.68 GB | 极速吞吐基准（`B=3072` 满 top-16：**811.9 tok/s**） |
| **投机解码吞吐上限（代码改写）** | `q2_rht` / `q25`, `-k 15` | **80.0 / 62.4 tok/s** | 3.52–3.74 GB | CLI（接受率 95.3%）/ HTTP SSE 峰值基准 |
| **16.8K 源码“大海捞针”（`ctx=128K`）** | `q25`, `--kv-type q8q4` | **374.9 / 9.96 tok/s** | 2.78→3.52 GB | **100% 精确召回** (`ORION-8492-DELTA`) |
| **常驻服务待机态（`ctx=128K`）** | `q4`, `--idle-unload 180` | **0.0% CPU / 0% GPU** | **5–40 MB**（0 MB DSP） | `cpus=0-5`，下次聊天 **2.69 s** 自动重载 |

### `Q4` 模型 `--ram-mb` 分档内存与速度实测

`minicpm5_v2_q4.mc5`（全 `Q4_ROW + RHT`，27 层专家约 `6.85 GB`）在清掉文件页缓存（冷启动同条件、`kv=q8`、`threads=6`、`cpus=0-5`）下的四档实测对比：

| 档位 (`--ram-mb`) | 锁定专家层数 | 冷加载耗时 | 2048-tok Prefill | 短输入首字 (`17 tok`) | 256-tok 解码 (`写个快排`) | `VmRSS`（启动 → 解码） | 含 DSP 总物理占用 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`2800`（默认稳妥）** | `11/27` (`2.79 GB`) | `2.81 s` | `413.9 tok/s` (`4.95s`) | `1.57 s` | `17.58 tok/s` | `2.97 → 5.91 GB` | `~3.75 → 6.69 GB` |
| **`4000`（高性价比）** | `16/27` (`4.06 GB`) | `3.56 s` | **`493.1 tok/s`** (`4.15s`, **+19%**) | `1.09 s` | **`20.66 tok/s`** (**+18%**) | `4.18 → 6.38 GB` | `~4.96 → 7.16 GB` |
| **`5000`（5G 档）** | `20/27` (`5.07 GB`) | `4.13 s` | `508.4 tok/s` (`4.03s`, +23%) | `0.93 s` | `21.35 tok/s` (+21%) | `5.14 → 6.66 GB` | `~5.92 → 7.44 GB` |
| **`7000`（全占 27L）** | `27/27` (`6.85 GB`) | `5.33 s` | **`601.7 tok/s`** (`3.40s`, **+45%**) | **`0.57 s`** (**2.8× 更快**) | **`22.46 tok/s`** (**+28%**) | `6.83 → 6.73 GB` | `~7.61 GB` |

- **选档结论**：
  - **`2800`（默认）**：冷唤醒最快（`2.8s`），对后台 App 影响最小，适合日常手机常驻；
  - **`4000`**：每 GB 内存的提速收益最高（Prefill `+19%`、Decode `+18%`），且在 16 GB 手机上不触发 zRAM 换页；
  - **`7000`（全驻留）**：27/27 层全锁进内存，权重重排耗时（`1.21s`）完全掩藏在 HTP0 计算（`1.39s`）背后，Prefill 跃升至 **`601.7 tok/s`**、首字仅 **`0.57s`**；但在 16 GB 手机上总占用 `~7.6 GB` 会轻触约 `~200 MB` zRAM 并更容易挤掉后台 App（不过开启 `--idle-unload 180` 后停聊 3 分钟仍会全部卸载归零）。

更多细节（含量化质量 A/B 对照、Claude Code 26K–28K 压力实测与功耗/温控遥测）见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

---

## 如何获取可用模型文件

> **本仓库不包含模型权重文件。** SnapMoE 使用带 **QuaRot 随机哈达玛旋转（RHT）** 的零子缩放 **MC5 v2（`.mc5`）** 格式，通过仓库自带的 `gguf_to_mc5` 工具从标准 **MiniCPM5-15B-A2.5B GGUF** 直接转换获得。

### 第一步：下载上游 MiniCPM5-15B-A2.5B GGUF 模型

`gguf_to_mc5` 支持读取包含 `F32`、`F16`、`Q6_K`、`Q4_K`（如 `Q4_K_M`）张量的标准 GGUF 文件：

- **方式 A — 直接下载 GGUF（最省事）**：
  从 HuggingFace 或 ModelScope（国内推荐）下载 `MiniCPM5-15B-A2.5B` 的 `Q4_K_M`（约 9.5 GB）或 `Q6_K` / `F16` GGUF：
  ```bash
  mkdir -p models

  # HuggingFace
  pip install -U huggingface_hub
  hf download openbmb/MiniCPM5-15B-A2.5B-GGUF MiniCPM5-15B-A2.5B-Q4_K_M.gguf --local-dir ./models

  # 或 ModelScope（国内高速）
  pip install -U modelscope
  modelscope download --model OpenBMB/MiniCPM5-15B-A2.5B-GGUF MiniCPM5-15B-A2.5B-Q4_K_M.gguf --local_dir ./models
  ```
- **方式 B — 从官方 SafeTensors 自行转 GGUF**：
  下载官方 `OpenBMB/MiniCPM5-15B-A2.5B` SafeTensors 权重后，用 `llama.cpp` 转为 `F16` GGUF（可避免二次量化损失）：
  ```bash
  python3 /path/to/llama.cpp/convert_hf_to_gguf.py ./MiniCPM5-15B-A2.5B \
      --outfile ./models/minicpm5-15b-a2.5b-f16.gguf --outtype f16
  ```

### 第二步：编译转换器并打包为 `.mc5`

```bash
make converter

# 推荐代码/Agent 质量首选（~7.4 GB）：全 Q4_ROW + RHT（cos=0.9941）
# 无 2-bit 专家复读/幻觉退化，且 Q4_ROW 解码反而比 q3 快 ~40%
./build/gguf_to_mc5 ./models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf ./models/minicpm5_v2_q4.mc5 --preset q4 --rht --threads 8

# 较省空间可用版（~5.7 GB）：Q4 dense + Q3_ROW 专家 + RHT（cos=0.9797）
./build/gguf_to_mc5 ./models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf ./models/minicpm5_v2_q3.mc5 --preset q3 --rht --threads 8

# 极速压测版（~4.0 GB）：Q4 dense + Q2+RHT 专家（仅供峰值吞吐测试，复杂代码易复读）
./build/gguf_to_mc5 ./models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf ./models/minicpm5_v2_q2_rht.mc5 --preset q2 --rht --threads 8
```

全部 5 档量化预设（`q4`、`q3`、`q25h`、`q25`、`q2`）与二进制布局详解见 [docs/MODELS.md](docs/MODELS.md)。

---

## 快速开始

### 1. 编译
```bash
# 宿主机编译 GGUF->MC5 转换器（任意 Linux x86_64/ARM64 均可）
make converter

# 编译纯 CPU ARMv9 SME2+I8MM 参考引擎（Linux ARMv9 / chroot）
make cpu

# 交叉编译 Android Hexagon v81 NPU 混合引擎（需 Android NDK + ggml Hexagon 运行库）
make hybrid \
    NDK_LLVM=/path/to/android-ndk/toolchains/llvm/prebuilt/linux-x86_64 \
    GGML_INC=/path/to/ggml/include \
    GGML_LIB=/path/to/ggml-hexagon/lib
```
完整依赖获取、Hexagon `.so` 推送与 Magisk 开机自启部署说明见 [docs/BUILD_AND_DEPLOY.md](docs/BUILD_AND_DEPLOY.md)。

### 2. 启动 HTTP 服务并接入客户端
```bash
# 前台启动 NPU-First HTTP 服务（127.0.0.1:18080，128K 懒分配 q8 KV，N-gram 投机解码）
MODEL_PATH=/data/local/tmp/snapmoe/models/minicpm5_v2_q4.mc5 ./scripts/serve_hybrid.sh

# 接入 Anthropic 兼容客户端（如短时测试 Claude Code）
export ANTHROPIC_BASE_URL=http://127.0.0.1:18080
export ANTHROPIC_API_KEY=local-snapmoe
claude --model minicpm5-15b-a2.5b

# 接入 OpenAI 兼容客户端（建议填 127.0.0.1 而非 localhost，避免 IPv6 ::1 差异）
export OPENAI_BASE_URL=http://127.0.0.1:18080/v1
export OPENAI_API_KEY=local-snapmoe
```

### 3. 可选：Root 手机 Magisk `service.d` 常驻管理
部署完成后可通过 `./scripts/mc5ctl.sh` 一键管理：
```bash
./scripts/mc5ctl.sh status   # 查看 PID、VmRSS、绑核（0-5）与 /health 状态
./scripts/mc5ctl.sh restart  # 修改 /data/adb/mc5/config.env 后重启
./scripts/mc5ctl.sh logs     # 查看服务日志
./scripts/mc5ctl.sh stop     # 暂停常驻与开机自启
```

---

## 文档导航

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — NPU-First 架构设计、HTP0 融合计算图、128K `q8` 懒分配 KV 与动态槽位池、防驱逐调度
- [docs/MODELS.md](docs/MODELS.md) — MiniCPM5-15B-A2.5B 模型获取、`gguf_to_mc5` 转换命令与预设对比
- [docs/BUILD_AND_DEPLOY.md](docs/BUILD_AND_DEPLOY.md) — 编译构建、Hexagon 依赖配置与 Magisk 常驻服务部署
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — OnePlus 15 真机全量实测基准、Claude Code 温控实况与资源遥测
- [AGENTS.md](AGENTS.md) — 面向 AI Agent 与贡献者的工程约束与避坑指南

---

## 开源协议

[MIT](LICENSE)
