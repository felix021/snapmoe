# SnapMoE

[English](README.md) | [中文](README_CN.md)

> **面向骁龙旗舰手机的极简 NPU-First MoE 推理引擎 — 支持 MiniCPM5-15B-A2.5B（最高 875 tok/s Prefill、128K 懒分配量化 KV、真机跑通 Pi Agent / Claude Code）与 Qwen4-35B-A3B（严格 ≤ 4 GB 物理内存运行 35B MoE，214 tok/s Prefill、15.6–25.6 tok/s 投机解码）。**

SnapMoE 是一个轻量、零框架臃肿的独立 C++17/C++20 推理引擎，用于在骁龙旗舰 Android 手机（实测机型：**OnePlus 15 / SM8850**：Oryon Gen 3 CPU + Hexagon v81 HMX NPU + Adreno 840 GPU）上直接运行稀疏混合专家大模型。

> **真实可用性与手机散热说明**
> 在切到 **`Q4_ROW + RHT`**（`cos=0.9941`）权重、默认 **`Q8_0` KV 缓存**，并补齐**公共静态优先 Prompt 规范化（`src/claude_prompt_norm.h`）+ 动态多槽 KV 池（实测多轮前缀复用率 `95.7%–99.0%`）**后，本项目**已经可以在 OnePlus 15 上真正跑通 Pi Coding Agent 等本地编码代理**——回答连贯准确、工具调用正常、无复读循环，空闲 3 分钟后自动卸载至 `5–40 MB` 内存与 `0 MB` DSP，下次请求约 `2.7s` 透明唤醒。
> - **实际适用场景**：真实多轮 **Pi Coding Agent** 轻量编码对话、离线代码生成与单文件修改、短时工具调用、移动端 NPU/MoE 推理架构参考与 Demo 演示。
> - **手机散热限制（重要）**：即便 KV 复用率已拉满、回答质量已过关，**日常手机被动散热的物理上限依然存在**——NPU + LPDDR5X 持续推理功耗约 `10–14W`，显著高于被动散热机身 `~4–5W` 的稳态散热能力。短会话、间歇使用体验顺滑；但如果长时间连续跑几十轮重型 Agent 任务（尤其是 26K+ 上下文的 Claude Code），无外接散热（如半导体散热背夹）的裸机仍会显著升温并触发温控降频/高温保护。因此建议将其作为**轻量/离线随身助手、短时应急工具与工程参考**，不建议替代云端进行长时间高强度裸机开发。

---

## 支持的模型列表

| 模型 | 架构规格 | 对应引擎 | 权重格式 | 物理内存占用（`VmRSS + DSP`） | 最大上下文 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **[MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF)** | 28 层（1 Dense + 27 MoE），160 专家 / top-16 + 1 共享，GQA 16:1 | `mc5_hybrid`（NPU+CPU）<br>`mc5_engine`（纯 CPU） | MC5 v2（`.mc5`），由标准 GGUF 转换 | `3.7–7.6 GB`（`--ram-mb` 按档可调） | **128K**（`q8`/`q8q4`/`q4` 懒分配 KV） | **日常常驻 OpenAI / Anthropic HTTP 服务**，Pi Agent / Claude Code 编码代理，零功耗待机 |
| **[Qwen4-35B-A3B EXL3-16GB (2.67 bpw)](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB)** | 40 层混合 MoE（30 GDN + 10 Full-Attn QSA + PLE），256 专家 / top-8，**全量 248K `Q8_0` LM Head**，`KL=0.0388 / Top-1=94.26%` | `qwen4_lamq`（NPU+CPU+HTTP） | 原生无损 EXL3（`mcg`），`scripts/pack_exl3_to_lamq.py` 打包 + `O_DIRECT` PLE | 活跃 **`~4.7–5.1 GB`** / 空闲待机 **`13 MB`（`0 MB` DSP）** | **64K–128K**（`q8q4`/`q4` 懒分配 KV + QSA） | **最高代码与中英双语质量** — 专家零二次量化损失，真机跑通 3 轮 Pi Agent `write`+`bash`，支持 `--idle-unload-sec 300` 自动卸载 |
| **[Qwen4-35B-A3B LookAtMyQuant 3.5–10.6 GB](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB)** | 40 层混合 MoE（30 层 Gated DeltaNet + 10 层 Full-Attn 带原生 QSA 稀疏索引 + 1.6 亿行 PLE），256 专家 / top-8 | `qwen4_lamq`（NPU+CPU+HTTP） | LAMQ SafeTensors + `O_DIRECT` `ple_ngram.bin` + 冷热 Trellis 专家 | **严格 ≤ 4.0 GB**（`4,054–4,083 MB`，`Swap=0`）或 **~5.4 GB**（6 GB 提速档） | **64K–128K**（`q8q4`/`q4` 懒分配 KV + QSA 2,048 封顶） | **极速 35B MoE**（`214 t/s` Prefill、`15.6–25.6 t/s` 投机解码）与严格 `≤ 4 GB` 极限内存档 |
| **[Qwen4-35B-A3B Tarkh-Mobile 96E-Turbo](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)** | 40 层混合 MoE 剪枝至 96 专家（`4.74 GiB` 活跃 + `5.36 GiB` Flash PLE） | `qwen4_hybrid`（NPU+CPU+HTTP） | Tarkh-Mobile GGUF + 可选 `qwen4-dflash2-q4.pack` | `~6–8 GB` | **32K–128K** | 直接加载 GGUF 跑 Qwen4-35B-A3B，自带 OpenAI / Anthropic HTTP 服务（已接入 `claude_prompt_norm.h`） |

> **64K / 128K 上下文内存说明（`qwen4_lamq`）**：KV 缓存（`q8q4 = 8.125 KB/tok`，`q4 = 5.625 KB/tok`）与 QSA 池化索引（`~0.35 KB/tok`）均采用 `mmap` 懒分配（**启动多占 0 MB 物理内存**），且 30/40 层 GDN 状态恒定 `O(1)` 不随长度增长。实际写满 64K / 128K 时 KV+QSA 物理内存分别为 `542 MB / 1,084 MB`（`q8q4`）或 `382 MB / 764 MB`（`q4`）：**严格 4 GB 红线内可轻松覆盖 32K**（写满 64K 需切 `q4` 并压缩冷专家缓存），**写满 64K–128K 建议使用 6 GB 内存档位**。

---

## 核心特性

- **Hexagon v81 HMX NPU 优先流水线**：
  - **MiniCPM5（`mc5_hybrid`）**：常驻 Dense + `F16` Router + `Q4_0` QuaRot RHT（`666.6 MB`）+ 双缓冲乒乓 MoE（`113.2 MB`）= 总计仅 **`779.9 MB / 3,180 MB` DSP 虚存**；单图全融合 Prefill Attention + 跨层流水线 MoE。
  - **Qwen4-35B-A3B（`qwen4_lamq`）**：同时原生支持 LookAtMyQuant（`2,330 MB` DSP）与 **原生无损 EXL3（`src/lamq_exl3.h`，`2,709 MB` DSP 含全量 248K `Q8_0` LM Head）**——bit-exact ARM64 NEON `mcg` 解码（`vpaddq_f16` 7 指令解 8 权重）、**Zero-Weight-Hadamard** 解码 GEMV 与 Prefill 乒乓 MoE、零内存占用 `O_DIRECT` 6.88 GB N-gram PLE（仅占 `3.13 MB` RAM）、3 档自适应 `O_DIRECT` 异步冷专家预取器、**P0 分块 `i8mm` FlashAttention + P1 原生 QSA + P2 共享 Key-Head GDN**，以及 **MiniCPM5 同款空闲自动待机（`--idle-unload-sec 300`，`274 ms` 释放至 `13 MB` RSS / `0 MB` DSP，下次请求 `3.3–5.0s` 透明唤醒）**。
- **高接收率自适应投机解码**：
  - **MiniCPM5**：自适应 N-gram（`--spec ngram --draft-k 15`，代码改写最高 **80.0 tok/s** CLI / **62.4 tok/s** HTTP SSE）与 Self-Speculative 剪枝草稿（`--spec self`）。
  - **Qwen4-35B-A3B（`qwen4_lamq`）**：在线校准成本感知策略 **`LamqDraftPolicy`**（`src/lamq_spec_policy.h`），按 `E[tokens] / verify_ms` 实时仲裁 **单链 DFlash2 / 2-Branch 树状 DFlash2 / 4 桶 Suffix Lookup**（完整支持树感知 PLE、GDN `S_root`、RoPE/Attention 掩码与 Branch B 胜出 KV 压缩），叠加 **Prompt + 历史动态词表注入**（生僻中文与代码符号），代码实测 **`25.57 tok/s`**（相对无投机 **3.03×**）。
- **手机日常友好调度 & 防发热保护**：
  - 全进程工作线程锁定在中核 **`cpu0..5`**，**Prime 大核 `cpu6..7` 100% 留给 Android 前台 UI 与日常 App**。
  - **待机 `0.0%` CPU & 零功耗自动卸载（`--idle-unload 180`）**、周期复读熔断、SSE 客户端断连即停、默认 `--no-gpu` 零 GPU 抢占。
- **零依赖 OpenAI & Anthropic HTTP/SSE 服务 + 共享 Claude Code 动态参数规整模块**：
  - `src/mc5_server.h`（MiniCPM5）、`src/lamq_http_server.h`（`qwen4_lamq`）与 `src/qwen4_http_server.hpp`（`qwen4_hybrid`）共同复用 **[`src/claude_prompt_norm.h`](src/claude_prompt_norm.h)**：自动剥离 Claude Code 每轮变化的 `x-anthropic-billing-header`（`cch=` 哈希）、遵循 Anthropic `cache_control` 静/动态拆分、将易变日期/`<system-reminder>` 行延后至最新 `user` 消息、支持原生 `<tool_call>` JSON/XML 桥接为 OpenAI `tool_calls` 与 Anthropic `tool_use`；配合动态多槽 KV 池（`mc5_hybrid`，**95.7%–99.0% 复用**）与 63 MB 系统提示词递归状态 Checkpoint（`qwen4_lamq`，跨工具轮次/新会话实测 **83.6%+ KV+GDN 复用**）。
- **附带纯 CPU ARMv9 SME2 参考引擎**：
  - `src/mc5_engine.cpp`（~380 KB 单文件），无需 Hexagon NPU 库即可在 ARMv9 Linux 环境独立运行 MiniCPM5。

---

## OnePlus 15（SM8850）真机实测数据

### 1. MiniCPM5-15B-A2.5B（`mc5_hybrid`，大核 `cpu6..7` 100% 空闲，DSP `779.9 MB`）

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

### 2. Qwen4-35B-A3B LookAtMyQuant（`qwen4_lamq`，清页缓存冷测，`KV=q8q4`，DSP `2,330 MB`）

| 测试场景 | 内存档位 (`--cold-cache-mb`) | 实测速度 | 接收率 / 每步产出 | 总物理内存 (`VmRSS + DSP`) | 备注 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1K Prefill（`1,024 tok`）** | **严格 4 GB** (`384–416 MB`) | **214.25 tok/s** | — | **`4,054 MB`** (`Swap=0`) | 相对优化前 `149.2 t/s` 提升 **+43.6%** |
| **数学推理（`--chat`, 256 tok）** | **严格 4 GB** (`384 MB`) | **15.57 tok/s** | `71.4%` (`4.65 tok/step`) | **`4,083 MB`** (`Swap=0`) | 严格 `≤ 4,096 MB`，新版 DFlash2 Policy + Tree + DynVocab |
| **4K Prefill（`4,096 tok`）** | 6 GB (`1792 MB`) | **166.0 tok/s** 冷 / **149–151** 温 | — | `~5.3 GB` (`Swap=0`) | 相对优化前 `117.7 t/s` 提升 **+41.0%**，4.5K 大海捞针精确命中 |
| **8K Prefill（`8,192 tok`, QSA）** | 6 GB (`1792 MB`) | **135.44 tok/s** | — | `~5.4 GB` (`Swap=0`) | 原生 Qwen4 QSA 稀疏注意力（2,048 封顶） |
| **Python 代码生成（`quicksort`）** | 6 GB (`1792 MB`) | **25.57 tok/s** | `76.4%` (`5.79 tok/step`) | `5,378 MB` (`Swap=0`) | 相对旧静态阈值 `18.59 t/s` **+37.5%**，相对无投机 `8.45 t/s` **3.03×** |
| **中文技术问答（`stock` router）** | 6 GB (`1792 MB`) | **10.46 tok/s** | `58.6%` (`2.97 tok/step`) | `5,389 MB` (`Swap=0`) | 相对旧静态阈值 `7.64 t/s` **+36.9%**，`dyn_vocab=35`，`tree=7 (b_wins=1)` |
| **Pi Agent 真机实跑（HTTP SSE, `ctx=64K`）** | 6 GB (`1792 MB`) | **105.9 t/s** pp / **16.6 t/s** dec | `79.5%` (`171/215`) | `5,487 MB` (`Swap=0`) | 原生调用 `write` 工具落盘 `qsort.py`，次轮系统 Checkpoint 复用 **83.6%**（`1335/1596`） |
| **原生无损 EXL3-16GB（2.67 bpw, `stock`）** | **EXL3 (`1024 MB`)** | **125.7–133.8 t/s** 1K pp / **10.41 t/s** 代码 | **`80.0%`**（`5.13 t/step`） | `5.07–5.23 GB`（`Swap=0`，**待机 `13 MB`**） | 64 KB L1D 查表转码 + 就绪优先 Ping-Pong（`--io-threads 8`），全量 248K `Q8_0` LM Head，3 轮 Pi Agent 实测通过，空闲 `274 ms` 卸载至 `0 MB` DSP |

更多细节（含 MiniCPM5 `Q4` `--ram-mb` 四档扫描、Qwen4 投机解码消融与温控遥测）见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

---

## 如何获取这些模型

> **本仓库不包含任何模型权重文件。** 请按需从下方官方/社区上游仓库下载对应模型。

### 1. 获取 MiniCPM5-15B-A2.5B（用于 `mc5_hybrid` / `mc5_engine`）

下载上游 **MiniCPM5-15B-A2.5B GGUF**（支持 `F32` / `F16` / `Q6_K` / `Q4_K_M`），并用仓库自带的 `gguf_to_mc5` 转为带 QuaRot RHT 的 `.mc5` 格式：

```bash
mkdir -p models

# 第一步：下载上游 GGUF（HuggingFace 或国内 ModelScope 二选一）
pip install -U huggingface_hub
hf download openbmb/MiniCPM5-15B-A2.5B-GGUF MiniCPM5-15B-A2.5B-Q4_K_M.gguf --local-dir ./models

# 国内推荐 ModelScope：
# pip install -U modelscope
# modelscope download --model OpenBMB/MiniCPM5-15B-A2.5B-GGUF MiniCPM5-15B-A2.5B-Q4_K_M.gguf --local_dir ./models

# 第二步：编译转换器并打包为 .mc5（推荐全 Q4_ROW + RHT，~7.4 GB，cos=0.9941）
make converter
./build/gguf_to_mc5 ./models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf ./models/minicpm5_v2_q4.mc5 --preset q4 --rht --threads 8
```

### 2. 获取 Qwen4-35B-A3B LookAtMyQuant 3.5–10.6 GB（用于 `qwen4_lamq`）

需要下载主权重目录、Tokenizer GGUF，以及可选的投机解码草稿模型（**强烈推荐 `qwen4-dflash2-q4.pack`，仅 212 MiB，带来 2–3× 解码加速**）：

```bash
mkdir -p models/qwen4-lamq-3.5gb models/qwen4

# 国内加速可先设置镜像环境变量：
# export HF_ENDPOINT=https://hf-mirror.com

# 1. 下载主权重目录（总计 ~10.6 GB：含 6.88 GB ple_ngram.bin + 冷热 Trellis 专家与路由）
hf download shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB \
    --local-dir ./models/qwen4-lamq-3.5gb

# 2. 下载 Tokenizer GGUF + DFlash2 4-bit 草稿模型（212 MiB，推荐）
hf download RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF \
    Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf \
    qwen4-dflash2-q4.pack \
    --local-dir ./models/qwen4

# 3. （可选）51.9 MB 4-bit Eagle-3 草稿模型（如不使用 DFlash2）
hf download shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-drafter \
    --local-dir ./models/qwen4-lamq-drafter
```

### 3. 获取 Qwen4-35B-A3B Tarkh-Mobile 96E-Turbo GGUF（用于 `qwen4_hybrid`）

直接使用上面第 2 步从 `RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF` 下载的 `Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf`（+ 可选 `qwen4-dflash2-q4.pack`），无需任何格式转换。

完整模型说明、5 档 MC5 量化预设与目录结构见 [docs/MODELS.md](docs/MODELS.md)。

---

## 快速开始

### 1. 编译
```bash
# 宿主机编译 GGUF->MC5 转换器（任意 Linux x86_64/ARM64 均可）
make converter

# 编译纯 CPU ARMv9 SME2+I8MM 参考引擎（MiniCPM5）
make cpu

# 交叉编译 Android Hexagon v81 MiniCPM5 混合引擎
make hybrid \
    NDK_LLVM=/path/to/android-ndk/toolchains/llvm/prebuilt/linux-x86_64 \
    GGML_INC=/path/to/ggml/include \
    GGML_LIB=/path/to/ggml-hexagon/lib

# 交叉编译 Android Hexagon v81 Qwen4-35B-A3B 引擎（额外需要 Tarkh quanta_core 头文件）
git clone --depth 1 https://github.com/RubenTorney/tarkh.git third_party/tarkh
make qwen4_lamq qwen4_hybrid \
    NDK_LLVM=/path/to/android-ndk/toolchains/llvm/prebuilt/linux-x86_64 \
    GGML_INC=/path/to/ggml/include \
    GGML_LIB=/path/to/ggml-hexagon/lib \
    QWEN4_INC=third_party/tarkh/quanta_core
```
完整依赖获取、Hexagon `.so` 推送与 Magisk 开机自启部署说明见 [docs/BUILD_AND_DEPLOY.md](docs/BUILD_AND_DEPLOY.md)。

### 2. 启动 MiniCPM5 HTTP 服务并接入客户端
```bash
MODEL_PATH=/data/local/tmp/snapmoe/models/minicpm5_v2_q4.mc5 ./scripts/serve_hybrid.sh

# 接入 Anthropic 兼容客户端（如短时测试 Claude Code）
export ANTHROPIC_BASE_URL=http://127.0.0.1:18080
export ANTHROPIC_API_KEY=local-snapmoe
claude --model minicpm5-15b-a2.5b

# 接入 OpenAI 兼容客户端 / Pi Agent（建议填 127.0.0.1 而非 localhost）
export OPENAI_BASE_URL=http://127.0.0.1:18080/v1
export OPENAI_API_KEY=local-snapmoe
```

### 3. 运行 Qwen4-35B-A3B LAMQ（`qwen4_lamq`）— HTTP 服务或严格 4 GB CLI
```bash
# 启动 OpenAI & Anthropic HTTP/SSE 服务（64K QSA + 系统提示词 Checkpoint，直连 Pi Agent / Claude Code）
LD_LIBRARY_PATH=./lib ADSP_LIBRARY_PATH=./lib ./bin/qwen4_lamq \
    --dir ./models/qwen4-lamq-3.5gb \
    --tok-gguf ./models/qwen4/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf \
    --dflash2 ./models/qwen4/qwen4-dflash2-q4.pack \
    --htp-lib ./lib --router-mode fast --kv-type q8q4 \
    --cold-cache-mb 1792 --mid-cores --threads 6 -c 65536 \
    --serve --host 127.0.0.1 --port 18081 --alias qwen4-35b-a3b

# 严格 <= 4 GB CLI 模式（--cold-cache-mb 384，TotalPhys <= 4,083 MB，Swap=0）
LD_LIBRARY_PATH=./lib ADSP_LIBRARY_PATH=./lib ./bin/qwen4_lamq \
    --dir ./models/qwen4-lamq-3.5gb \
    --tok-gguf ./models/qwen4/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf \
    --dflash2 ./models/qwen4/qwen4-dflash2-q4.pack \
    --htp-lib ./lib --router-mode fast --kv-type q8q4 \
    --cold-cache-mb 384 --threads 6 --chat -n 256 \
    -p "Solve step by step: A train leaves station A at 8:00 AM at 60 km/h..."
```

### 4. 可选：Root 手机 Magisk `service.d` 常驻管理
```bash
./scripts/mc5ctl.sh status   # 查看 PID、VmRSS、绑核（0-5）与 /health 状态
./scripts/mc5ctl.sh restart  # 修改 /data/adb/mc5/config.env 后重启
./scripts/mc5ctl.sh logs     # 查看服务日志
./scripts/mc5ctl.sh stop     # 暂停常驻与开机自启
```

---

## 文档导航

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — NPU-First 架构设计、HTP0 融合计算图、128K `q8`/`q8q4` 懒分配 KV 与动态槽位池、防驱逐调度
- [docs/MODELS.md](docs/MODELS.md) — 支持的模型全表（MiniCPM5 & Qwen4-35B-A3B）、下载命令与 `.mc5` 量化预设对照
- [docs/BUILD_AND_DEPLOY.md](docs/BUILD_AND_DEPLOY.md) — 编译构建（`mc5_hybrid` / `qwen4_lamq` / `qwen4_hybrid`）、Hexagon 依赖与 Magisk 常驻部署
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — OnePlus 15 真机全量实测基准（MiniCPM5 & Qwen4-35B-A3B）与温控遥测
- [AGENTS.md](AGENTS.md) — 面向 AI Agent 与贡献者的工程约束与避坑指南

---

## 开源协议

[MIT](LICENSE)
