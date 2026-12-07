# Building & Deploying SnapMoE

---

## 1. Build the GGUF → MC5 Converter (Any Linux Host)

```bash
make converter
# Produces: ./build/gguf_to_mc5
```

Requirements: `g++` (C++17), `pthreads`. Zero third-party libraries.

---

## 2. Build the Pure-CPU ARMv9 SME2+I8MM Engine

On an ARMv9 Linux host / Android Linux chroot with `clang` supporting `+sme+i8mm+dotprod+fp16`:

```bash
make cpu
# Produces: ./build/mc5_engine (~380 KB single binary)
```

Run directly:
```bash
./build/mc5_engine -m ./models/minicpm5_v2_q4.mc5 --serve --port 18080 -c 8192 --threads 6 --spec ngram --draft-k 7
```

---

## 3. Cross-Compile the Hexagon v81 NPU-First Hybrid Engine (`mc5_hybrid`)

### Prerequisites
1. **Android NDK r28+** (LLVM `aarch64-linux-android35` sysroot & `clang` resource dir).
2. **`ggml` Hexagon backend headers & shared libraries** built from `llama.cpp` with Hexagon HTP v81 support (`-DGGML_HEXAGON=ON`):
   - Headers (`GGML_INC`): `ggml.h`, `ggml-backend.h`, `ggml-alloc.h`, `ggml-cpu.h`, `ggml-opt.h`
   - Link libraries (`GGML_LIB`): `libggml.so`, `libggml-base.so`
   - Device runtime libraries (pushed to `<DEV_DIR>/lib/` on Android):
     - `libggml.so`
     - `libggml-base.so`
     - `libggml-cpu.so`
     - `libggml-hexagon.so`
     - `libggml-htp-v81.so` (or matching Hexagon arch skeleton for your SoC)
     - `libggml-opencl.so` (if linked by `libggml.so`)

### Compile & Push
```bash
make hybrid \
    NDK_LLVM=/opt/android-sdk/ndk/28.0.13004108/toolchains/llvm/prebuilt/linux-x86_64 \
    GGML_INC=/path/to/ggml/include \
    GGML_LIB=/path/to/ggml-hexagon/lib

# Push binary atomically to Android
make push-hybrid ADB="adb -s <device-serial>" DEV_DIR=/data/local/tmp/snapmoe
```

### Cross-Compile Qwen4-35B-A3B Engines (`qwen4_lamq` & `qwen4_hybrid`)

Both Qwen4 binaries additionally reuse utility headers (`gguf.hpp`, `bpe.hpp`, `pool.hpp`, `kernels.hpp`, `speculate.hpp`) from upstream [Tarkh `quanta_core`](https://github.com/RubenTorney/tarkh) (note: SnapMoE's enhanced `src/qwen4_dflash2.hpp` with Dynamic Vocab + 2-Branch Tree takes precedence via `-Isrc`):

```bash
git clone --depth 1 https://github.com/RubenTorney/tarkh.git third_party/tarkh

make qwen4_lamq qwen4_hybrid exl3-so \
    NDK_LLVM=/opt/android-sdk/ndk/28.0.13004108/toolchains/llvm/prebuilt/linux-x86_64 \
    GGML_INC=/path/to/ggml/include \
    GGML_LIB=/path/to/ggml-hexagon/lib \
    QWEN4_INC=third_party/tarkh/quanta_core

# Push atomically to Android
make push-lamq  ADB="adb -s <device-serial>" DEV_DIR=/data/local/tmp/snapmoe
make push-qwen4 ADB="adb -s <device-serial>" DEV_DIR=/data/local/tmp/snapmoe
```

### Launching Qwen4-35B-A3B (`qwen4_lamq`) HTTP Server with Idle Auto-Standby

```bash
# Supports BOTH LookAtMyQuant 3.5-10.6GB AND Native Lossless EXL3-16GB (`--router-mode stock`)!
# --idle-unload-sec 300 automatically frees weights + Hexagon CDSP DMA after 5 min idle (~144 MB RSS, 0 MB DSP)
# and transparently reloads in ~3.3s on the next chat request!
LD_LIBRARY_PATH=./lib ./bin/qwen4_lamq \
    --dir ./models/qwen4-exl3-16gb-packed \
    --tok-gguf ./models/qwen4/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf \
    --dflash2 ./models/qwen4/qwen4-dflash2-q4.pack \
    --htp-lib ./lib --cache ./exl3_dense_q4.bin \
    --router-mode stock --kv-type q8q4 --cold-cache-mb 1024 \
    --mid-cores --threads 6 -c 65536 \
    --serve --host 127.0.0.1 --port 18081 --alias qwen4-35b-a3b \
    --idle-unload-sec 300
```

### Foreground Launch
```bash
ADB="adb -s <device-serial>" \
DEV_DIR=/data/local/tmp/snapmoe \
MODEL_PATH=/data/local/tmp/snapmoe/models/minicpm5_v2_q4.mc5 \
./scripts/serve_hybrid.sh --port 18080 --ctx 131072 --kv-type q8 --kv-slots 4 --kv-max-mb 1536 --ram-mb 2800 --idle-unload 180
```

---

## 4. Persistent Boot Auto-Start on Rooted Android (Magisk `service.d`)

Installing the runtime under `/data/adb/mc5/` (~42 MB) makes the daemon immune to `/data/local/tmp` cleanup and starts automatically on every reboot:

```bash
# 1. Create permanent runtime directory on Android and copy binary + Hexagon libs
adb shell "su -c 'mkdir -p /data/adb/mc5/bin /data/adb/mc5/lib /data/adb/mc5/models'"
adb push build/mc5_hybrid /data/local/tmp/mc5_hybrid
adb shell "su -c 'mv /data/local/tmp/mc5_hybrid /data/adb/mc5/bin/mc5_hybrid && chmod 755 /data/adb/mc5/bin/mc5_hybrid'"
# Copy libggml*.so and libggml-htp-v81.so into /data/adb/mc5/lib/

# 2. Install boot script, watchdog supervisor, and config
adb push scripts/android/mc5_service.sh /data/local/tmp/
adb push scripts/android/mc5_supervisor.sh /data/local/tmp/
adb push scripts/android/config.env.example /data/local/tmp/
adb shell "su -c '
  mv /data/local/tmp/mc5_service.sh /data/adb/service.d/mc5_server.sh
  mv /data/local/tmp/mc5_supervisor.sh /data/adb/mc5/mc5_supervisor.sh
  mv /data/local/tmp/config.env.example /data/adb/mc5/config.env
  chmod 755 /data/adb/service.d/mc5_server.sh /data/adb/mc5/mc5_supervisor.sh
  chmod 644 /data/adb/mc5/config.env
'"

# 3. Edit /data/adb/mc5/config.env to point MODEL= to your .mc5 path, then start:
./scripts/mc5ctl.sh start
./scripts/mc5ctl.sh status
```

### Connecting Clients
- **Claude Code (Anthropic API)**:
  ```bash
  export ANTHROPIC_BASE_URL=http://127.0.0.1:18080
  export ANTHROPIC_API_KEY=local-snapmoe
  claude --model minicpm5-15b-a2.5b
  ```
- **OpenAI-Compatible Clients / Pi Agent**:
  - Base URL: `http://127.0.0.1:18080/v1` (use `127.0.0.1`, not `localhost`, to avoid IPv6 `::1` mismatches)
  - Model ID: `minicpm5-15b-a2.5b`
  - API Key: any non-empty string
- **LAN / Cross-Device Access**: Change `HOST=0.0.0.0` in `/data/adb/mc5/config.env` (or forward port `18080` via `adb forward tcp:18080 tcp:18080` / SSH tunnel) and run `./scripts/mc5ctl.sh restart`.
