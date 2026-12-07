# SnapMoE Makefile — Hexagon NPU-First Hybrid + ARMv9 SME2 CPU + GGUF->MC5 Converter
BUILD_DIR ?= build
SRC_DIR   := src

CXX_STD ?= g++ -std=c++17 -O3 -pthread
CXX_SME ?= clang -x c++ -std=c++17 -march=armv9-a+sme+i8mm+dotprod+fp16 -O3 -pthread

# Android NDK, ggml Hexagon SDK, and optional Tarkh quanta_core paths (override via make variables)
NDK_LLVM       ?= /opt/android-sdk/ndk/28.0.13004108/toolchains/llvm/prebuilt/linux-x86_64
NDK_RES        := $(shell ls -d $(NDK_LLVM)/lib/clang/* 2>/dev/null | head -n 1)
GGML_INC       ?= third_party/npu_inc
GGML_LIB       ?= third_party/npu_libs
CLANG_NEON_INC ?= third_party/clang16_neon
QWEN4_INC      ?= third_party/tarkh_core
NEON_FLAG      := $(if $(wildcard $(CLANG_NEON_INC)/arm_neon.h),-I$(CLANG_NEON_INC),)

ADB     ?= adb
DEV_DIR ?= /data/local/tmp/snapmoe

HEADERS_COMMON := $(SRC_DIR)/mc5_format.h $(SRC_DIR)/mc5_kernels.h $(SRC_DIR)/mc5_attn_i8mm.h $(SRC_DIR)/mc5_server.h $(SRC_DIR)/claude_prompt_norm.h
HEADERS_HYBRID := $(HEADERS_COMMON) $(SRC_DIR)/mc5_htp.h $(SRC_DIR)/mc5_kv.h $(SRC_DIR)/mc5_opencl.h
HEADERS_QWEN4  := $(SRC_DIR)/qwen4_engine_hybrid.h $(SRC_DIR)/qwen4_htp.h $(SRC_DIR)/qwen4_opencl.h $(SRC_DIR)/qwen4_http_server.hpp $(SRC_DIR)/claude_prompt_norm.h $(SRC_DIR)/qwen4_dflash2.hpp
HEADERS_LAMQ   := $(SRC_DIR)/qwen4_lamq_engine.h $(SRC_DIR)/lamq_htp.h $(SRC_DIR)/lamq_drafter.h $(SRC_DIR)/lamq_ple_direct.h $(SRC_DIR)/lamq_expert_prefetch.h $(SRC_DIR)/lamq_codec.h $(SRC_DIR)/lamq_exl3.h $(SRC_DIR)/lamq_safetensors.h $(SRC_DIR)/lamq_spec_policy.h $(SRC_DIR)/lamq_http_server.h $(SRC_DIR)/claude_prompt_norm.h $(SRC_DIR)/mc5_kv.h $(SRC_DIR)/qwen4_dflash2.hpp

.PHONY: all converter cpu hybrid push-hybrid qwen4_hybrid push-qwen4 qwen4_lamq push-lamq exl3-so clean

all: converter cpu

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

converter: $(BUILD_DIR)/gguf_to_mc5
$(BUILD_DIR)/gguf_to_mc5: $(SRC_DIR)/gguf_to_mc5.cpp $(SRC_DIR)/mc5_format.h | $(BUILD_DIR)
	$(CXX_STD) -I$(SRC_DIR) $(SRC_DIR)/gguf_to_mc5.cpp -o $@ -lm

cpu: $(BUILD_DIR)/mc5_engine
$(BUILD_DIR)/mc5_engine: $(SRC_DIR)/mc5_engine.cpp $(HEADERS_COMMON) | $(BUILD_DIR)
	$(CXX_SME) -I$(SRC_DIR) $(SRC_DIR)/mc5_engine.cpp -o $@ -lstdc++ -lm

hybrid: $(BUILD_DIR)/mc5_hybrid
$(BUILD_DIR)/mc5_hybrid: $(SRC_DIR)/mc5_hybrid.cpp $(HEADERS_HYBRID) | $(BUILD_DIR)
	clang -x c++ -std=c++17 --target=aarch64-linux-android35 -march=armv8.6-a+i8mm+dotprod+fp16 \
		$(NEON_FLAG) --sysroot=$(NDK_LLVM)/sysroot -resource-dir=$(NDK_RES) \
		-rtlib=compiler-rt -unwindlib=libunwind -fuse-ld=lld -O3 -Wall -Wno-unused-function \
		-I$(SRC_DIR) -I$(GGML_INC) $(SRC_DIR)/mc5_hybrid.cpp \
		-L$(GGML_LIB) -lggml -lggml-base -lc++_static -lc++abi -ldl -lm \
		-Wl,-rpath,\$$ORIGIN/../lib -o $@

push-hybrid: hybrid
	$(ADB) shell "mkdir -p $(DEV_DIR)/bin"
	$(ADB) push $(BUILD_DIR)/mc5_hybrid $(DEV_DIR)/bin/mc5_hybrid.new
	$(ADB) shell "chmod +x $(DEV_DIR)/bin/mc5_hybrid.new && mv -f $(DEV_DIR)/bin/mc5_hybrid.new $(DEV_DIR)/bin/mc5_hybrid"
	$(ADB) shell "su -c '[ -d /data/adb/mc5/bin ] && cp -f $(DEV_DIR)/bin/mc5_hybrid /data/adb/mc5/bin/mc5_hybrid.new && chmod 755 /data/adb/mc5/bin/mc5_hybrid.new && mv -f /data/adb/mc5/bin/mc5_hybrid.new /data/adb/mc5/bin/mc5_hybrid || true'"

qwen4_hybrid: $(BUILD_DIR)/qwen4_hybrid
$(BUILD_DIR)/qwen4_hybrid: $(SRC_DIR)/qwen4_hybrid.cpp $(HEADERS_QWEN4) | $(BUILD_DIR)
	clang -x c++ -std=c++20 --target=aarch64-linux-android35 -march=armv8.6-a+i8mm+dotprod+fp16 \
		$(NEON_FLAG) --sysroot=$(NDK_LLVM)/sysroot -resource-dir=$(NDK_RES) \
		-rtlib=compiler-rt -unwindlib=libunwind -fuse-ld=lld -O3 -Wall -Wno-unused-function -Wno-unused-variable \
		-I$(SRC_DIR) -I$(QWEN4_INC) -I$(GGML_INC) $(SRC_DIR)/qwen4_hybrid.cpp \
		-L$(GGML_LIB) -lggml -lggml-base -lc++_static -lc++abi -ldl -lm \
		-Wl,-rpath,\$$ORIGIN/../lib -o $@

push-qwen4: qwen4_hybrid
	$(ADB) shell "mkdir -p $(DEV_DIR)/bin"
	$(ADB) push $(BUILD_DIR)/qwen4_hybrid $(DEV_DIR)/bin/qwen4_hybrid.new
	$(ADB) shell "chmod +x $(DEV_DIR)/bin/qwen4_hybrid.new && mv -f $(DEV_DIR)/bin/qwen4_hybrid.new $(DEV_DIR)/bin/qwen4_hybrid"

qwen4_lamq: $(BUILD_DIR)/qwen4_lamq
$(BUILD_DIR)/qwen4_lamq: $(SRC_DIR)/qwen4_lamq.cpp $(HEADERS_LAMQ) | $(BUILD_DIR)
	clang -x c++ -std=c++20 --target=aarch64-linux-android35 -march=armv8.6-a+i8mm+dotprod+fp16 \
		$(NEON_FLAG) --sysroot=$(NDK_LLVM)/sysroot -resource-dir=$(NDK_RES) \
		-rtlib=compiler-rt -unwindlib=libunwind -fuse-ld=lld -O3 -Wall -Wno-unused-function -Wno-unused-variable \
		-I$(SRC_DIR) -I$(QWEN4_INC) -I$(GGML_INC) $(SRC_DIR)/qwen4_lamq.cpp \
		-L$(GGML_LIB) -lggml -lggml-base -lc++_static -lc++abi -ldl -lm \
		-Wl,-rpath,\$$ORIGIN/../lib -o $@

push-lamq: qwen4_lamq
	$(ADB) shell "mkdir -p $(DEV_DIR)/bin"
	$(ADB) push $(BUILD_DIR)/qwen4_lamq $(DEV_DIR)/bin/qwen4_lamq.new
	$(ADB) shell "chmod +x $(DEV_DIR)/bin/qwen4_lamq.new && mv -f $(DEV_DIR)/bin/qwen4_lamq.new $(DEV_DIR)/bin/qwen4_lamq"

exl3-so: $(BUILD_DIR)/libexl3_reconstruct.so
$(BUILD_DIR)/libexl3_reconstruct.so: $(SRC_DIR)/exl3_reconstruct_so.cpp $(SRC_DIR)/lamq_exl3.h $(SRC_DIR)/lamq_codec.h | $(BUILD_DIR)
	g++ -std=c++20 -O3 -fopenmp -shared -fPIC -I$(SRC_DIR) $(SRC_DIR)/exl3_reconstruct_so.cpp -o $@ -lm

clean:
	rm -rf $(BUILD_DIR)
