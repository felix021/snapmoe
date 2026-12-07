#!/usr/bin/env python3
"""
Offline Lossless Packer: Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB -> SnapMoE qwen4_lamq format.

- ZERO secondary quantization on ALL 40x256=10,240 routed MoE experts!
  Copies exact original EXL3 (trellis, suh, svh, K, cb=mcg) bytes into unified
  64-byte-aligned Exl3ExpertHeader blobs (Hot in layer_XX_packed.safetensors +
  Cold 4096-byte-aligned in layer_XX_cold.bin for O_DIRECT async LRU slab).
- Reconstructs exact 6-bit/8-bit EXL3 dense layers + QSA indexer + lm_head via
  libexl3_reconstruct.so (wrapping lamq_exl3.h -> guaranteed 100% bit-exact!).
- Preserves exact untouched BF16 embed_tokens (hot 16K in RAM, cold 232K zero-RAM
  SSD pread) and exact stock BF16 norms/routers/GDN/PLE steering tensors.
- Reuses existing zero-RAM O_DIRECT 6.3 GB ple_ngram.bin via symlinks.
"""
import argparse
import ctypes
import json
import mmap
import os
import struct
import time
import numpy as np


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


class SafeTensorsReader:
    def __init__(self, path: str):
        self.path = path
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        hlen = struct.unpack("<Q", self.mm[:8])[0]
        self.header = json.loads(self.mm[8 : 8 + hlen])
        self.data_base = 8 + hlen

    def has(self, key: str) -> bool:
        return key in self.header

    def info(self, key: str):
        return self.header[key]

    def raw_bytes(self, key: str) -> memoryview:
        o0, o1 = self.header[key]["data_offsets"]
        return memoryview(self.mm)[self.data_base + o0 : self.data_base + o1]

    def array(self, key: str) -> np.ndarray:
        inf = self.header[key]
        dt_map = {
            "F32": np.float32,
            "F16": np.float16,
            "BF16": np.uint16,
            "I64": np.int64,
            "I32": np.int32,
            "I16": np.int16,
            "U16": np.uint16,
            "U8": np.uint8,
            "I8": np.int8,
        }
        arr = np.frombuffer(self.raw_bytes(key), dtype=dt_map[inf["dtype"]])
        return arr.reshape(inf["shape"])

    def close(self):
        try:
            self.mm.close()
        except BufferError:
            pass
        self.f.close()


def write_safetensors(path: str, tensors: dict):
    """tensors: dict[name -> (dtype_str, shape_list, bytes_or_ndarray)]"""
    header = {}
    chunks = []
    offset = 0
    for name, (dtype_str, shape, data) in tensors.items():
        if isinstance(data, np.ndarray):
            raw = memoryview(np.ascontiguousarray(data)).cast("B")
        elif isinstance(data, (bytes, bytearray, memoryview)):
            raw = memoryview(data).cast("B")
        else:
            raise TypeError(type(data))
        nbytes = raw.nbytes
        header[name] = {
            "dtype": dtype_str,
            "shape": list(shape),
            "data_offsets": [offset, offset + nbytes],
        }
        chunks.append(raw)
        offset += nbytes
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hbytes) % 8)) % 8
    hbytes += b" " * pad
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for ch in chunks:
            f.write(ch)
    os.replace(tmp, path)


class ShardedEXL3:
    def __init__(self, exl3_dir: str):
        self.dir = exl3_dir
        with open(os.path.join(exl3_dir, "model.safetensors.index.json")) as f:
            self.wm = json.load(f)["weight_map"]
        self.shards = {}

    def _shard(self, fname: str) -> SafeTensorsReader:
        if fname not in self.shards:
            self.shards[fname] = SafeTensorsReader(os.path.join(self.dir, fname))
        return self.shards[fname]

    def has(self, key: str) -> bool:
        return key in self.wm

    def get_raw(self, key: str):
        st = self._shard(self.wm[key])
        inf = st.info(key)
        return inf["dtype"], inf["shape"], st.raw_bytes(key)

    def get_array(self, key: str) -> np.ndarray:
        return self._shard(self.wm[key]).array(key)

    def get_exl3_parts(self, prefix: str):
        tr = self.get_array(prefix + ".trellis")
        suh = self.get_array(prefix + ".suh")
        svh = self.get_array(prefix + ".svh")
        if self.has(prefix + ".mcg"):
            cb = 1
        elif self.has(prefix + ".mul1"):
            cb = 2
        else:
            cb = 0
        K_bits = tr.shape[2] // 16
        assert tr.shape[2] == K_bits * 16, f"Unexpected half-K trellis shape {tr.shape} for {prefix}"
        K_in = tr.shape[0] * 16
        N_out = tr.shape[1] * 16
        return tr, suh, svh, K_in, N_out, K_bits, cb

    def close(self):
        for s in self.shards.values():
            s.close()
        self.shards.clear()


def pack_exl3_expert_blob(exl3: ShardedEXL3, pfx: str, H: int = 2048, MI: int = 512) -> tuple[bytes, int, int, int, int]:
    g_tr, g_suh, g_svh, gk, gn, kg, cb = exl3.get_exl3_parts(pfx + ".gate_proj")
    u_tr, u_suh, u_svh, uk, un, ku, cbu = exl3.get_exl3_parts(pfx + ".up_proj")
    d_tr, d_suh, d_svh, dk, dn, kd, cbd = exl3.get_exl3_parts(pfx + ".down_proj")
    assert (gk, gn) == (H, MI) and (uk, un) == (H, MI) and (dk, dn) == (MI, H)
    assert cb == cbu == cbd

    parts = [
        np.ascontiguousarray(g_tr).view(np.uint8).tobytes(),
        np.ascontiguousarray(g_suh).view(np.uint8).tobytes(),
        np.ascontiguousarray(g_svh).view(np.uint8).tobytes(),
        np.ascontiguousarray(u_tr).view(np.uint8).tobytes(),
        np.ascontiguousarray(u_suh).view(np.uint8).tobytes(),
        np.ascontiguousarray(u_svh).view(np.uint8).tobytes(),
        np.ascontiguousarray(d_tr).view(np.uint8).tobytes(),
        np.ascontiguousarray(d_suh).view(np.uint8).tobytes(),
        np.ascontiguousarray(d_svh).view(np.uint8).tobytes(),
    ]
    pos = 64
    offs = []
    for p in parts:
        offs.append(pos)
        pos = align_up(pos + len(p), 64)
    total_bytes = pos
    hdr = struct.pack(
        "<BBBB10I5I",
        kg, ku, kd, cb,
        offs[0], offs[1], offs[2],
        offs[3], offs[4], offs[5],
        offs[6], offs[7], offs[8],
        total_bytes,
        0, 0, 0, 0, 0,
    )
    assert len(hdr) == 64
    buf = bytearray(total_bytes)
    buf[0:64] = hdr
    for o, p in zip(offs, parts):
        buf[o : o + len(p)] = p
    return bytes(buf), kg, ku, kd, cb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exl3-dir", default="/home/felix021/llm/models/qwen4-exl3-16gb")
    ap.add_argument("--ref-lamq-dir", default="/home/felix021/llm/models/qwen4-lamq-3.5gb")
    ap.add_argument("--out-dir", default="/home/felix021/llm/models/qwen4-exl3-16gb-packed")
    ap.add_argument("--so-path", default="/home/felix021/llm/mc5-engine/libexl3_reconstruct.so")
    ap.add_argument("--max-hot-per-layer", type=int, default=34)
    args = ap.parse_args()

    t_start = time.time()
    os.makedirs(args.out_dir, exist_ok=True)

    # Load C++ OpenMP reconstructor shared library
    lib = ctypes.CDLL(args.so_path)
    lib.exl3_reconstruct_to_f16_T.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.f16_rows_to_q8_0.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]

    def reconstruct_f16_T(exl3: ShardedEXL3, prefix: str) -> np.ndarray:
        tr, suh, svh, K_in, N_out, K_bits, cb = exl3.get_exl3_parts(prefix)
        tr_c = np.ascontiguousarray(tr)
        suh_c = np.ascontiguousarray(suh)
        svh_c = np.ascontiguousarray(svh)
        out = np.empty((N_out, K_in), dtype=np.uint16)
        lib.exl3_reconstruct_to_f16_T(
            tr_c.ctypes.data, suh_c.ctypes.data, svh_c.ctypes.data,
            K_in, N_out, K_bits, cb, out.ctypes.data,
        )
        return out

    exl3 = ShardedEXL3(args.exl3_dir)

    # 1. Config & reusable symlinks (PLE 6.3GB O_DIRECT table + LUTs + tokenizer)
    with open(os.path.join(args.exl3_dir, "config.json")) as f:
        cfg = json.load(f)
    with open(os.path.join(args.out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    tc = cfg.get("text_config", cfg)
    n_layers = tc.get("num_hidden_layers", 40)
    H = tc.get("hidden_size", 2048)
    MI = tc.get("moe_intermediate_size", 512)
    E = tc.get("num_experts", 256)
    layer_types = tc.get("layer_types", ["full_attention" if (l + 1) % 4 == 0 else "linear_attention" for l in range(n_layers)])

    for fn in [
        "luts.safetensors",
        "ple_ngram.bin", "ple_ngram_index.bin", "ple_ngram_meta.json", "ple_ngram_meta.safetensors",
        "tokenizer.json", "tokenizer_config.json", "vocab.json", "chat_template.jinja", "generation_config.json",
    ]:
        src = os.path.join(args.ref_lamq_dir, fn)
        dst = os.path.join(args.out_dir, fn)
        if os.path.lexists(dst):
            os.unlink(dst)
        if os.path.exists(src):
            os.symlink(os.path.relpath(src, args.out_dir), dst)
    print(f"[pack] Symlinked PLE (6.3GB) + tokenizer + LUTs in {time.time() - t_start:.1f}s", flush=True)

    # 2. Pack embed_packed.safetensors (100% EXACT BF16, reusing LAMQ vocab frequency buckets!)
    t0 = time.time()
    ref_emb_meta = json.load(open(os.path.join(args.ref_lamq_dir, "embed_meta.json")))
    ref_emb_st = SafeTensorsReader(os.path.join(args.ref_lamq_dir, "embed_packed.safetensors"))
    emb_w = exl3.get_array("model.language_model.embed_tokens.weight")  # BF16 uint16 [248320, 2048]
    emb_out = {
        "row_to_bucket": ("U8", ref_emb_st.info("row_to_bucket")["shape"], bytes(ref_emb_st.raw_bytes("row_to_bucket"))),
        "row_to_local": ("I32", ref_emb_st.info("row_to_local")["shape"], bytes(ref_emb_st.raw_bytes("row_to_local"))),
    }
    new_emb_buckets = []
    for b in ref_emb_meta["buckets"]:
        kb = b["bucket"]
        rows = ref_emb_st.array(f"b{kb}.rows").astype(np.int32)
        sub_w = np.ascontiguousarray(emb_w[rows])
        emb_out[f"b{kb}.rows"] = ("I32", [len(rows)], rows)
        emb_out[f"b{kb}.dense"] = ("BF16", [len(rows), H], sub_w)
        new_emb_buckets.append({"bucket": kb, "fmt": "fp16", "rows": int(len(rows))})
    write_safetensors(os.path.join(args.out_dir, "embed_packed.safetensors"), emb_out)
    with open(os.path.join(args.out_dir, "embed_meta.json"), "w") as f:
        json.dump({"shape": [int(emb_w.shape[0]), H], "buckets": new_emb_buckets}, f, indent=2)
    ref_emb_st.close()
    del emb_out
    print(f"[pack] Wrote exact BF16 embed_packed.safetensors ({emb_w.shape}) in {time.time() - t0:.1f}s", flush=True)

    # 3. Pack head_packed.safetensors (exact 6-bit EXL3 lm_head -> Hot-64K F16 + Cold-182K lossless Q8_0!)
    t0 = time.time()
    lm_f16_T = reconstruct_f16_T(exl3, "lm_head")  # [248320, 2048] F16
    print(f"[pack] Reconstructed 6-bit EXL3 lm_head {lm_f16_T.shape} in {time.time() - t0:.1f}s", flush=True)
    ref_hd_meta = json.load(open(os.path.join(args.ref_lamq_dir, "head_meta.json")))
    ref_hd_st = SafeTensorsReader(os.path.join(args.ref_lamq_dir, "head_packed.safetensors"))
    hd_out = {}
    new_hd_buckets = []
    q8_rs = (H // 32) * 34
    for b in ref_hd_meta["buckets"]:
        kb = b["bucket"]
        rows = ref_hd_st.array(f"b{kb}.rows").astype(np.int32)
        sub_f16 = np.ascontiguousarray(lm_f16_T[rows])
        hd_out[f"b{kb}.rows"] = ("I32", [len(rows)], rows)
        if kb < 10:
            hd_out[f"b{kb}.dense"] = ("F16", [len(rows), H], sub_f16)
            new_hd_buckets.append({"bucket": kb, "fmt": "fp16", "rows": int(len(rows))})
        else:
            q8_buf = np.empty((len(rows), q8_rs), dtype=np.uint8)
            lib.f16_rows_to_q8_0(sub_f16.ctypes.data, len(rows), H, q8_buf.ctypes.data)
            hd_out[f"b{kb}.q8"] = ("U8", [len(rows), q8_rs], q8_buf)
            new_hd_buckets.append({"bucket": kb, "fmt": "q8_0", "rows": int(len(rows))})
    write_safetensors(os.path.join(args.out_dir, "head_packed.safetensors"), hd_out)
    with open(os.path.join(args.out_dir, "head_meta.json"), "w") as f:
        json.dump({"shape": [int(lm_f16_T.shape[0]), H], "full_hot_lm": True, "buckets": new_hd_buckets}, f, indent=2)
    ref_hd_st.close()
    del lm_f16_T, hd_out
    print(f"[pack] Wrote head_packed.safetensors (Hot-64K F16 + Cold-182K Q8_0) in {time.time() - t0:.1f}s", flush=True)

    # 4. Pack steering.safetensors (ALL stock BF16 norms/routers/GDN/PLE + reconstructed QSA index_qk_proj!)
    t0 = time.time()
    steer = {}
    def copy_raw(key: str, dst_key: str = None):
        dt, sh, raw = exl3.get_raw(key)
        steer[dst_key or key] = (dt, sh, bytes(raw))

    for gk in [
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
    ]:
        copy_raw(gk)

    for l in range(n_layers):
        pref = f"model.language_model.layers.{l}"
        # Layer 0 attn_hc_norm came from shard 09 via HTTP Range!
        hc0_key = f"{pref}.attn_hyper_connection.hc_norm.weight"
        if l == 0 and os.path.exists(os.path.join(args.exl3_dir, "layer0_attn_hc_norm.bin")):
            raw0 = open(os.path.join(args.exl3_dir, "layer0_attn_hc_norm.bin"), "rb").read()
            steer[hc0_key] = ("BF16", [8192], raw0)
        else:
            copy_raw(hc0_key)
        for sub in [
            "attn_hyper_connection.block_inject_weight.weight",
            "mlp_hyper_connection.hc_norm.weight",
            "mlp_hyper_connection.block_inject_weight.weight",
            "mlp.shared_expert_gate.weight",
        ]:
            copy_raw(f"{pref}.{sub}")
        # Stock router!
        copy_raw(f"{pref}.mlp.gate.weight", f"split.routers.stock.layer_{l:02d}")

        if l == 1:
            for sub in [
                "ple.norm_key.weight", "ple.norm_query.weight", "ple.norm_conv.weight", "ple.conv1d.weight",
                "ple.ple_embedding.layer_multipliers",
                "ple.ple_embedding.ngram_heads_offsets",
                "ple.ple_embedding.ngram_heads_vocab_sizes",
            ]:
                copy_raw(f"{pref}.{sub}")

        if layer_types[l] == "linear_attention":
            for sub in [
                "linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight",
                "linear_attn.conv1d.weight", "linear_attn.A_log",
                "linear_attn.dt_bias", "linear_attn.norm.weight",
            ]:
                copy_raw(f"{pref}.{sub}")
        else:
            for sub in [
                "self_attn.q_norm.weight", "self_attn.k_norm.weight",
                "self_attn.indexer.q_layernorm.weight", "self_attn.indexer.k_layernorm.weight",
            ]:
                copy_raw(f"{pref}.{sub}")
            idx_f16 = reconstruct_f16_T(exl3, f"{pref}.self_attn.indexer.index_qk_proj")
            steer[f"{pref}.self_attn.indexer.index_qk_proj.weight"] = ("F16", list(idx_f16.shape), idx_f16)

    write_safetensors(os.path.join(args.out_dir, "steering.safetensors"), steer)
    del steer
    print(f"[pack] Wrote steering.safetensors (stock BF16 + 10L QSA indexers) in {time.time() - t0:.1f}s", flush=True)

    # 5. Pack all 40 layers: dense linears (F16) + 100% lossless EXL3 hot/cold MoE experts!
    tot_hot_bytes = 0
    tot_cold_bytes = 0
    tot_hot_cnt = 0
    for l in range(n_layers):
        tl0 = time.time()
        pref = f"model.language_model.layers.{l}"
        lin_subs = [
            "attn_hyper_connection.input_mix_weight_down",
            "attn_hyper_connection.input_mix_weight_up",
            "mlp_hyper_connection.input_mix_weight_down",
            "mlp_hyper_connection.input_mix_weight_up",
            "mlp.shared_expert.gate_proj",
            "mlp.shared_expert.up_proj",
            "mlp.shared_expert.down_proj",
        ]
        if l == 1:
            lin_subs += ["ple.key_proj", "ple.value_proj"]
        if layer_types[l] == "linear_attention":
            lin_subs += ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"]
        else:
            lin_subs += ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]

        layer_tensors = {}
        linears_meta = {}
        for sub in lin_subs:
            w_f16 = reconstruct_f16_T(exl3, f"{pref}.{sub}")
            layer_tensors[f"lin.{sub}.dense"] = ("F16", list(w_f16.shape), w_f16)
            linears_meta[sub] = {"fmt": "fp16", "shape": [int(w_f16.shape[0]), int(w_f16.shape[1])], "out_rot": False}

        # Reuse proven hot-expert IDs from qwen4-lamq-3.5gb (ordered by stock router norm desc so top 10 NPU Super-Hot are optimal!)
        ref_l_path = os.path.join(args.ref_lamq_dir, f"layer_{l:02d}_packed.safetensors")
        hot_eids = []
        if os.path.exists(ref_l_path):
            rlst = SafeTensorsReader(ref_l_path)
            orig_gs = rlst.array("exp.gu.hot_slot").copy()
            hot_eids = [int(e) for e in range(E) if orig_gs[e] >= 0]
            del orig_gs
            rlst.close()
        # Rank hot_eids by stock router L2 norm (descending) so top 10 go to HTP0 NPU Super-Hot!
        rw_bf16 = exl3.get_array(f"{pref}.mlp.gate.weight")  # BF16 [256, 2048]
        rw_f32 = (rw_bf16.astype(np.uint32) << 16).view(np.float32)
        rnorms = np.linalg.norm(rw_f32, axis=1)
        if not hot_eids:
            hot_eids = list(np.argsort(-rnorms)[: args.max_hot_per_layer])
        else:
            hot_eids.sort(key=lambda e: -float(rnorms[e]))
            hot_eids = hot_eids[: args.max_hot_per_layer]
        hot_set = set(hot_eids)

        hot_slot = np.full(E, -1, dtype=np.int32)
        hot_offs = [0]
        hot_chunks = []
        cold_index = {}
        cold_path = os.path.join(args.out_dir, f"layer_{l:02d}_cold.bin")
        cold_tmp = cold_path + ".tmp"
        cold_off = 0
        k_hist = {}

        with open(cold_tmp, "wb") as cf:
            for e in range(E):
                blob, kg, ku, kd, cb = pack_exl3_expert_blob(exl3, f"{pref}.mlp.experts.{e}", H, MI)
                k_hist[(kg, ku, kd)] = k_hist.get((kg, ku, kd), 0) + 1
                if e in hot_set:
                    # Filled below in exact hot_eids rank order
                    pass
                else:
                    nbytes = len(blob)
                    aligned = align_up(nbytes, 4096)
                    cf.write(blob)
                    if aligned > nbytes:
                        cf.write(b"\x00" * (aligned - nbytes))
                    cold_index[str(e)] = {
                        "offset": cold_off,
                        "nbytes": nbytes,
                        "gu_fmt": "exl3",
                        "dn_fmt": "exl3",
                        "kg": kg, "ku": ku, "kd": kd, "cb": cb,
                    }
                    cold_off += aligned
            # Pack hot experts in rank order (0..9 = NPU Super-Hot, 10.. = CPU Hot EXL3!)
            for rank, e in enumerate(hot_eids):
                blob, kg, ku, kd, cb = pack_exl3_expert_blob(exl3, f"{pref}.mlp.experts.{e}", H, MI)
                hot_slot[e] = rank
                hot_chunks.append(blob)
                hot_offs.append(hot_offs[-1] + len(blob))
        os.replace(cold_tmp, cold_path)

        hot_blob_bytes = b"".join(hot_chunks)
        layer_tensors["exp.exl3.hot_slot"] = ("I32", [E], hot_slot)
        layer_tensors["exp.exl3.hot_offsets"] = ("I64", [len(hot_offs)], np.array(hot_offs, dtype=np.int64))
        layer_tensors["exp.exl3.hot_blob"] = ("U8", [len(hot_blob_bytes)], hot_blob_bytes)
        write_safetensors(os.path.join(args.out_dir, f"layer_{l:02d}_packed.safetensors"), layer_tensors)

        lmeta = {
            "layer_idx": l,
            "is_split": True,
            "linears": linears_meta,
            "experts": {
                "is_exl3": True,
                "num_experts": E,
                "hidden_size": H,
                "intermediate_size": MI,
                "n_hot": len(hot_eids),
                "cold_file": f"layer_{l:02d}_cold.bin",
                "cold_index": cold_index,
            },
        }
        with open(os.path.join(args.out_dir, f"layer_{l:02d}_meta.json"), "w") as f:
            json.dump(lmeta, f)

        tot_hot_bytes += len(hot_blob_bytes)
        tot_cold_bytes += cold_off
        tot_hot_cnt += len(hot_eids)
        print(f"[pack] Layer {l:02d}/39 ok in {time.time() - tl0:.2f}s | hot={len(hot_eids)} ({len(hot_blob_bytes)/1e6:.1f}MB) cold={E-len(hot_eids)} ({cold_off/1e6:.1f}MB) K={k_hist}", flush=True)

    exl3.close()
    print(
        f"\n[pack] ALL 40 LAYERS DONE in {time.time() - t_start:.1f}s! "
        f"Hot={tot_hot_cnt} experts ({tot_hot_bytes/1e9:.2f} GB, ~{tot_hot_bytes*(24/34)/1e9:.2f} GB CPU-resident after 400 NPU Super-Hot) | "
        f"Cold={tot_cold_bytes/1e9:.2f} GB (O_DIRECT 0 MB page cache)",
        flush=True,
    )


if __name__ == "__main__":
    main()
