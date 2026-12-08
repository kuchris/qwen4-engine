# qwen4-engine

<p align="center">
  <strong>From-scratch C++20 + CUDA (<code>sm_89</code>) + AVX-VNNI inference engine for Qwen4-35B-A3B</strong><br/>
  <strong>6,120 tok/s Ada FP8 Prefill</strong> · <strong>193.7 tok/s Decode</strong> · <strong>512K–1M Context</strong> · <strong>12 GB VRAM Laptop</strong> · <strong>Zero <code>llama.cpp</code></strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v2.1.0-blue" alt="Release v2.1.0" />
  <img src="https://img.shields.io/badge/CUDA-12.8%20%7C%20sm__89%20FP8-76B900" alt="CUDA 12.8 sm_89 FP8" />
  <img src="https://img.shields.io/badge/C%2B%2B-20%20%7C%20AVX--VNNI-00599C" alt="C++20 AVX-VNNI" />
  <img src="https://img.shields.io/badge/context-512K%E2%80%931M%20Elastic-purple" alt="512K-1M Context" />
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License" />
</p>

`qwen4-engine` runs **Qwen4-35B-A3B** (`UD-Q4_K_S` split GGUF + **DFlash2** block-8 speculative decoding + **native `lm_head` GGUF LoRA**) at datacenter-class prefill and decode speeds on a **12 GB VRAM consumer laptop** (RTX 4080 Laptop + 64 GB DDR5).

There are **zero external inference dependencies** (`no llama.cpp`, `no PyTorch`, `no vLLM`). Every GGUF v3 mmap loader, BPE tokenizer, quantization kernel, Ada Native FP8 (`E4M3`) `cublasLt` GEMM engine, Gated Delta Net (GDN), rotated-space QSA FlashAttention, elastic VRAM ExpertCache, 24-core AVX-VNNI CPU-miss MoE thread pool, DFlash2 drafter, HTTP/SSE server, and Local Studio WebUI is written from scratch in this repository.

---

## Performance at a Glance

Measured on **ROG Strix G634JZ** (RTX 4080 Laptop 12 GB GDDR6 / 432 GB/s / 48 MB L2 / PCIe Gen4 x8, i9-13980HX 24C/32T, 64 GB DDR5 / 64 GB/s, CUDA 12.8) with `--kv tq4 --ctx 524288 --cache-mb 8200 --dflash2-block 8 --lora Global v3.1`:

| Metric | Measured Speed | Notes |
|---|---:|---|
| **Peak Prefill (`pp16K`, 15.7K tok)** | **6,120.2 tok/s** (`5,922.9` E2E / `2.66s`) | Single 16K BF16 macro-chunk, 100% Ada FP8, **NIAH PASS** |
| **Long Prefill (`NIAH-32K`, 31.4K tok)** | **5,356.2 tok/s E2E** (`5.86s`) | Chunk 1 `6,077.8 tok/s`, **NIAH PASS** |
| **Mid Prefill (`pp8K`, 8.0K tok)** | **5,178.9 tok/s** (`4,931.9` E2E / `1.63s`) | **NIAH PASS** |
| **Ultra-Long (`NIAH-64K`, 68.0K tok)** | **2,570.8 tok/s+** (`67` KV pages) | `3,443` expert slots still resident, **NIAH PASS** |
| **Decode — JSON (`t=0.0`, `k8v4` / `tq4`)** | **193.7 / 183.0 tok/s** | DFlash2 block-8 + GPU logit bitmask + structural auto-stop |
| **Decode — Python (`t=0.0`, `tq4` + LoRA)** | **144.5–146.6 tok/s** | Online EMA adaptive DFlash2 verify width (83.8% accept) |
| **Decode — Trad. Chinese (`t=0.6`, LoRA)** | **80.7–89.7 tok/s** | Global v3.1 LoRA fused into main & draft heads (**0** Simplified leaks) |
| **Multi-Session Switch (`reuse=park`)** | **0.28s TTFT** (`6.2×` faster) | Host-RAM KV + GDN/PLE state parking (`MAX_PARKED_SESSIONS = 4`) |

---

## Architecture Overview

```mermaid
flowchart LR
    A["Input Prompt / SSE Request"] --> B{"Prefix Match?<br/>(VRAM / 4× Parked RAM)"}
    B -- "Hit" --> C["Instant State Restore<br/>(Zero TTL, LRU)"]
    B -- "Miss / Append" --> D["16K BF16 Macro-Chunk<br/>Pinned Emb + GPU 4× Expand"]
    D --> E["Ada Native FP8 (E4M3) Prefill<br/>cublasLtMatmul (FAST_ACCUM=1)"]
    E --> F["GDN (30L): Full-SM batchCount=256 WY<br/>QSA (10L): 1× Hoisted FP8 KV + WHT-32"]
    F --> G["MoE (256 Experts / Top-8)<br/>MOE_BATCH=1024 · Fused SwiGLU→FP8"]
    G --> H["Elastic 12 GB VRAM Slab<br/>Hot Experts (3,600+ slots) ⇄ Paged KV (tq4/seal2)"]
    H --> I["Decode: 29L GDN + 10L QSA CUDA Graphs<br/>GPU-Hit + 24C AVX-VNNI CPU-Miss MoE"]
    I --> J["DFlash2 Block-8 Speculative Drafter<br/>+ Fused lm_head LoRA + JSON Bitmask"]
```

### How It Hits 6,120 tok/s on 12 GB VRAM (v2.1 Key Innovations)

1. **100% Ada Lovelace (`sm_89`) Native FP8 (`E4M3`) Prefill (`src/fp8_gemm.cuh`)**
   - Full `cublasLtMatmul` pipeline with `CUBLASLT_MATMUL_DESC_FAST_ACCUM = 1` and cached `(M, N, K)` descriptor/layout/algorithm plans (`zero` per-call descriptor allocations).
   - Direct `Q4_K / Q5_K / Q6_K / Q8_0 / IQ4_XS → FP8_E4M3` weight dequantization cuts scratch VRAM bandwidth in **half** while doubling Tensor Core throughput across Hyper-Connections (`hc_mix_full_n`), GDN (`attn_qkv_gate`, `ssm_beta_alpha`, `ssm_out`), QSA (`attn_q`, `K^T·Q`, 1-byte FP8 `P`, `V^T·P`, `attn_output`), Router, Shared Expert, and Hoisted-Dequant MoE.
   - **Direct FP8 Fused Finalize** across HC collapse, GDN output, and QSA output eliminates **~39 GB** of intermediate FP32/FP16 memory traffic per 16K prefill.
2. **16K BF16 Macro-Chunk & Zero-Page-Fault Embedding Upload**
   - Storing the 4-stream Hyper-Connection residual `d_pf_res_hc_all` in **BF16** (`268 MB` @ 16K — smaller than v2.0's `283 MB` 8K FP32 buffer, with identical FP32 exponent range) doubles the macro-chunk to `16,384` tokens, halving per-token PCIe cold-expert amortization.
   - Uploads 1× unique pinned BF16 embeddings (`64 MB`) and expands 4× on GPU in `0.6 ms`, eliminating `~115 ms` of host page faults.
3. **1× Hoisted QSA FP8 KV Tiles & Full-SM `batchCount=256` GDN WY**
   - QSA pre-dequantizes and transposes up to `16,384` tokens of rotated `tq4`/`seal2` KV into FP8 **once per layer** (`15.5×` fewer KV dequants/transposes) with `QSA_BATCH=512, KV_TILE=2048`.
   - GDN Chunk-64 WY moves `O_inter`, `O_intra`, and `finalize` outside the serial recurrence loop into single `batchCount=256` calls saturating all 58 SMs, paired with L2-hot FP16 `conv1d` and 2×-rate `CUBLAS_COMPUTE_16F` state updates fused back into FP32 `S_cur`.
4. **Elastic 512K–1M Paged KV + Hybrid 24-Core AVX-VNNI Decode**
   - 1024-token KV pages (`tq4`: `5.90 MB/page` → **911K ceiling**; `seal2`: `3.28 MB/page` → **1.82M ceiling**) dynamically borrow tail slots from the GPU ExpertCache slab as context grows.
   - During decode, GPU-cached hot experts (~36% VRAM resident, preloaded from `~/.cache/qwen4-engine-experts.prof`) run on CUDA Graphs while cache misses run in parallel on **24 AVX-VNNI CPU cores** over 64 GB/s DDR5 (**3.6× faster** than PCIe UVA reads on 12 GB laptops).

---

## Benchmarks

### Prefill Scaling (`tq4` 512K + DFlash2 + Global v3.1 LoRA)

| Prompt Length | v1.3 (`tq4`) | v2.0 (`tq4` FP16) | **v2.1 (`tq4` Ada FP8)** | Speedup vs v1.3 | NIAH |
|---|---:|---:|---:|---:|:---:|
| `pp8K` (8,047 tok) | 3,129.0 tok/s | 4,019.9 tok/s (`2.07s`) | **5,178.9 tok/s** (`4,931.9` E2E, `1.63s`) | **+65.5%** | **PASS** |
| `NIAH-16K` (15,728 tok) | 2,536.6 tok/s | 3,197.9 tok/s (`5.49s`) | **6,120.2 tok/s** (`5,922.9` E2E, `2.66s`) | **+141.3%** | **PASS** |
| `NIAH-32K` (31,409 tok) | 2,289.9 tok/s | 3,023.3 tok/s (`11.83s`) | **5,356.2 tok/s E2E** (`5.86s`) | **+133.9%** | **PASS** |
| `NIAH-64K` (67,957 tok) | — | 2,570.8 tok/s (`26.43s`) | `67` KV pages borrowed | — | **PASS** |

### KV Compression × Elastic Context × NIAH Accuracy

| KV Mode | Bytes / 1024-tok Page | 12 GB Elastic Ceiling | NIAH-16K | NIAH-32K |
|---|---:|---:|:---:|:---:|
| `k8v4` (INT8 K + 4-bit V) | 8.23 MB (5 slots) | 729K | PASS | PASS |
| **`tq4` (WHT-32 4.5-bit, default)** | **5.90 MB (4 slots)** | **911K (512K active)** | **PASS (`6,120 tok/s`)** | **PASS (`5,356 tok/s`)** |
| `seal2` (WHT-32 2.5-bit Lloyd-Max) | 3.28 MB (2 slots) | **1,822K (1M+ tested)** | **PASS** | **PASS** |

### Decode Throughput (Hybrid AVX-VNNI vs `--gpu-lru` UVA)

| Configuration | JSON (`t=0.0`) | Python (`t=0.0`) | Trad. ZH (`t=0.6`) | Peak Prefill |
|---|---:|---:|---:|---:|
| `k8v4` + Hybrid + L2 + QSA Graph | **193.7 tok/s** | **146.6 tok/s** | 77.7 tok/s | — |
| **`tq4` 512K + Hybrid + LoRA v3.1 (v2.1)** | **183.0 tok/s** | **144.5 tok/s** | **89.7 tok/s** | **6,120.2 tok/s** |
| `tq4` 512K + `--gpu-lru` UVA | 49.6 tok/s | 36.8 tok/s | 29.6 tok/s | — |

> **Why Hybrid beats `--gpu-lru` by 3.6× on 12 GB laptops:** With ~36% of experts in VRAM, ~25–35% of active experts miss VRAM per decode step. `--gpu-lru` pulls misses serially over PCIe Gen4 x8 (~17 GB/s), whereas Hybrid computes misses in parallel on 24 AVX-VNNI cores directly from DDR5 (64 GB/s). `--gpu-lru` remains available as an opt-in flag for high-VRAM / unified-memory rigs.

---

## Build

Requires **CUDA 12.x (`sm_89` for Ada FP8 Tensor Cores)**, a C++20 compiler with **AVX2 / FMA / F16C / AVX-VNNI**, and OpenMP.

```bash
# Default Makefile (or invoke nvcc directly if CUDA is in /usr/local/cuda)
make -j

# Direct nvcc command:
nvcc -arch=sm_89 -O3 -std=c++20 --use_fast_math \
  -Isrc \
  -Xcompiler "-O3,-fopenmp,-march=native,-mavx2,-mfma,-mf16c,-mavxvnni,-Wall,-Wno-sign-compare,-Wno-unused-function" \
  src/main.cu -o qwen4-engine -lcudart -lcublas -lcublasLt -lpthread -lgomp
```

Run the static kernel/hot-path performance linter before committing changes:

```bash
python3 scripts/perf_lint.py
```

---

## Quick Start

### 1. OpenAI-Compatible API Server + Local Studio WebUI (Recommended)

```bash
./qwen4-engine \
  -m /path/to/Qwen4-35B-A3B-GGUF \
  --dflash2 /path/to/Qwen4-35B-A3B-Dflash2 \
  --dflash2-block 8 \
  --lora /path/to/qwen4-35b-a3b-multilingual-fix.gguf \
  --ctx 524288 \
  --kv tq4 \
  --cache-mb 8200 \
  --serve --host 0.0.0.0 --port 8080
```

- **Local Studio WebUI**: `http://localhost:8080/`
- **Endpoints**: `POST /v1/chat/completions` (SSE streaming, `usage`, `cached_tokens`, tool calling, `reasoning_effort`, `response_format: json_object | json_schema`), `GET /v1/models`, `GET /v1/stats`, `GET /health`

```bash
# Live engine telemetry
curl -s http://localhost:8080/v1/stats | jq

# Structured JSON output (GPU logit bitmask + structural auto-termination)
curl -s http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "temperature": 0.0,
    "response_format": {"type": "json_object"},
    "messages": [{"role": "user", "content": "Return a JSON object with keys engine, prefill_tps, and vram_gb."}]
  }'
```

### 2. Extreme 1M Context Mode (`seal2`)

```bash
./qwen4-engine -m /path/to/Qwen4-35B-A3B-GGUF \
  --dflash2 /path/to/Qwen4-35B-A3B-Dflash2 \
  --ctx 1048576 --kv seal2 --cache-mb 8200 --serve
```

### 3. CLI Single-Shot / Interactive Mode

```bash
./qwen4-engine -m /path/to/Qwen4-35B-A3B-GGUF -p "Explain FlashAttention in 3 bullets." -n 256
./qwen4-engine -m /path/to/Qwen4-35B-A3B-GGUF -i
```

---

## CLI Reference

| Flag | Default | Description |
|---|---|---|
| `-m <dir>` | — | Directory containing split `Qwen4-35B-A3B-UD-Q4_K_S` GGUF files |
| `--dflash2 <dir>` | `""` | Path to `RadixArk/Qwen4-35B-A3B-Dflash2` speculative drafter directory |
| `--dflash2-block <N>` | `8` | DFlash2 speculative draft block size (`2..8`) |
| `--ctx <N>` | `16384` | Maximum context window (e.g. `262144`, `524288`, `1048576`) |
| `--kv <fmt>` | `k8v4` | KV cache format: `int8`, `k8v4`, `tq4` (WHT 4.5-bit), `seal2` (WHT 2.5-bit) |
| `--lora <gguf>` | `""` | Native `lm_head` GGUF LoRA adapter (e.g. `LPFchan` Global Multilingual Fix v3.1) |
| `--lora-scale <f>` | `1.0` | Scaling multiplier for `--lora` adapter |
| `--cache-mb <MB>` | `6200` | GPU VRAM budget for the elastic ExpertCache + Paged KV slab |
| `--gpu-lru` | `false` | Opt-in zero-CPU-sync GPU UVA expert lookup (for high-VRAM / UMA rigs) |
| `--sparse-qsa` | `false` | Opt-in strided sparse QSA attention beyond 16K tokens |
| `--serve` | `false` | Start HTTP/SSE OpenAI-compatible server + Local Studio WebUI |
| `--host <ip>` / `--port <N>` | `0.0.0.0` / `8080` | Server bind address and port |
| `--think` | `false` | Enable `<think>...</think>` reasoning by default |
| `--profile` | `false` | Print per-stage prefill/decode timing breakdown |

---

## Project Layout

```text
qwen4-engine/
├── src/
│   ├── main.cu           # CLI entry point & argument parser
│   ├── qwen4.cuh         # Core engine: 16K FP8 prefill, CUDA Graphs, L2 hints, KV parking
│   ├── fp8_gemm.cuh      # Ada (sm_89) Native FP8 (E4M3) cublasLtMatmul + plan cache + direct Q4→FP8
│   ├── kernels.cuh       # GDN WY, QSA FP8 FlashAttention, WHT-32 tq4/seal2 KV, RoPE, RMSNorm
│   ├── quants.cuh        # Q4_K / Q5_K / Q6_K / Q8_0 SoA / IQ4_NL / IQ4_XS GEMV, MMQ, JSON bitmask
│   ├── expert_cache.cuh  # Elastic VRAM ExpertCache, hugepage pinned RAM, UVA mapping
│   ├── cpu_moe.hpp       # 24-worker AVX2/AVX-VNNI CPU-miss MoE thread pool
│   ├── dflash2.cuh       # Q8_0 SoA DFlash2 speculative drafter + FR-Spec draft head + LoRA fusion
│   ├── gguf.hpp          # Split GGUF v3 mmap loader
│   ├── tokenizer.hpp     # Native BPE tokenizer + Qwen4 chat template
│   ├── server.hpp        # OpenAI-compatible HTTP/SSE server, tool calling, /v1/stats telemetry
│   └── webui.hpp         # Embedded English-first Local Studio WebUI
├── scripts/
│   └── perf_lint.py      # Static check for hot-loop syncs & CUDA antipatterns
└── Makefile
```

---

## License

MIT
