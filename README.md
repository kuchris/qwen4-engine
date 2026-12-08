# qwen4-engine

A from-scratch **C++20 + CUDA (`sm_89`) + AVX2 / AVX-VNNI** inference engine for **Qwen4-35B-A3B** (`UD-Q4_K_S` split GGUF + `DFlash2` speculative decoding) designed to run a 35B Mixture-of-Experts model with **512K–1M context** on a **12 GB VRAM laptop**.

Zero `llama.cpp` dependencies. Every GGUF loader, BPE tokenizer, quantization kernel, Gated Delta Net (GDN), QSA FlashAttention, MoE router/cache, DFlash2 drafter, HTTP/SSE server, and Local Studio WebUI is implemented directly in this repository.

---

## Highlights (v2.1)

- **193.7 tok/s Decode / 6,120.2 tok/s Peak Prefill (5,922.9 tok/s E2E @ 16K) / 5,356.2 tok/s @ 32K / 5,178.9 tok/s @ 8K** on an **RTX 4080 Laptop (12 GB VRAM) + i9-13980HX (64 GB DDR5)**
- **v2.1 Ada Native FP8 (`E4M3`) Tensor Core Prefill Engine (`src/fp8_gemm.cuh`)**:
  - **100% Ada Native FP8 (`cublasLtMatmul` + `FAST_ACCUM=1` + cached plans)** across `hc_mix_full_n`, GDN (`attn_qkv_gate`, `ssm_beta_alpha`, `ssm_out`), QSA (`attn_q`, `K^T·Q`, 1-byte FP8 `P`, `V^T·P`, `attn_output`), Router, Shared Expert, and Hoisted-Dequant MoE (`MOE_BATCH=1024`, 1-pass fused SwiGLU→FP8, zero-alloc flat counting-sort)
  - **16K BF16 Macro-Chunk** (`d_pf_res_hc_all` in BF16 = 268 MB @ 16K, zero-page-fault pinned embedding upload + GPU 4× expand) — halves per-token PCIe cold-expert amortization
  - **1× Hoisted QSA FP8 KV Tiles** (`QSA_BATCH=512, KV_TILE=2048` — 15.5× fewer KV dequants/transposes) + **Full-SM `batchCount=256` GDN WY** (`GDN_BATCH=512`, FP16 L2-hot `conv1d`, 2×-rate `CUBLAS_COMPUTE_16F` state updates fused into FP32 `S_cur`)
  - **Direct FP8 Fused Finalize** across HC collapse, GDN output, and QSA output (eliminates ~39 GB of intermediate FP32/FP16 roundtrips per 16K prefill)
- **512K–1M Elastic Context on 12 GB VRAM** via 1024-token paged KV borrowing tail slots dynamically from the GPU ExpertCache slab:
  - `tq4` (Walsh-Hadamard 32 rotated 4.5-bit K+V): **5.90 MB / 1024-tok page** → **911K** elastic ceiling (default **512K**), **100% NIAH-16K, NIAH-32K & NIAH-64K (67,957 tok) PASS**
  - `seal2` (Walsh-Hadamard 32 rotated 2.5-bit Gaussian Lloyd-Max K+V): **3.28 MB / 1024-tok page** → **1.82M** elastic ceiling (**1M** tested), **100% NIAH-16K & NIAH-32K PASS**
  - `k8v4` (INT8 K + 4-bit V): **8.23 MB / 1024-tok page** → **729K** elastic ceiling, peak short-context decode (**193.7 tok/s**)
- **Hybrid GPU-Hit + 24-Core AVX-VNNI CPU-Miss MoE** (dual-cacheline `_mm_prefetch` + zero-page-fault reusable `PrefillCPUScratch` for `N ≤ 4608`): 36.8% hot experts (3,773 slots) resident in VRAM; cache misses run in parallel on 24 AVX-VNNI cores over 64 GB/s DDR5 (**3.6× faster** than PCIe UVA reads on decode; **+64% faster** on `pp1K` prefill)
- **v2.0 Prefill & Decode Engine**:
  - **Fused `gdn_prep_wy_pack_chunk64` + Chunk-64 WY-Transform Tensor-Core GDN Prefill** (`cublasGemmStridedBatchedEx`, zero-sync column-parallel `(I+A)⁻¹` in SMEM, zero `expf`/`logf` roundtrip) + 128-block full-SM `conv1d`
  - **Rotated-Space `O(S)` WHT QSA Prefill** (eliminates `O(S²)` `iwht32_warp` inside KV tiles) + **100% Ada 2×-Rate `CUBLAS_COMPUTE_16F` Tensor Cores** across `hc_mix_full_n` (`HC_BATCH=1024`), Dense, QSA (`KV_TILE=1024` co-resident with hoisted `W_q`), and Hoisted-Dequant MoE
  - **Online EMA Adaptive DFlash2 Verify Width** + 2-sync `tq4` FlashDecoding + L2 Persistence Window (24 MB) + 29-Layer GDN & 10-Layer QSA CUDA Graphs
  - **OpenAI-Compatible Server + WebUI v2.0**: `response_format: json_object` & `json_schema` (GPU logit bitmask + structural depth-0 auto-termination), `GET /v1/stats` live telemetry API, Multi-Session Host-RAM KV Parking, and native `lm_head` GGUF LoRA (`--lora`, Global v3.1 fused into main `output.weight` and DFlash2 draft head)
- **DFlash2 Block-8 Speculative Decoding** (`Q8_0` SoA GPU + FR-Spec 131K bilingual draft head)
- **L2 Cache Persistence Window (24 MB)** + **29-Layer GDN & 10-Layer QSA Pre-Attention CUDA Graphs**
- **Multi-Session Host-RAM KV + Recurrent State Parking** (`MAX_PARKED_SESSIONS = 4`): switch between WebUI tabs and coding agents without evicting prefix cache (`reuse=park`, **6.2× faster TTFT**)
- **OpenAI-Compatible HTTP/SSE Server + Built-in Local Studio WebUI**: supports streaming `usage` + `prompt_tokens_details.cached_tokens`, Qwen4 tool calling, `reasoning_effort`, GPU logit bitmask `response_format: {"type": "json_object"}`, and native `lm_head` GGUF LoRA adapters (`--lora`, e.g. `LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA` Global v3.1 fused into both main `output.weight` and DFlash2 draft head at ~42 µs/step)

---

## Benchmarks

Measured on **ROG Strix G634JZ** (RTX 4080 Laptop 12 GB VRAM / 432 GB/s / 48 MB L2, i9-13980HX 24C/32T, 64 GB DDR5 / 64 GB/s, CUDA 12.8) over HTTP SSE with `--cache-mb 8200 --dflash2-block 8`:

### KV Compression × Elastic Context × NIAH Accuracy

| KV Mode | Bytes / 1024-tok Page | 12 GB Elastic Ceiling | NIAH-16K (17.5K tok) | NIAH-32K (35.8K tok) |
|---------|-----------------------|-----------------------|----------------------|----------------------|
| `k8v4` | 8.23 MB (5 slots) | 729K | PASS | PASS |
| **`tq4` (v1.5 default)** | **5.90 MB (4 slots)** | **911K (512K active)** | **PASS (3,197.9 tok/s, 5.49s)** | **PASS (3,022.3 tok/s, 11.83s)** |
| `seal2` | 3.28 MB (2 slots) | **1,822K (1M+ capable)** | **PASS** (2,509.0 tok/s, 7.00s) | **PASS** (2,252.1 tok/s, 15.88s) |

### Prefill Scaling (v2.1 Ada FP8 `tq4` 512K + DFlash2 + Global v3.1 LoRA)

| Prompt Length | v1.3 (`tq4`) | v2.0 (`tq4` FP16) | **v2.1 (`tq4` Ada FP8)** | Speedup vs v1.3 | NIAH |
|---------------|--------------|-------------------|--------------------------|-----------------|------|
| `pp8K` (8,047 tok) | 3,129.0 tok/s | 4,019.9 tok/s (2.07s) | **5,178.9 tok/s** (4,931.9 E2E, 1.63s) | **+65.5%** | **PASS** |
| `NIAH-16K` (15,728 tok) | 2,536.6 tok/s | 3,197.9 tok/s (5.49s) | **6,120.2 tok/s** (5,922.9 E2E, 2.66s) | **+141.3%** | **PASS** |
| `NIAH-32K` (31,409 tok) | 2,289.9 tok/s | 3,023.3 tok/s (11.83s) | **5,356.2 tok/s E2E** (5.86s) | **+133.9%** | **PASS** |
| `NIAH-64K` (67,957 tok) | — | 2,570.8 tok/s (26.43s) | — | 67 KV pages | **PASS** |

### Decode & Prefill Throughput (Hybrid AVX-VNNI vs GPU-LRU UVA)

| Configuration | JSON (`t=0.0`) | Python (`t=0.0`) | Trad. ZH (`t=0.6`) | Prefill (`5.8K tok`) | Peak Prefill (`8.6K tok`) |
|---------------|----------------|------------------|--------------------|----------------------|---------------------------|
| v1.2 (`k8v4` + Hybrid) | 178.0 tok/s | 141.1 tok/s | 89.9 tok/s | 2,655 tok/s | **3,129.0 tok/s** |
| v1.3 (`k8v4` + Hybrid + L2 + QSA Graph) | **193.7 tok/s** | **146.6 tok/s** | 77.7 tok/s | **2,683.2 tok/s** | 3,129+ tok/s |
| **v1.3 (`tq4` 512K + Hybrid)** | **180.6 tok/s** | **135.3 tok/s** | **80.6 tok/s** | **2,677.5 tok/s** | 3,100+ tok/s |
| v1.3 (`tq4` 512K + `--gpu-lru` UVA) | 49.6 tok/s | 36.8 tok/s | 29.6 tok/s | 2,725.8 tok/s | — |

> **Why Hybrid beats `--gpu-lru` by 3.6× on 12 GB laptops:** With 36.8% of experts cached in VRAM, ~25–35% of active experts miss VRAM per step. `--gpu-lru` reads misses serially over PCIe Gen4 x8 (~17 GB/s), whereas Hybrid computes misses in parallel on 24 AVX-VNNI cores directly from DDR5 (64 GB/s). `--gpu-lru` is kept as an opt-in flag for high-VRAM / unified-memory systems.

---

## Build

Requires **CUDA 12.x (`sm_89` or adjust `-arch=sm_XX`)**, a C++20 compiler with **AVX2 / FMA / F16C / AVX-VNNI** and OpenMP.

```bash
# Edit Makefile if your CUDA toolkit is in /usr/local/cuda
nvcc -arch=sm_89 -O3 -std=c++20 --use_fast_math \
  -Isrc \
  -Xcompiler "-O3,-fopenmp,-march=native,-mavx2,-mfma,-mf16c,-mavxvnni,-Wall,-Wno-sign-compare,-Wno-unused-function" \
  src/main.cu -o qwen4-engine -lcudart -lcublas -lpthread -lgomp
```

Run the static performance linter before committing kernel changes:

```bash
python3 scripts/perf_lint.py
```

---

## Quick Start

### OpenAI-Compatible API + Built-in Local Studio WebUI

```bash
./qwen4-engine \
  -m /path/to/Qwen4-35B-A3B-GGUF \
  --dflash2 /path/to/Qwen4-35B-A3B-Dflash2 \
  --dflash2-block 8 \
  --ctx 524288 \
  --kv tq4 \
  --cache-mb 8200 \
  --serve --host 0.0.0.0 --port 8080
```

- **WebUI**: `http://localhost:8080/`
- **API**: `http://localhost:8080/v1/chat/completions`, `/v1/models`, `/v1/stats`, and `/health`

### Extreme 1M Context Mode (`seal2`)

```bash
./qwen4-engine -m /path/to/Qwen4-35B-A3B-GGUF \
  --dflash2 /path/to/Qwen4-35B-A3B-Dflash2 \
  --ctx 1048576 --kv seal2 --cache-mb 8200 --serve
```

### CLI Single-Shot / Interactive Mode

```bash
./qwen4-engine -m /path/to/Qwen4-35B-A3B-GGUF -p "Explain FlashAttention in 3 bullets." -n 256
./qwen4-engine -m /path/to/Qwen4-35B-A3B-GGUF -i
```

### CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `-m <dir>` | — | Directory containing split `Qwen4-35B-A3B-UD-Q4_K_S` GGUF files |
| `--dflash2 <dir>` | `""` | Path to `RadixArk/Qwen4-35B-A3B-Dflash2` drafter directory |
| `--dflash2-block <N>` | `8` | DFlash2 speculative draft block size (`2..8`) |
| `--ctx <N>` | `16384` | Maximum context window (e.g. `262144`, `524288`, `1048576`) |
| `--kv <fmt>` | `k8v4` | KV cache format: `int8`, `k8v4`, `tq4` (WHT 4.5-bit), `seal2` (WHT 2.5-bit) |
| `--lora <gguf>` | `""` | Optional `output.weight` GGUF LoRA adapter (e.g. Global Multilingual Fix v3.1) |
| `--lora-scale <f>` | `1.0` | Scaling multiplier for `--lora` adapter |
| `--cache-mb <MB>` | `6200` | GPU VRAM budget for the elastic ExpertCache + Paged KV slab |
| `--gpu-lru` | `false` | Opt-in zero-CPU-sync GPU UVA expert lookup (for high-VRAM / UMA rigs) |
| `--sparse-qsa` | `false` | Opt-in strided sparse QSA attention beyond 16K tokens |
| `--serve` | `false` | Start HTTP/SSE OpenAI-compatible server + Local Studio WebUI |
| `--host <ip>` / `--port <N>` | `0.0.0.0` / `8080` | Server bind address and port |
| `--think` | `false` | Enable thinking (`<think>...</think>`) by default |
| `--profile` | `false` | Print per-stage timing breakdown (disables CUDA Graphs during profiling) |

---

## Project Layout

```text
qwen4-engine/
├── src/
│   ├── main.cu           # CLI entry point & argument parser
│   ├── qwen4.cuh         # Core engine: prefill, decode, CUDA Graphs, L2 hints, KV parking
│   ├── kernels.cuh       # GDN, QSA FlashAttention, WHT-32 tq4/seal2 KV, RoPE, RMSNorm
│   ├── quants.cuh        # Q4_K / Q5_K / Q6_K / Q8_0 SoA / IQ4_NL / IQ4_XS GEMV, MMQ, JSON bitmask
│   ├── expert_cache.cuh  # Elastic VRAM ExpertCache, hugepage pinned RAM, UVA mapping
│   ├── cpu_moe.hpp       # 24-worker AVX2/AVX-VNNI CPU-miss MoE thread pool
│   ├── dflash2.cuh       # Q8_0 SoA DFlash2 speculative drafter + FR-Spec draft head
│   ├── gguf.hpp          # Split GGUF v3 mmap loader
│   ├── tokenizer.hpp     # Native BPE tokenizer + Qwen4 chat template
│   ├── server.hpp        # OpenAI-compatible HTTP/SSE server, tool calling, [Perf] logs
│   └── webui.hpp         # Embedded English-first Local Studio WebUI
├── scripts/
│   └── perf_lint.py      # Static check for hot-loop syncs & CUDA antipatterns
└── Makefile
```

---

## License

MIT
