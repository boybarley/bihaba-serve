# bihaba-serve

**Zero-Dependency Native Apple Metal LLM Inference Engine & OpenAI-Compatible Server for Apple Silicon.**

> **Created by Boy Barley from Bihaba — Team Pasai Aceh**
> Powered by the custom **Taalas-Metal** compute runtime (Objective-C++ & Apple Metal).

`bihaba-serve` runs quantized **Qwen3.5 Dense & 256-Expert MoE** models directly from standard `.safetensors` directories via zero-copy `mmap()` — with **0 GB disk duplication**, **~270 ms cold start**, **100+ tok/s greedy**, **250+ tok/s lossless speculative decoding**, and **<100 ms multi-user TTFT** via baked GPU state snapshots, all without PyTorch, MLX runtime, FastAPI, or Conda bloat.

---

## Key Features

- **Native Apple Metal Compute (`engines/qwen35/kernels.metal`):** Hand-tuned Metal shaders with `BM=8, BN=32, BK=64` compact-half Hardware MMA (`simdgroup_half8x8`), register-only 32-lane SIMD Top-K routing, 3D contiguous-expert MoE kernels, and native **BF16 / FP16** affine dequantization (`2-bit`, `3-bit`, `4-bit`, `8-bit`).
- **Direct Zero-Copy `.safetensors` Multi-Shard `mmap()`:** Point directly to any `~/models/<model>` directory — zero format conversion and **0 GB extra SSD space**. Includes `bihaba-serve align` for in-place 64-byte header alignment (~270 ms cold start).
- **Zero-Copy Speculative Chunked DeltaNet (`M = 1..8`, `k = 0..7`):** Reads the FP32 DeltaNet recurrent state once from DRAM, steps all `M` draft tokens in GPU registers, and commits only accepted tokens — **100% bit-exact (`128/128`)** with zero state-backup memory.
- **2-Level Baked Prefix State (`.tstate`):** Automatically snapshots shared system prompts (`messages[0]`) in GPU RAM and supports persistent disk `.tstate` baking (`bihaba-serve bake` / `POST /v1/state/bake`), cutting multi-user TTFT by **>20×**.
- **Exact GPU Top-64 Sampling + Lossless Rejection Sampling:** Supports `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `seed`, and `stop` sequences without breaking speculative exactness.
- **Zero Web Dependencies:** OpenAI-compatible HTTP server (`/v1/chat/completions` with SSE streaming, `/v1/models`, `/v1/state/bake`, `/health`, full CORS) built purely on Python's standard library + `tokenizers`.
- **Multi-Model Hot-Swap (`--models-dir`):** Serve your entire local Qwen collection and switch models on-the-fly via the OpenAI `model` field (~270 ms swap).

---

## Verified Benchmarks (Apple M1 Max, 64 GB Unified Memory)

All benchmarks measured directly from `.safetensors` directories (**0 GB disk duplication**, full exact vocabulary, **100% bit-exact** speculative verification across both `qwen35` and `transformer` engines):

| Model (`~/models`) | Architecture | Size | Cold Start | Greedy `M=1` | Speculative `k=7` | Multi-User Baked TTFT |
|---|---|---|---|---|---|---|
| **Bihaba-bagus-pakai** (`--top-k 4`) | 40L 35B-A3B MoE (4b) | 20.40 GB | **273 ms** | **100.3 tok/s** | **249.2 tok/s** | **62.7 ms** *(vs 1,311 ms cold)* |
| **Qwen3.6-35B-A3B-Hyperion-2Bit-Top4** | 40L 35B-A3B MoE (2b/4b) | 12.26 GB | **433 ms** | **101.0 tok/s** | **252.2 tok/s** | **61.7 ms** *(vs 1,304 ms cold)* |
| **bihaba-v16-hyperion-q8-3bit-top4** | 40L 35B-A3B MoE (3b/8b) | 18.12 GB | **396 ms** | **92.0 tok/s** | **195.3 tok/s** | **77.7 ms** *(vs 1,687 ms cold)* |
| **Qwythos-9B-Claude** | 32L 9B Dense (4b) | 5.04 GB | **45 ms** | **50.1 tok/s** | **153.9 tok/s** | — |
| **qwen3.8-27b-hyperion-60L-2bit** | 60L 27B Dense (2b) | 10.53 GB | **290 ms** | **16.5 tok/s** | **50.4 tok/s** | — |
| **Bihaba-AI-1.7B-Final** | 28L Qwen3 1.7B Dense (6b) | 1.40 GB | **367 ms** | **131.5 tok/s** | **222.4 tok/s** | — |
| **MNN-Pocket-0.3B-MLX-4bit** | 28L Qwen3 0.3B Dense (4b) | 0.17 GB | **337 ms** | **337.6 tok/s** | **1,205.4 tok/s** | — |

> **How to read the `Speculative k=7` column:** these numbers come from `bench`, whose prompt is a *synthetic repeating pattern* (the best case for n-gram drafting). On real chat/code the speedup depends on how repetitive the output is: typically 1.2–2× for code/JSON/RAG and ≈1× for free-form prose. The speculation is lossless (the output is identical to greedy), so it never makes quality worse.

### v1.0 → v1.5 on the same machine (M1 Max 64 GB, same models, same session)

| Model | Metric | v1.0 | v1.5 | Gain |
|---|---|---|---|---|
| **Bihaba-AI-1.7B** (6-bit) | Prefill 512 tok | 275 tok/s | **1153 tok/s** | 4.2× (mlx-lm 0.29: 912) |
| | Greedy decode | 132.6 tok/s | 132.4 tok/s | = (mlx-lm 0.29: 118.6) |
| | Speculative k=7 (synthetic) | 232.7 tok/s | **457 tok/s** | 1.97× |
| **Qwythos-9B** (4-bit, DeltaNet) | Prefill 512 tok | 104 tok/s | **279 tok/s** | 2.7× |
| | Speculative k=7 (synthetic) | 141.3 tok/s | 141.4 tok/s | = |
| **35B-A3B MoE** (`--top-k 4`) | Prefill 512 tok | 217 tok/s | **434 tok/s** | 2.0× |
| | Speculative k=7 (synthetic) | 246.6 tok/s | 246.4 tok/s | = |

**Multi-turn chat (v1.5 session cache, Qwythos-9B, real Web Console conversation):** the history (4–6k tokens) is reused, so TTFT stays at **0.31–0.35 s** instead of re-prefilling about 21 s each turn. On those real replies, speculative decoding accepted 4.7–6.3 tokens per step, giving 81–97 tok/s against 46 tok/s plain greedy.

Every run reports `=greedy 128/128` (speculative output identical to greedy) and `Prefill check 32/32` (the GEMM prefill produces exactly the same greedy continuation as the v1.0 8-token path).

---

## Supported Models

| Engine Plugin | Architectures | Example Models | Quantization Format |
|---|---|---|---|
| `engines/qwen35/` *(Active)* | `qwen3_5`, `qwen3_5_moe` (DeltaNet + FullAttn `hd=256` + Partial RoPE / YaRN) | Qwen3.5 0.8B, 9B, 27B, 35B-A3B MoE, Qwen3.6/3.8 MLX fine-tunes | Direct `.safetensors` affine MLX (`2b`/`3b`/`4b`/`8b`, `gs=32/64`, BF16/FP16) |
| `engines/transformer/` *(Active)* | `qwen2`, `qwen3`, `llama`, `mistral` | Qwen2.5 0.5B/1.5B, Qwen3 1.7B, Llama-3.2 1B, MNN-Pocket 0.3B | Direct `.safetensors` affine MLX (`2b`/`3b`/`4b`/`6b`/`8b`, `gs=32/64`, BF16/FP16) |

> **Not supported yet:** GGUF containers and multimodal vision towers.

---

## System Requirements

- **Hardware:** Apple Silicon Mac (`M1`, `M2`, `M3`, or `M4`)
- **OS:** macOS 14+ (Sonoma / Sequoia)
- **Compiler:** Xcode Command Line Tools (`xcode-select --install`)
- **Python:** Python 3.9+ and **1 package only**: `tokenizers` (installed automatically by `./install.sh`)

---

## Installation

```zsh
git clone https://github.com/boybarley/bihaba-serve.git
cd bihaba-serve
./install.sh
```

If `~/.local/bin` is not yet in your `PATH`:
```zsh
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.zshrc && source ~/.zshrc
```

---

## Usage

### 1. Align `.safetensors` Headers Once (Optional, 0 GB Extra Disk)
Pads trailing whitespace inside `.safetensors` JSON headers to 64-byte boundaries (100% spec-compliant with MLX & PyTorch) so Metal maps weights with zero copies in ~270 ms:
```zsh
bihaba-serve align ~/models/Bihaba-bagus-pakai
```

### 2. List Compatible Models
```zsh
bihaba-serve list ~/models
```

### 3. Start OpenAI-Compatible API Server
```zsh
# Single model (binds 127.0.0.1 by default)
bihaba-serve serve --model ~/models/Bihaba-bagus-pakai --top-k 4 --temp 0.6 --port 8090

# Exposed on the LAN: always with an API key; allow HTTP baking only into one folder
bihaba-serve serve --model ~/models/Bihaba-bagus-pakai --top-k 4 --host 0.0.0.0 \
  --api-key "$(openssl rand -hex 24)" --state-dir ~/.bihaba/states --cors '*'

# Multi-model hot-swap from your ~/models directory
bihaba-serve serve --models-dir ~/models --model ~/models/Bihaba-bagus-pakai --top-k 4 --port 8090
```

### 3b. Web Console (built in)
Open `http://127.0.0.1:8090/` in a browser once the server is running. The page is served by the same server, so it needs no `--cors`. It offers:
- **Streaming chat** with markdown, code blocks with a copy button, and collapsible `<think>` reasoning;
- **Model picker** (hot-swap; needs `--models-dir`);
- **Live telemetry:** tok/s, TTFT, prefill time, tokens per speculative step and reused prefix;
- **Sampling controls:** temperature, top-p/k, min-p, repetition penalty, max tokens and a fixed seed;
- **System prompt** with a one-click **Bake to GPU** button;
- **Chat history** stored locally, with edit, regenerate and Markdown/JSON export and import.

When the server uses `--api-key`, enter the key in the Connection panel.

### 4. Interactive Terminal Chat
```zsh
bihaba-serve chat --model ~/models/Bihaba-bagus-pakai --top-k 4 --temp 0.6
```

### 5. Bake a System Prompt / RAG Context to Disk (`.tstate`)
```zsh
bihaba-serve bake --model ~/models/Bihaba-bagus-pakai --top-k 4   --system-file deploy/system_prompt.example.txt --out bihaba_sys.tstate

bihaba-serve serve --model ~/models/Bihaba-bagus-pakai --top-k 4   --load-state bihaba_sys.tstate --port 8090
```

### 6. Run Native Metal GPU Benchmark & X-Ray
```zsh
bihaba-serve bench --model ~/models/Bihaba-bagus-pakai --top-k 4 --profile --tokens 128
```

---

## Testing every build (one command)
```zsh
python3 scripts/uji_semua.py --simpan-acuan   # once, on the version you trust
python3 scripts/uji_semua.py                  # every new build → one table, PASS/FAIL against the baseline
```
The rules every contributor (human or AI) follows are in `docs/CATATAN_TEKNIS.md` §0.

## What's new in v1.7.2
Same M1 Max (64 GB). All 5 test classes pass `scripts/uji_semua.py`, and answers are identical to the v1.7.1 baseline in every class.

### Head-to-head with mlx-lm 0.32.2 (corrected)
Measured with `scripts/banding_mlx.py`: both engines in the same session, alternating order, 3 rounds, 20 s cooldown. Each run uses a 512-token prompt and 128 decode tokens (`mlx_lm.benchmark -p 512 -g 128`). Values are medians in tok/s, with the min–max range.

| Model | Metric | bihaba v1.7.2 | mlx-lm 0.32.2 | Difference |
|---|---|---|---|---|
| Bihaba-AI-1.7B (6-bit) | Decode | **140.4** (140.3–141.1) | 133.1 (131.9–134.0) | **+5.5%** |
| | Prefill | 1143 | **1325** (1307–1332) | −13.8% |
| Qwythos-9B (4-bit) | Decode | 56.0 (55.9–56.1) | 56.1 (55.8–56.2) | tie |
| | Prefill | 286 | **294** (292–295) | −2.6% |
| Qwen3.8-27B (4-bit) | Decode | **18.9** (18.9–19.0) | 18.5 (18.3–18.5) | **+2.1%** |
| | Prefill | 81 | **82.6** (82.3–83.1) | −1.9% |
| 35B-A3B MoE, native top-8 | Decode | **87.9** (87.7–88.1) | 71.6 (71.5–71.8) | **+22.8%** |
| | Prefill | 512 | **557** (557–557) | −8.0% |

**Correction.** Earlier README sections (v1.7, v1.7.1, and the first v1.7.2 text) compared against older mlx-lm numbers. Those used 570–1009-token prompts and a different method, and they understated mlx-lm prefill. On the same 512-token measurement, mlx-lm leads prefill in every class. bihaba leads decode in 3 of 4 classes and ties on 9B. Prefill is the next target.

What changed in v1.7.2:

- **Wider weight reads in 4-bit decode matvec.** Each lane now reads 16 bytes of weights per row per step instead of 8, with 2 rows per simdgroup. This applies to every class and keeps greedy output identical. On 27B, lm_head drops from 2462 to 2218 µs and the down projection from 183 to 166 µs. Measured bandwidth rises from about 290 to about 320 GB/s. Disable with `BIHABA_QMV_VAR=0`.
- **The same wider reads in the fused M=1 projections** (gate+up, DeltaNet in_proj, attention q/k/v), for dense models only. On 27B, gate+up drops from 346 to 325 µs and q+k+v from 157 to 128 µs. MoE keeps the previous kernels: it gained no speed and its answers shifted. Force on or off with `BIHABA_W16_FUSED=1/0`.
- Split-K is now only a fallback for shapes the wide-read kernel cannot take (K not a multiple of 32, unaligned weights, quantization group size under 32).

## What's new in v1.7.1
Same M1 Max (64 GB), compared with v1.7.0 and with mlx-lm 0.32.2. All 5 test classes pass `scripts/uji_semua.py`.

| Model | Metric | v1.7.0 | **v1.7.1** | mlx-lm 0.32.2 |
|---|---|---|---|---|
| Qwythos-9B (4-bit) | Prefill / decode | 276 / 52 | **285 / 52** | 184 / 55.4 |
| Qwen3.8-27B (4-bit) | Prefill / decode | 78 / 18 | **81 / 18** | 78.4 / 18.6 |
| 35B-A3B MoE, native top-8 | Prefill / decode | 402 / 87 | **512 / 87** | 433 / 70 |
| 35B-A3B MoE, `--top-k 4` | Prefill / decode | 550 / 100 | **641 / 101** | – |

bihaba now leads mlx-lm in 6 of the 8 prefill/decode cells measured (1.7B, 9B, 27B, MoE). The two it trails are dense-model decode: 9B by about 5% and 27B by about 4%.

- **MoE expert MMA kernel for prefill** (16 tokens × 32 features per tile, the `gather_qmm` pattern from MLX). It only schedules tiles that hold tokens. Its output is not bit-identical: the last-token logit differs by up to 0.2 at top-k 8 and 0.9 at top-k 4. Answers were reviewed by hand and a new MoE baseline was saved. The MoE `Prefill check` now uses a tolerance (Δlogit ≤ 2.0, argmax equal or a near tie). `BIHABA_MOE_GROUP=1` restores the bit-identical grouped path.
- **Split-K matvec for long-K projections** (down projection, K ≥ 8192): two simdgroups per row. Greedy output stayed identical over 128 tokens on 9B and 27B. Disable with `BIHABA_SPLITK=0`.
- **Prefill chunk 512 for every Qwen3.5-family model** (previously MoE only).
- `uji_semua.py`: if a speed number looks more than 5% low, the bench is run once more and the best result is kept. The 5% limit is unchanged.

## What's new in v1.7
Measured on the same M1 Max (64 GB) against v1.6.2 and against mlx-lm 0.32.2 (latest at the time), same models. Every class passes `scripts/uji_semua.py`, and answers are identical to the v1.6.2 baseline.

| Model | Metric | v1.6.2 | **v1.7.0** | mlx-lm 0.32.2 |
|---|---|---|---|---|
| Bihaba-AI-1.7B (6-bit) | Prefill / decode | 1143 / 132 | **1143 / 140** | 754 / 128 |
| Qwythos-9B (4-bit) | Prefill / decode | 276 / 46 | **276 / 52** | 184 / 55.4 |
| Qwen3.8-27B (4-bit) | Prefill / decode | 78 / 15 | **78 / 18** | 78.4 / 18.6 |
| 35B-A3B MoE, native top-8 | Prefill / decode | 289 / 87 | **402 / 87** | 433 / 70 |
| 35B-A3B MoE, `--top-k 4` | Prefill / decode | 433 / 97 | **548 / 100** | – |

(tok/s; prefill = 512-token prompt; mlx-lm prompts were 570–1009 tokens. 0.3B MNN: 336 → ~355 tok/s decode.)

- **SwiGLU decode kernel (M=1) with scalar accumulators.** The generic kernel kept `ag[8]/au[8]` arrays indexed at runtime, which spilled to memory. 9B gate+up went from 277 µs to 200 µs, now faster than MLX's 209 µs. Bit-identical.
- **Grouped MoE experts for prefill.** (token, slot) pairs are grouped per expert in a deterministic order, so each expert's weights are read once for up to 4 tokens instead of once per pair. Bit-identical. `BIHABA_MOE_GROUP=0` restores the old path.
- **Prefill chunk per model class:** 512 for Qwen3.5 MoE (more tokens per expert), 128 for everything else. `--prefill-chunk` still overrides it.
- **Per-message checkpoints** for the canonical path (API clients, edited history): the engine restores the longest matching checkpoint on the chunk grid instead of re-prefilling from scratch, with answers identical to the full prefill. The Web Console keeps the token-exact session cache as the default (TTFT ~0.3 s).
- **Qwen3.8-27B** is a fifth test class in `uji_semua.py`, with its baseline taken from the stable version (`--repo`, `--hanya`, baselines are merged instead of overwritten).
- **Measurement tools:** `BIHABA_BENCH_OVERHEAD=1` (dispatch/barrier cost, per-kernel-group attribution), `BIHABA_BENCH_KERNELS=1` + `scripts/bench_mlx_kernels.py` (per-tensor µs and GB/s against MLX), `BIHABA_BENCH_PREFILL=1` (prefill attribution).
- Experiments that did not win (RMSNorm fusion, MLX-pattern qmv, MMA grouped experts, 8-token tiles, router GEMM, and others) were removed. They are documented in `docs/CATATAN_TEKNIS.md` §10–§12 so they are not retried.

## What's new in v1.6
- **Long-context decode for dense Qwen3/Llama models:** the sequence is split across threadgroups (flash-decoding). At a 3k-token context: 0.3B goes 130 → 250 tok/s, and 1.7B goes 81 → 109 tok/s. Greedy output is identical. It is off for Qwen3.5 (small gain there); enable it with `BIHABA_ATTN_SPLIT=1024`.
- **Context limit:** the context is capped at the model's `max_position_embeddings`, so a conversation fails with a clear message instead of degrading silently.
- **`scripts/regress_chat.py --save/--compare`:** an end-to-end answer regression against the stable version (4 model families).
- **Metal lint in the offline tests.**
- **Session cache** is opt-in (`--session-cache`), because it changes the model's view of the history.

## What's new in v1.5

**Server**
- **Exact-token session cache:** a multi-turn conversation sends only the new message to the engine.
  - Before, the empty `<think></think>` block of the qwen35 template was not reproduced when the history was re-rendered. The live cache therefore always missed, and the whole history was re-prefilled every turn.
  - Disable with `--no-session-cache`.
- **Generation is cancelled** (SIGUSR1) when a stop sequence matches or the client disconnects. Before, the engine kept generating until `max_tokens` while holding the lock.
- **Incremental detokenizer:** streaming is O(n) instead of O(n²).
- **Stop sequences** no longer leak partial matches to the client.
- **SSE stream:** Nagle is disabled, so tokens are not held back.
- **Context:** `max_tokens` is clamped to the remaining context, and `--max-seq` now defaults to 16384.
- **Web Console:** "Clear bake" button and `POST /v1/state/clear`.

**Engines**
- **qwen35, from a collaborator's review:**
  - fused DeltaNet/QKV MMA tiles are now per tensor (correct when a segment is not a multiple of 32);
  - fixed a race on `sm_ss` between tokens in `deltanet_recurrent_spec`;
  - emitted tokens are cut at EOS before the state commit, so the next turn's prefix still matches;
  - bit-widths without kernels are rejected at load.
- **Both engines:**
  - USER_INTERACTIVE QoS;
  - unretained command buffers plus an autoreleasepool per step;
  - the GEMM skips empty half tiles.
- **`bench` shows a roofline:**
  - measured memory bandwidth;
  - MB read per token;
  - % of bandwidth used;
  - GPU vs CPU time per token.

## What's new in v1.1 / v1.2

**Faster**
- **Prefill uses a dedicated GEMM kernel** (`*_gemm`, 32 tokens × 64 weight rows per threadgroup, 8 accumulators per simdgroup). It covers every bit-width (2/3/4/6/8). Each weight tile is dequantized once and reused for 32 tokens, and a 128-token chunk adds a second grid dimension so every GPU core stays busy. Verification steps (M ≤ 8) now also use MMA for 3/6/8-bit models. DeltaNet prefill now runs a dedicated kernel that keeps the state in registers for the whole chunk. The LM head is computed only for the last prompt token. Control it with `--prefill-chunk N` (1..128, default 128; 8 = v1.0 behaviour).
- **Speculative decoding:** a per-n-gram-order acceptance estimator, α = accepted / (accepted + rejections), replaces the old EMA, which penalized k too hard after a single rejection.

**Correct**
- **Top-64 sampling is now exact.** Each thread tracks the largest candidate it evicted. If any evicted candidate beats the 64th result, that row is recomputed on the CPU (rare). v1.0 silently dropped candidates on a large fraction of steps.
- **Repetition penalty per verification row:** row *m* sees history plus drafts 1..m, so the speculative output equals the non-speculative output. The default is now `1.0` (off).
- **Bounds checks:**
  - `max_seq` is checked on every request;
  - token ids and `prefix_len` are validated;
  - unsupported architectures and quantization are rejected at load instead of producing garbage.
- **`.tstate` v2:** the header carries a model fingerprint and every size is checked before loading, and saves are atomic. v1 files are rejected, so re-bake them.
- **Stream fixes:**
  - when a client disconnects mid-stream, the engine output is drained, so it no longer leaks into the next request;
  - engine errors become HTTP 400;
  - a model hot-swap no longer closes a daemon that another request is still using.
- **`align` writes through HuggingFace-cache symlinks.** The cache stays intact and the disk is not doubled. It also checks free disk space first.

**Secure by default**
- The server binds `127.0.0.1`.
- `--api-key` (or env `BIHABA_API_KEY`) enforces Bearer authentication.
- CORS is off unless `--cors` is given.
- Request bodies are limited to 16 MB.
- `/v1/state/bake` can write only `<name>.tstate` inside `--state-dir`. In v1.0 the HTTP `path` field could write anywhere on disk.

### Testing v1.1 on your Mac
```zsh
make                                                        # build both engines (Metal compiles at first run)
python3 -m unittest discover -s tests -v                    # offline tests: no GPU or model needed
bihaba-serve bench --model ~/models/Bihaba-bagus-pakai --top-k 4 --tokens 128                     # decode + prefill A/B
bihaba-serve bench --model ~/models/Bihaba-bagus-pakai --top-k 4 --tokens 128 --prefill-chunk 8   # v1.0 prefill path
```
`bench` prints a prefill A/B (chunk 8 vs active chunk, 512 tokens) and the greedy-vs-speculative match (`=greedy`).

---

## Architecture & Modularity

```text
bihaba-serve/
├── engines/
│   ├── qwen35/          # Isolated Qwen3.5 / MoE Objective-C++ & Metal engine
│   └── transformer/     # Isolated Qwen2.5 / Qwen3 / Llama / MNN-Pocket Metal engine (0.3B–8B)
├── python/bihaba_serve/ # Zero-dependency control plane (CLI, detector, templates, OpenAI API)
├── deploy/              # launchd 24/7 plist template & example system prompt
├── Makefile             # Partial builds: `make qwen35`, `make transformer`, `make all`
├── install.sh           # 1-command installer
└── uninstall.sh         # Clean uninstaller (never touches ~/models)
```

All engines communicate with the Python control plane through a single **NDJSON stdin/stdout contract**, allowing compute kernels to be optimized—or rewritten in Zig/Rust—without modifying the API server or CLI.

---

## Uninstall

```zsh
cd bihaba-serve
./uninstall.sh
```
Removes `~/.local/bin/bihaba-serve`, `~/.local/share/bihaba-serve`, `build/`, and any installed `launchd` service. Your `~/models` directory is **never** modified.

---

## Credits

Created by **Boy Barley** from **Bihaba — Team Pasai Aceh**.
Released under the Apache License 2.0.
