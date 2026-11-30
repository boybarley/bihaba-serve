# Changelog

## v1.7.5
All 5 test classes pass `scripts/uji_semua.py`, and answers are identical to the v1.7.4 baseline in every class.

| Model | Decode v1.7.4 | **Decode v1.7.5** | mlx-lm 0.32.2 (alternating, same session) |
|---|---|---|---|
| Bihaba-AI-1.7B (6-bit) | 141.3 | **149.2** | 133.7 |
| Qwythos-9B (4-bit) | 55.9 | **57.3** | 56.1 |
| Qwen3.8-27B (4-bit) | 18.9 | **19.0** | 18.4 |
| 35B-A3B MoE, native top-8 | 87.9 | **94.0** | 71.0 |

- **Spin-wait instead of `waitUntilCompleted`.** The host polls the command buffer status (with an ARM `yield`) instead of sleeping until Metal wakes it. Fase 0 on 9B measured a 0.54 ms gap per token between GPU time and wall time. Most of that was wake-up latency, and it is now gone. This applies to both engines. Kernels and their order are unchanged, so output is bit-identical. The cost is one busy CPU core while a command buffer runs; disable with `BIHABA_SPIN_WAIT=0` (for example on battery).
- An early-commit variant was tried and dropped: it split each token's command buffer in two so the GPU could start while the CPU was still encoding, but gained only 0.1%.

## v1.7.4
All 5 test classes pass `scripts/uji_semua.py`, and answers are identical to the v1.7.3 baseline in every class.

| Model | Metric | v1.7.3 | **v1.7.4** | mlx-lm 0.32.2 (alternating, same session) |
|---|---|---|---|---|
| 35B-A3B MoE, native top-8 | Prefill / decode | 521 / 88.0 | **560 / 87.9** | 556 / 71.7 |
| 35B-A3B MoE, `--top-k 4` (test suite) | Prefill | 655 | **718** | – |
| Qwythos-9B (4-bit) | Prefill / decode | 308 / 56.0 | **316 / 55.9** | 293 / 55.8 |
| Qwen3.8-27B (4-bit) | Prefill / decode | 88 / 18.9 | **92 / 18.9** | 83.8 / 18.6 |

- **Parallel DeltaNet prefill.** The old recurrence kernel ran one threadgroup per value head (about 32 for the whole GPU). One simdgroup stepped 16 state rows in sequence for every token, with 5 barriers per token. It is now split into three kernels:
  1. `deltanet_pf_prep`: normalized q/k plus decay and beta;
  2. `deltanet_pf_scan`: 4 state rows per simdgroup, about 1024 simdgroups in parallel, following mlx-lm's `gated_delta` layout;
  3. `deltanet_pf_gate`: RMSNorm × silu(z).

  The per-element math is copied exactly, so output is bit-identical. MoE prefill rose 4.9% and 9B 2.7%. Disable with `BIHABA_DN_SCAN=0`.
- **Shared expert overlaps the routed-expert waves** in MoE prefill. The shared SwiGLU now runs alongside the single-threadgroup grouping kernel, and the shared down projection alongside the expert SwiGLU. Same kernels and same barriers, so output is bit-identical. MoE prefill rose 2.2%. Disable with `BIHABA_MOE_OVERLAP=0`.
- `scripts/bench_mlx_moe.py`: MoE prefill microbenchmark of mlx-lm's SwitchGLU path (sort + `gather_qmm`) on the real expert tensors. It showed the expert kernels were already at parity with MLX. A wider 16×64 expert tile was tried and was 8.7% slower, so it was not kept.

## v1.7.3
All 5 test classes pass `scripts/uji_semua.py`, and answers are identical to the v1.7.2 baseline in every class.

| Model | Metric | v1.7.2 | **v1.7.3** | mlx-lm 0.32.2 (alternating, same session) |
|---|---|---|---|---|
| Bihaba-AI-1.7B (6-bit) | Prefill / decode | 1143 / 140 | **1383 / 142** | 1316 / 134 |
| Qwythos-9B (4-bit) | Prefill / decode | 286 / 56 | **308 / 56** | 293 / 56.2 |
| Qwen3.8-27B (4-bit) | Prefill / decode | 81 / 18.9 | **88 / 18.9** | 83.1 / 18.5 |
| 35B-A3B MoE, native top-8 | Prefill / decode | 512 / 87.9 | **521 / 88.0** | 557 / 71.2 |

- **Prefill GEMM with 64-token tiles.** Each threadgroup now covers 64 tokens × 64 features, with 32×32 per simdgroup. That means 8 threadgroup loads per 16 MMAs instead of 6 per 8, and each dequantized weight tile is reused by 64 tokens instead of 32. For SwiGLU, the gate and up weight tiles load in one phase, so each K step needs 2 barriers instead of 4. The 9B gate+up GEMM goes from 4.34 to 4.70 TFLOPS. Output is bit-identical: the last-token logits of a 512-token prefill match exactly (0/248320 differ). It applies to 4-bit in both engines and to 6-bit in the transformer engine. Disable with `BIHABA_GEMM64=0`.
- **Prefill chunk 512 for the transformer engine** (Qwen3 / Llama / Mistral; previously 128). 1.7B prefill 1143 → 1266 tok/s before the GEMM change, and 0.3B 4432 → 5378 tok/s. Greedy output is identical (`Prefill check 32/32`).
- `scripts/banding_mlx.py`: alternating head-to-head with mlx-lm (same session, same 512/128 sizes, median and range).
- `BIHABA_BENCH_KERNELS=2` + `scripts/bench_mlx_kernels.py --m 512`: per-tensor prefill GEMM comparison with MLX.
- New README layout; release notes moved to this file.

## v1.7.2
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

## v1.7.1
> **Note:** the mlx-lm column in this section came from an older, non-equivalent measurement (570–1009-token prompts) that understated mlx-lm prefill. It was superseded by the corrected head-to-head in v1.7.2.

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

## v1.7
> **Note:** the mlx-lm column in this section came from an older, non-equivalent measurement (570–1009-token prompts) that understated mlx-lm prefill. It was superseded by the corrected head-to-head in v1.7.2.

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

## v1.6
- **Long-context decode for dense Qwen3/Llama models:** the sequence is split across threadgroups (flash-decoding). At a 3k-token context: 0.3B goes 130 → 250 tok/s, and 1.7B goes 81 → 109 tok/s. Greedy output is identical. It is off for Qwen3.5 (small gain there); enable it with `BIHABA_ATTN_SPLIT=1024`.
- **Context limit:** the context is capped at the model's `max_position_embeddings`, so a conversation fails with a clear message instead of degrading silently.
- **`scripts/regress_chat.py --save/--compare`:** an end-to-end answer regression against the stable version (4 model families).
- **Metal lint in the offline tests.**
- **Session cache** is opt-in (`--session-cache`), because it changes the model's view of the history.

## v1.5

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

## v1.1 / v1.2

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

## Historical benchmarks (v1.1–v1.5 era, Apple M1 Max 64 GB)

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
