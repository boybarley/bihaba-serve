# Changelog

## v1.10.1
Archived on Zenodo: https://doi.org/10.5281/zenodo.25797678

Faster cold starts for KISI models. A server started after a reboot, or after the file has left RAM, now reaches its first token about twice as fast; a warm start is unchanged. Every number below was measured on an Apple M1 Max (64 GB) from process start to the first streamed token (`sudo purge` before each cold start, median of 3); all ten classes of `scripts/uji_semua.py` pass with identical answers.

| Measured on Apple M1 Max (64 GB) | Result |
|---|---|
| Inkling 2 Mini KISI (15.9 GB), first token from a cold start | 8.13 → **4.15–4.29 s** |
| Qwen3.5-35B-A3B KISI (20.4 GB), same | 10.69 → **5.11 s** |
| Qwen4-35B-A3B KISI (32.2 GB), same | 16.34 → **7.53 s** |
| Warm start, on and off alternating, 5 starts each | Inkling +0.9 %, Qwen3.5-35B +0.3 %, Qwen4-35B −14.4 % (with 64 GB, part of a 32 GB file leaves RAM between starts) |
| Answers with and without | Inkling chat and image greedy 64/64 identical to mlx-vlm; Qwen3.5-35B greedy answers to 3 prompts identical |

- **Inkling from a `.kisi4`: first token after a cold start 8.1 → 4.2 s.** With an empty page cache the warm-up before "ready" faulted the weights in from the SSD page by page (6.6 of 8.1 s). The engine now reads the file with 4 threads in 4 MiB chunks as soon as it is open, the text weights without experts first (1.29 GB in 0.20 s), all 15.9 GB in 2.4 s. When the file is already in RAM nothing is read and the start is as before. Measured on Apple M1 Max, Inkling 2 Mini KISI, `sudo purge` before each start: first token 8.13 → 4.15–4.29 s; warm 2.70 → 2.72 s, five starts each, alternating (+0.9%, within noise); chat and image greedy 64/64 tokens identical to the mlx-vlm reference. `BIHABA_INK_AWAL=0` turns it off, `=n` uses n threads. MLX folders and the other engines are unchanged.
- **Qwen models from a `.kisi4` (`bihaba-kisi`): first token after a cold start 10.7 → 5.1 s.** Same method, now shared in `engines/kisi/kisi_awal.h`. Qwen3.5-35B-A3B KISI (20.4 GB) on Apple M1 Max, `sudo purge` before each start: first token 10.69 → 5.09–5.18 s, all 20.4 GB read in 3.1 s; warm 3.39 → 3.40 s, five starts each, alternating (+0.3%); greedy answers to three prompts identical with and without it from a cold start. `BIHABA_KISI_AWAL=0` turns it off. Only the server (`--daemon`) uses it, so the engine's own benchmarks still measure first use; safetensors folders and the `qwen35` engine are unchanged.

## v1.10.0
Archived on Zenodo: https://doi.org/10.5281/zenodo.25661442

Text-to-image, a draft model for the 27B, faster short prompts, and Inkling 2 Mini as a preview. Every number below was measured on an Apple M1 Max (64 GB); all ten classes of `scripts/uji_semua.py` pass with answers identical to the baseline.

| Measured on Apple M1 Max (64 GB) | Result |
|---|---|
| Krea 2 Turbo, 1024×1024 from text, 8 steps | DiT 148.9 s, image **40.42 dB** against an fp32 reference, content gate **4/4** equal to the official verdict (at most 0.70 s) |
| Mage-Flow-Turbo, 1024×1024 from text, 4 steps | **10.6 s**, image **46.1 dB** against an fp32 reference, gate 0.63 s, 2/2 refusals |
| DBagah draft model, Qwen3.8-27B, greedy, 6 tasks × 200 tokens | decode **1.62×** on average (19.2 → 31.2 tok/s on code), output identical to plain greedy |
| Same, against mlx-dspark 0.21.4 at its fastest setting | **31.0 vs 24.3 tok/s** (1.28×; 1.34× in a second run) |
| First token, Qwen3.8-27B, prompts of 9 / 26 / 40 tokens | 570 → **158**, 581 → **393**, 851 → **521** ms |
| First token, Qwythos-9B, a 9-token prompt | 153 → **50** ms |
| Voice assistant, first audio after the question | 295 → **235** ms |

- **Text-to-image.** `--image-model` serves Mage-Flow-Turbo or Krea 2 Turbo at `/v1/images/generations` (OpenAI-compatible, base64 PNG, with `seed` and `steps`), and the Web Console has a 🎨 studio. Everything runs on native Metal engines: `bihaba-mage` (DiT and VAE) and `bihaba-transformer` (text encoder and content gate); Krea's prompt is encoded in fp32 on the CPU, because the sampler amplifies the 0.3% error of an fp16 encoder from 40 to 33 dB. The content gate is mandatory and fail-closed: an engine error or an unclear verdict blocks the prompt (`400 content_policy_violation`). Every image carries an invisible Gaussian-Shading watermark, and the same seed gives the same image.
- **Krea 2 next to a large chat model.** When the chat model, the DiT (about 26 GB) and the gate do not fit together, the DiT is released before the gate starts, and the chat engine is paused while the image is drawn. A chat request wakes it, and its conversations stay. With Qwen3.5-35B-A3B: chat answers identical before, during and after drawing, with the session cache reused; a chat during drawing takes 14–22 s instead of under 1 s, and each new prompt loads the DiT again (19–38 s). An image engine that stops now reports its exit code or signal and its last lines.
- **DBagah draft model (opt-in).** `--draft incoai/Qwen3.8-27B-DFlash2` for Qwen3.8-27B dense: a native DFlash 2 drafter (5 bidirectional layers, 8-token blocks, weights quantized to 4-bit at load) with an adaptive draft width, and VB8, a new kernel that verifies 8 tokens in 109 ms (one token: 52 ms). Every emitted token is still the main model's choice. Through the server: greedy 1.64×, temperature 0.6 1.10×; chat and summaries at temperature 0.6 were 2–4% slower, so it stays off by default. Not used for seeded requests, image prompts or MoE models. Drafter weights by incoai (Apache-2.0), DFlash architecture by Z Lab (MIT).
- **Faster first token on short prompts** (dense Qwen3.5). The end of a prompt is read 8 rows at a time with VB8 when the measured cost table says it saves more than 3%; `BIHABA_PF_EKOR=0` turns it off. MoE, Qwen4 and image prompts are unchanged.
- **Inkling 2 Mini (preview).** A new engine, `bihaba-inkling` (`inkling2`, `inkling2_loop`): text, image input, tool calls and an engine-side session cache, from an MLX folder or a `.kisi4` (KISI 4.4 draft, profile family 4). It is not yet part of `scripts/uji_semua.py`.
- `serve` checks that the port is free before it loads a model.
- **`--top-k` is no longer recommended for mixture-of-experts models.** The README examples ran Qwen3.5-35B-A3B with `--top-k 4`. Measured on 160 automatically graded questions (8 skills × 20, one seed, thinking off): unset (8 experts) 104/160 correct and 17/20 word problems at 102.9 tok/s; `--top-k 6` 94/160 and 3/20 at 101.1 tok/s; `--top-k 4` 70/160 and 6/20 at 118.1 tok/s. The examples now leave it unset. The engine is unchanged, and the test suite keeps `--top-k 4` for its MoE class so the baseline stays comparable.

## v1.9.7
Archived on Zenodo: https://doi.org/10.5281/zenodo.25403953

Image input and 27B models from a single KISI file. Every number below was measured on an Apple M1 Max (64 GB); all classes of `scripts/uji_semua.py` pass with answers identical to the baseline, and `scripts/cek_fork_bihaba.py` shows the Bihaba engine identical to qwen35.

| Measured on Apple M1 Max (64 GB) | Result |
|---|---|
| Image + prompt, `.kisi4` vs its MLX folder, 48 tokens: Qwen3.8-27B (default settings) | **48/48 identical**, ViT 185 vs 179 ms |
| Same for Qwen4-35B-A3B (same kernels on both paths) | **48/48 identical**, ViT 183 vs 183 ms |
| Text, Qwen3.8-27B `.kisi4` vs its MLX folder, 3 prompts × 3 modes | **9/9 identical**, decode 19.3 vs 19.1 tok/s |

- **Image input from a `.kisi4`.** `bihaba-kisi` loads the vision tower (`visual.*`, kept by `kisi-convert --visi bawa`) from the file, with `config.json` and `preprocessor_config.json` from its embedded files, and tells the server it accepts images. A tensor stored flat (more than 4 dimensions) gets its source shape from the provenance card. `scripts/cek_kisi_vision.py` checks that an image gives the same tokens from the `.kisi4` as from its MLX folder.
- **27B models from a KISI file.** The KISI reader follows kisi-format 4.3.4: in a file read as minor 3, `heads` need not divide `dim` (rule H06, section 12), so Qwen3.5-27B and its fine-tunes (`dim` 5120, 24 heads of 256) load from a `.kisi4`. Minor 0–2 keep the 4.2 rule; conformance kit 4 (99 vectors) and kit 3 pass. Qwen3.8-27B 4-bit, written by kisi-convert 0.4.1: tokens identical to the MLX folder in 9/9 runs, decode +1.0 %.
- CI: the runner installs `jinja2`, so the two chat template tests run there too (all 146 offline tests pass); `actions/checkout` v5.

## v1.9.6
Qwen4 MoE now runs from a single KISI file. The engine `bihaba-kisi` reads profile family 3 as frozen by kisi-format 4.3.3 (section 11), and the file is written by kisi-convert 0.4.0 from the MLX checkpoint, vision tower included. Every number below was measured on an Apple M1 Max (64 GB) with Qwen4-35B-A3B 4-bit. All classes of `scripts/uji_semua.py` pass with answers identical to the baseline, and `scripts/cek_fork_bihaba.py` shows the Bihaba engine identical to qwen35.

| Measured on Apple M1 Max (64 GB), Qwen4-35B-A3B 4-bit | Result |
|---|---|
| Conversion by kisi-convert 0.4.0 (kisi-format 4.3.3 rules W03, W04) | **pass**, 2604 tensors byte-identical to the MLX folder, vision included, 30.0 GB |
| Tokens, `.kisi4` vs the MLX folder, 3 prompts × 3 modes, same kernels on both paths | **9/9 identical** |
| Decode speed, `.kisi4` vs folder (median) | 72.5 vs 72.9 tok/s (**−0.5 %**) |
| Cold start (`sudo purge` before each load), load time | 5053 vs 5075 ms (**+0 %**) |
| Tensors copied for alignment at load: `.kisi4` vs folder | **0 vs 5** |

With default settings 8 of the 9 runs are identical: five router tensors of the folder are not on a 16-byte boundary, so the folder takes an older matrix-vector kernel for them, while the `.kisi4` (every tensor on a 64-byte boundary) takes the newer one. With the same kernels on both paths every token matches.

Archived on Zenodo: https://doi.org/10.5281/zenodo.25386071

- **Qwen4 MoE from a KISI file.** A family 3 profile with the Qwen4 extensions (hyper-connections, PLE with n-gram tables, indexer, output gate) loads from a `.kisi4`:
  - the hyper-parameters come from the profile extension, with the meanings of kisi-format 4.3.3 section 11.1; `ple_layers` bit *i* is layer id *i* + 1, `output_gate` 0 is a SiLU gate and 1 a sigmoid gate;
  - the n-gram hash seed is fixed at 1234 (section 11.2); an embedded `config.json` naming another seed is rejected, and no value that section fixes is taken from it;
  - the tensor names are those of section 11.3, the MLX module paths: `L<i>.attn_hyper_connection.*`, `L<i>.mlp_hyper_connection.*`, `L<i>.ple.*`, `L<i>.self_attn.indexer.*` and `hyper_connection_mixer.*`;
  - the router runs on the same kernel as from the MLX folder; the n-gram tables stay outside the GPU segments, as for safetensors;
  - a profile with only part of the Qwen4 extension set is rejected.
- `scripts/cek_kisi_identik.py` checks that a `.kisi4` gives the same tokens as its MLX folder in every mode (greedy with and without speculation, seeded sampling), within ±3 % decode speed. Each model runs as one warm block, so two large models alternating on one machine do not measure page-cache refills.
- Diagnostics for Qwen4: `BIHABA_Q4_DUMP_STEP=k` dumps the residual streams at decode step *k*, and `BIHABA_Q4_DUMP_MOE` adds router logits, top-k experts and weights, the shared expert gate and output, and the MoE input per layer.

## v1.9.5
A `.kisi4` is now a true single file: the server loads it alone in its folder, with the tokenizer, chat template and end-of-turn tokens taken from the file itself. Every number below was measured on an Apple M1 Max (64 GB) with Qwen3.5-0.8B 4-bit, using a file written by bihaba-convert 0.3.0 with an embedded state and self-test. All classes of `scripts/uji_semua.py` pass with answers identical to the baseline, and `scripts/cek_fork_bihaba.py` shows the Bihaba engine identical to qwen35.

| Measured on Apple M1 Max (64 GB), Qwen3.5-0.8B 4-bit | Result |
|---|---|
| `.kisi4` alone vs the same file next to `tokenizer.json`, greedy, 3 prompts | **token-identical** (64/64, 12/12, 64/64) |
| Tensors copied for alignment at load: `.kisi4` vs the same model as `.safetensors` | **0 vs 187** |
| Peak RAM of `bihaba-kisi`, 8 generated tokens: `.kisi4` vs `.safetensors` | **69–110 MB vs 828 MB** |
| First request through the server, embedded state (868-token system prompt) vs none | **28 ms vs 290 ms (10.3×)** |
| Engine time to first token, state vs full prefill / state load | 33.8 vs 261.5 ms (**7.73×**) / 5.8 ms (**2.2 %**) |
| Embedded self-test (KISI section 19), `bihaba-kisi --selftest` | **pass**, 128/128 logits within tolerance |

Archived on Zenodo: https://doi.org/10.5281/zenodo.25369280

- **A `.kisi4` is now a true single file for the server.** When the model folder has no `tokenizer.json`, the server takes the tokenizer and chat template from the files embedded in the `.kisi4` (KISI section 18). They are extracted once to `~/.cache/bihaba-serve/kisi/<key>/` (folder 0700, files 0600), where the key is a hash of the embedded names and their SHA-256, so a changed file gets a new folder. A `tokenizer.json` next to the file still wins. The engine prints which source it used. The engine also takes its end-of-turn tokens from the embedded `generation_config.json` and `tokenizer.json` when the folder has none, so a lone `.kisi4` stops at `<|im_end|>` exactly like the same file next to its tokenizer.
- The engine prints one load line for every model, `▸ muat: N tensor langsung dari berkas (tanpa salinan), M disalin untuk perataan`, so zero-copy loading can be compared between KISI and safetensors.
- README: the KISI paragraph links to the published format repository, [boybarley/kisi-format](https://github.com/boybarley/kisi-format), with its Zenodo DOI (specification 4.3.2).

## v1.9.4
A KISI file can now carry a ready system prompt. When the server loads a `.kisi4` with embedded prompt state (KISI 4.3 §6), the first request that uses that system prompt skips its prefill. The state is checked once at load against the file's own `cek`, bit for bit when this engine wrote it. The engine passes every Level 3 test of KISI package 5, and the reader follows KISI 4.3.1. All classes of `scripts/uji_semua.py` pass with answers identical to the baseline.

| Measured on Apple M1 Max (64 GB), Qwen3.5-0.8B 4-bit, system prompt 868 tokens | Result |
|---|---|
| First request through the server, embedded state vs full prefill (`max_tokens` 1) | **49 ms vs 288 ms** (5.9×) |
| Engine TTFT, state vs full prefill (`--state-ttft`, prefill chunk 2048) | 44.3 vs 268.2 ms (**6.05×**) |
| State load / prefill it replaces | 5.8 / 252.7 ms (**2.3 %**) |
| State + user turn vs one prefill of the whole prompt | **bit-identical** |
| KISI package 5, Level 3 (profile v2, S03, teacher forcing, greedy) | **all pass**, 64/64 greedy tokens |

Archived on Zenodo: https://doi.org/10.5281/zenodo.25331923

### Server: embedded KISI states are used automatically
- **When the server loads a `.kisi4`, every embedded state that passes S01/S02 and its `cek` becomes a prefix checkpoint.** States written by this engine are checked in class 1, any other state in class 3.
  - The check runs once at load: restore the state, process `ids[t − 1]`, compare with `cek`, then snapshot at position t.
  - A prompt that starts with the state's `ids` skips that prefill through the existing checkpoint lookup, so there is no new API. The client only sends the same system prompt.
  - These checkpoints are pinned, so the LRU of the per-message checkpoints never evicts them. They are not written to the disk tier, because they already live in the file.
  - A state that fails is logged and not used. The file stays valid.
  - Off when checkpoints are off (`BIHABA_CKPT_MB=0`).

### KISI 4.3.1
- The reader follows KISI 4.3.1. It is a text-only revision of 4.3.0, approved 17 Dec 2026, that rewords the S03 test (a `cek` change of more than 0.05 · R, with the correct `cek` carried in the test material) and adds this engine's package 5 results to the conformance note.
- No rule, rule ID, kit vector or reader behaviour changes, so the code is unchanged apart from a comment. Kit 4 still passes 97/97, Level 2 19/19.

### Bihaba engine: writing embedded state, class 1, and TTFT measurement
- **`--state-export IDS.i32 DIR`** has the engine compute a state for a prompt and write it in the layout of KISI 4.3 §6:
  - the prefill runs on the server path (`prefill_range`, `prefill_chunk`);
  - the snapshot is converted back to `delta` `[nv, dk, dv]` F32, `konv` `[C, conv_k − 1]` F16 and k/v `[t − 1, kv_heads, head_dim]` F16;
  - `cek` is computed from `ids[t − 1]`;
  - `state.json` records the engine identity and its precision.
- **`scripts/tanam_state_kisi.py`** writes a `.kisi4` that carries the engine's own states:
  1. the package converter (profile version 2) writes the base file;
  2. each system prompt is tokenized with the model's chat template and checked to be a token prefix of a full chat prompt;
  3. the engine exports the state;
  4. the converter runs again with the `state.*` tensors and the card's `state` entry (engine, precision, `value_root`);
  5. `value_root` must equal the base file's, and every state must be `ok`.
- **Class 1:** a state whose card names this engine (`bihaba-kisi (bihaba-serve, Apple Metal)`) is checked bit for bit, so the top 8 ids and their f32 values must be identical. Any other state is checked in class 3.
- **`--state-ttft NAME IDS.i32 N_USER [REPS]`** measures time to first token for one cold prefill of the whole prompt against state load + `ids[t − 1]` + `cek` + user-turn prefill. It also reports the load time against the prefill the state replaces, for criteria (c) and (d). Medians follow one warm-up, and the first token must be the same on both paths.
- `scripts/persona_kisi_1000.json`: an Indonesian shop-assistant system prompt of about 1000 tokens, for criterion (c) on Qwen3.5-0.8B.
- **Measured on Qwen3.5-0.8B (MLX 4-bit g64 → KISI profile version 2, M1 Max), persona of t = 868 tokens + a 44-token user turn:**
  - the state written by this engine is 30.2 MB, has `value_root` equal to the base file's, and gets `ok` from the reference reader;
  - loading it passes `cek` class 1 bit for bit;
  - **criterion (c):** TTFT is 268.2 ms for a full prefill and 44.3 ms from the state, so **6.05×** at the server's `prefill_chunk` 2048 (7.94× at the CLI default of 128), against a threshold of 5×;
  - **criterion (d):** load takes 5.8 ms, **2.3 %** of the 252.7 ms prefill it replaces, against a threshold of 10 %;
  - the first token is the same on both paths;
  - **criteria (a) and (e):** both are bit-identical (class 1) on the 0.8B as well, so the state path plus the user-turn prefill gives the same bits as one prefill of the whole prompt;
  - "cold" here means a new process; the file was not evicted from the macOS cache (that needs `sudo purge`).
  - **Through the server (port 8091, API, `max_tokens` 1, temperature 0):** the persona with the embedded state takes 49.1 ms for 890 prompt tokens. The same persona with one character in front (no prefix match) takes 287.5 ms for 891 tokens, a full prefill. A repeat of the first request takes 29.5 ms, served from the live cache.
  - **What this does not claim:** a running server already reuses a system prompt it has seen through its in-RAM snapshot (about 0.4 ms). The embedded state helps the first request after a load, a restart, another machine, or a persona the server has not seen yet.

### Bihaba engine: KISI 4.3 embedded state, Level 3 test modes (package 5)
- **`kisi_state_snapshot`** turns `state.<name>.*` into the engine's own snapshot:
  - `delta` `[nv, dk, dv]` F32 is transposed to the engine's `[nv, dv, dk]`;
  - `konv` `[C, conv_k − 1]` is reordered to `[conv_k − 1, C]` f16;
  - k/v `[t − 1, kv_heads, head_dim]` go to the per-head f16 cache;
  - the source dtypes F32, F16 and BF16 are converted on load.

  Only a state whose reader verdict is `ok` (not S01/S02) is loaded.
- **`cek` class 3 (§6) in the engine:** after the state is restored the engine processes `ids[t − 1]` itself and checks the top 8 against `cek`. If the check fails, the state is not used, and the engine recomputes from `ids`.
- **Test modes** (token ids in, f32 logits or i32 tokens out, for the package's `cek_state.py`):
  - `--state-tf NAME IDS.i32 OUT.f32`: teacher forcing from the state (`-` = the state's own ids, one row = z for `cek`);
  - `--state-gen NAME IDS.i32 N_USER N OUT.i32`: the user turn as one prefill, then N greedy tokens;
  - `--state-banding IDS.i32 T N_USER A.f32 A0.f32 E.f32`: the engine's own state with a snapshot round trip (A), the same batches without it (A0), and one prefill of the whole prompt (E), for criteria (a) and (e).
- `BIHABA_STATE_PAKSA=1` keeps a state in use even when `cek` fails. It exists only to test the "state used" path with package 5's persona_a, whose `cek` was changed on purpose.
- **`scripts/uji_paket5.sh PAKET_DIR`** runs steps 2–7 of package 5 against `build/bihaba-kisi` and the package's `cek_logit.py` / `cek_state.py`.
- **Package 5 on M1 Max: every step passes.**
  - Engine precision: activations, KV and konv f16; DeltaNet memory f32; accumulation f32.
  - Profile version 2 without `config.json`: 0.16% of the range, top-5 99.6%, arg-max 150/151 with one reference near-tie. The main file and `_profil_saja` give bit-identical logits.
  - persona_b (konv BF16, k/v F16, t = 417): the state loads in 0.5 ms and `cek` passes class 3 at 0.07% of R. Teacher forcing over 108 rows reaches 0.20% of the range, arg-max 108/108, and greedy decoding matches 64/64 tokens.
  - persona_a (`cek` sign bit flipped): the engine's class 3 check fails at 1.21 R, so it recomputes from `ids`, and the recomputed z passes against the correct `cek`. With the state forced in use, z passes at 0.06% of R, teacher forcing reaches 0.21% of the range over 91 rows, and greedy decoding matches 64/64.
  - **Criterion (a):** the engine's own state through a snapshot round trip is bit-identical to the same prefill without one (class 1).
  - **Criterion (e):** state + user turn as one prefill is bit-identical to one prefill of the whole prompt (class 1) for both personas. The prefill path gives the same bits whatever the batch boundary. Measured on the 2-layer mini model; to be confirmed on 0.8B.
- Server use of embedded states (registering them as read-only prefix checkpoints) follows after these tests pass.

## v1.9.3
bihaba-serve now runs single-file KISI models. The `bihaba-kisi` engine runs Qwen3.5 dense and MoE-hybrid models from one `.kisi4` file, zero-copy, at the same decode speed as the `.safetensors` folder, and stays token-identical to the qwen35 engine. Its reader is the independent second reader of KISI 4.3.0 and passes conformance kit 4 on Linux and macOS. Three speed ideas for small models were measured against thresholds set beforehand and closed. All classes of `scripts/uji_semua.py` pass with answers identical to the baseline.

| Measured on Apple M1 Max (64 GB) | Result |
|---|---|
| Qwythos-9B as KISI vs MLX safetensors | 927 tensors byte-identical, greedy 9/9 identical, same speed, self-test LULUS |
| Cold start, Qwythos-9B | KISI 236–259 ms (all rules checked) vs safetensors 245 ms |
| Qwen3.5-0.8B KISI vs mlx_lm 0.32.2, decode | QPACK4 1.20×, QPACK8 1.31×, Q8 253.1 vs 207.1 tok/s; BF16 and Q8 greedy 128/128 identical to MLX |
| KISI 4.3 conformance kit 4 | 97/97, Level 2 19/19, rule IDs 78/78 (Linux and macOS) |
| Bihaba engine vs qwen35 (`cek_fork_bihaba.py`) | identical in greedy, speculative and sampled decoding, +0.0% speed |

Archived on Zenodo: https://doi.org/10.5281/zenodo.25316117

### KISI 4.3.0 final (17 Dec 2026)
- The reader is now the reader of the final 4.3.0 text: the frozen draft v4 became final unchanged, the kit vectors are byte-identical (only the MANIFEST status changed), and the reader passes kit 4 (97/97, Level 2 19/19, rule IDs 78/78) on Linux and macOS.
- The engine banner says "KISI 4.3 zero-copy" for minor 3 files.
- README: a short section on `.kisi4` model files under Supported models.

### KISI 4.3 frozen draft v2: embedded state rules and A2
- **Embedded state (§6, rules S01 and S02)** in the reader, written from the text of §6 and KSESI-003 §3:
  - S01: name not `[a-z0-9_]{1,32}`, a part missing or unknown, wrong dtype (`delta` F32 only; `konv`, `k`, `v` F32, F16 or BF16), shape or layer, no profile of family 1, 2 or 3, `pos` ≠ t − 1, or t < 2;
  - S02: no `state` entry in the card for the name, or its `value_root` is not the file's;
  - both reject the state, never the file;
  - `kisi_cek dump --spek 4.3` adds `"states": {"<name>": "ok" | "S01" | "S02"}` only when the file has `state.*` tensors.
- **`value_root` (A2):** `config.json` is included only for a profile of family 1, 2 or 3 with version 1.
- **Kit version 4, frozen draft v4 (97 vectors):** 97/97, Level 2 19/19, all 78 rule IDs equal to MANIFEST. Kit 3 under 4.3: 134/134 + D03, Level 2 15/15. As a 4.2 reader the output is unchanged.

### MTP for Qwen3.5-0.8B: offline acceptance measurement first
- `scripts/ukur_mtp_q35.py` (new) measures one-draft MTP acceptance with mlx-lm before any kernel is written: prose, chat and code, 128 greedy tokens each, teacher-forced like a verify step. The MTP layer is the same mlx-lm attention `DecoderLayer` class as the main model, loaded from the `mtp.*` tensors of the original HF folder (`--mtp-dari` for MLX conversions).
- Two structure details are tested as variants and the best is chosen: hidden state before or after the final norm, and the concat order (e, h) or (h, e).
- The draft head can be cut to the first K vocab ids, because the draft is only a proposal and the main model still verifies with the full head. On the 0.8B the full head (V 248320) costs far more than one MTP layer.
- The threshold is set before measuring: go to the engine only if the median estimated speedup over the 3 prompts is at least 1.25× for some K.
- **Result on Qwen3.5-0.8B (M1 Max): not met, MTP for the 0.8B is deferred.**
  - Structure confirmed: hidden after the final norm, concat (e, h): 48.0% on chat. The (h, e) order gives 0%, and the hidden before the norm gives 43.3%.
  - First-draft acceptance with the full head: prose 48.0%, chat 48.0%, code 82.7%. Cutting the head to K ids lowers acceptance on prose and chat (K 65536: 33.9% and 37.0%).
  - Best median estimate is 1.15× (K 65536), against the 1.25× threshold. Code alone reaches 1.39–1.54×, but n-gram speculation already covers much of code.
  - The decision does not hinge on the assumed costs: even with a free draft head, prose and chat give (1 + 0.48) / (1.11 + 0.04) = 1.29× at best, and any realistic head cost (the head is about a quarter of the 0.8B weights) pulls the median below 1.25×.
  - Same pattern as Qwen4 (47% / 65% / 94%) and the 27B: on everyday text one MTP draft is accepted only about half the time, which is too little to pay for the verify step.

### Bihaba engine: KISI family 3 (Qwen3.5 MoE hybrid)
- **`.kisi4` files with profile family 3** run on the existing qwen35 MoE kernels.
  - 3D QPACK experts `[E, N, K]` are mapped without copying, with the same per-expert strides as the safetensors path.
  - The router, the shared expert and its gate come from `L<i>.mlp.<MLX suffix>`.
- **Refused as unsupported:** the Qwen4 extensions (hc, PLE, n-gram, indexer, output gate), and MoE without `norm_topk` or without a shared expert.
- **Package 4 checks:**
  - `mini_yarn_mlx4` passes `cek_logit --profil setengah` (0.16% of the range, arg-max 150/151 with one reference near-tie) and `--selftest` (20/20, 256/256). If YaRN is ignored, 11 arg-max values differ.
  - `mini_produksi_mlx4_mtp` gives bit-identical logits to `mini_produksi_mlx4`, so extra `mtp.*` tensors change nothing.

### KISI 4.3 (frozen draft): independent second reader
- **`kisi_reader.h` reads minor 3** (KISI 4.3 frozen draft), written from the draft text and not from the reference code.
  - Profile version 2 with rule R05: RoPE type and YaRN fields, mrope, EOS list, sampling defaults with the single unset NaN `0x7FC00000`, and MTP layer indices.
  - R02 for version 2. H04, H07 and H10 for minor 3.
  - Strict JSON J01–J03 for the card and the self-test of minor-3 files.
  - `value_root` (§5), added to the Level 2 output.
  - `set_reader_minor(2)`, or `kisi_cek … --spek 4.2`, reads exactly as the 4.2 reader.
- **Kit version 4:** 76/76, Level 2 10/10, rule IDs 66/66. Kit 3 under 4.3 (with overrides): 135/135, 15/15, rule IDs 120/120. As a 4.2 reader: 135/135, 15/15.
- **Ambiguities found in the draft text** (reported to bihaba-creator, see the report):
  - the Level 2 key names of profile version 2;
  - `value_root` for a file without a profile;
  - no rule ID and no vector for "version 2 needs `compat_minor` 0";
  - bit-zero versus numeric zero for float fields;
  - J01 precedence over P01/V01.
- **Bihaba engine with profile version 2:** RoPE (default, YaRN) and the EOS list come from the profile; `config.json` is no longer needed. Linear RoPE and YaRN without `truncate` are reported as unsupported rather than run with a wrong RoPE.

### KISI: heavy validation runs alongside GPU setup (cold start)
- **Qwythos-9B in KISI started 320 ms cold against 245 ms for safetensors.** Warm validation of the 5 GB file took about 90 ms. Most of it went to the embedded 20 MB `tokenizer.json` (SHA-256, JSON check) and the root hash over the meta zone.
- **`kisi::File::open(path, defer_heavy = true)`** checks every rule except three, which `finish()` checks later:
  - C02/C03 of embedded files other than `config.json`;
  - the root hash (D02);
  - the signature (G02).

  The Bihaba engine runs `finish()` on a thread while it builds GPU buffers. It joins before "Ready" and rejects the file if any rule fails, so nothing is computed before every rule has passed.
  - All bounding rules are still checked before any byte is used.
  - `config.json`, which the engine reads for RoPE, is checked before use.
- **Measured on Qwythos-9B:** cold start 320 → 260–280 ms, against 235 ms for safetensors.
- **The meta hash (H11) is deferred too.** FNV-1a is serial (each byte depends on the previous) and costs about 30 ms on a 26 MB meta zone. H11 guards against accidental damage and is not a bounding rule, so the reader stays memory-safe without it.
- Kit v3 passes in both modes (deferred: 63/63, 10/10, 61/61; the one remaining minor-2 vector is D03, verify mode). `kisi_cek` (non-deferred) is unchanged. On the synthetic 0.8B-sized file (portable SHA) the blocking part drops from 166 to 27 ms.
- The load banner now says "KISI 4.2" for minor-2 files.

### KISI: RoPE scaling from the embedded `config.json` (fixes YaRN models)
- **Found on Qwythos-9B:** profile version 1 has no field for RoPE scaling. The engine therefore built plain RoPE for a model whose `config.json` says YaRN (factor 4, `original_max_position_embeddings` 262144, `mrope_interleaved`).
  - Logits shifted slightly at every position, although all 927 tensors were byte-identical to the MLX checkpoint.
  - Greedy text split from safetensors at near-ties (80/96, 5/8, 96/96), and `--selftest` exceeded atol in 9 of 256 pairs, with arg-max still 24/24.
- **Fix:** when the file carries the original `config.json` (minor 2 `files` section, covered by SHA-256 and the root hash), the engine takes the RoPE parameters from it.
  - These are `rope_type`, `factor`, `original_max_position_embeddings`, beta, `attention_factor` and mrope.
  - `rope_theta` and the rotary factor still come from the profile, which is normative; a disagreement prints a warning.
  - Profile version 2 (rope fields, draft 4.3) will make this explicit.

### Bihaba engine: Level 3 self-test from the file (`--selftest`, KISI 4.2 §19)
- **`bihaba-kisi FILE.kisi4 --selftest`** runs the `generate` cases of the file's embedded self-test with teacher forcing: `input_ids`, then `greedy_ids[0 … k−1]`.
  - At each step the arg-max must equal `greedy_ids[k]` where the reference margin is at least `min_margin`.
  - Every reference pair must satisfy `|z[id] − logit| ≤ atol`.
  - It prints one JSON line: cases passed, arg-max steps checked and correct, pairs within atol, the worst difference as a fraction of atol and of the engine's logit range.
  - Exit code 0 means LULUS. The `tokenize` and `chat` cases need the tokenizer and the template, so they are counted but not run here.

### `.kisi4` in the server
- **`detect_model(FILE.kisi4)`** gives engine `kisi` (`build/bihaba-kisi`), template `qwen35`, and layers and dim from the 16 KiB header.
  - The engine itself validates every rule and reports valid-but-unsupported files.
  - Tokenizer and chat template come from the file's folder (`model_dir`), as for the engine.
- **`scan_models_dir`** (`--models-dir`, `list`) lists every `.kisi4` as its own model, by file stem, so the BF16, Q8 and QPACK files in one folder sit side by side.
  - A stem that appears twice is qualified with its folder.
  - Shards (`.kisi4s`) and HF folders without weights are skipped.
- **Engine `kisi` follows the qwen35 policies** (`QWEN35_FAMILY`): token-exact session cache, disk checkpoints, prefill chunk size.
  - The model size estimate for a file is the file size.
- **Faster validation of minor-2 files at load.**
  - Embedded JSON files (C03) are validated by a streaming checker with the same `json.loads` semantics, without building a tree. `tokenizer.json` can be over 10 MB.
  - On Apple platforms SHA-256 (root hash, embedded files, verify mode) uses CommonCrypto, which runs on the CPU's SHA instructions; the portable code stays for Linux and tests.
  - Synthetic 0.8B-sized file (248k-entry tokenizer, 8.7 MB embedded `tokenizer.json`) on Linux with portable SHA: 249 → 182 ms. Of the remainder, 103 ms is the portable SHA-256 over about 22 MB.
  - Kit v3 still passes 135/135, Level 2 15/15.
- **`scripts/cek_kisi_server.py`:** runs a `.kisi4` through `EngineDaemon` the way `/v1/chat/completions` does, against the same model as MLX safetensors on the qwen35 engine.
  - 3 prompts × greedy spec 7, greedy spec 0 and seeded sampling.
  - Pass: non-empty answers, a clean start and stop, and greedy with speculation equal to greedy without. Agreement with the reference is reported, not required.
- **Measured step cost against tokens per step** (Qwen3.5-0.8B QPACK4, `--profile`): M = 2 costs 1.11× M = 1, M = 8 costs 2.28×.
  - One draft token per step is the sweet spot for speculative decoding and MTP on small models.
  - M = 3 → 4 jumps from 1.55× to 2.12× while 4 … 8 stay flat, which points to a kernel switch worth tuning later.

### Bihaba engine, phase 0–1: where the 3 ms per token goes on small models (measured; the fusion was withdrawn)
- **Phase 0 attribution (Qwen3.5-0.8B QPACK4, decode M = 1):** GPU time is 2.97 ms per token.
  - Pure dispatch overhead is 0.36 ms (12%) and CPU encode 0.10 ms.
  - Removing all 196 barriers would save 1.07 ms (36%).
  - Bandwidth use is 42%. Pipelined decode reaches 333.7 tok/s, against 292.8 without the pipe, with identical tokens.
- **Phase 1 attempt: RMSNorm fused into the FFN SwiGLU (`dense_swiglu_4b_m1w_norm`).**
  - The norm was recomputed per threadgroup in `rms_norm`'s exact summation order. Logits were bit-identical, and 24 barriers per token went away.
  - Attempt 1 (fixed 16 KiB threadgroup memory, 4 rows per threadgroup): 342.5 → 278.8 tok/s.
  - Attempt 2 (memory sized to dim, 16 rows per threadgroup): 334.1 → 327.4 tok/s (−2%), short of the +3% bar set beforehand.
  - Withdrawn, and the engine is restored.
- **What this shows:** the "barrier" cost is the dependency chain itself, not the barriers. GPU time with all barriers removed was 1.90 ms both with and without the fusion. Fusing dependent steps only moves the wait into the kernel prologue.
  - On small models this per-layer cost (about 60 µs) belongs to the model's depth, not to a missing engine optimisation.
  - The design guide now treats fewer, wider layers as the reliable lever for small KISI models.

### KISI 4.2 (format_minor 2) in the reader and the Bihaba engine
- **`kisi_reader.h` reads minor 2:** integrity fields, `tensor_ext`, QPACK (2–8 bit, groups 32/64/128, bit-exact values `fl32(fl32(s·q) + b)`), shards (`.kisi4s`, header SHA-256 and set id), embedded files (C01–C03), self-test (V01–V02), machine-readable provenance (P02), profile family 3 (R04), root hash (D01–D02) and Ed25519 signature (G01–G02). `MINOR_MAX` is 2.
  - JSON rules follow Python `json.loads`, which the reference reader uses (for example `"version": 1.0` and `"signing": null`).
- **Forward compatibility (`compat_minor`, spec 4.5, package 2 v3):** a newer-minor file that declares 2 ≤ `compat_minor` ≤ 2 is read as minor 2.
  - Its newer section slots, `flags`, `pad` and header bytes 492… are ignored.
  - Meta hash, root and signature are still checked, and they cover those bytes.
  - Shard headers carry the main file's `format_minor`.
  - `dump` adds `format_minor` and `compat_minor`.
  - Kit v3: 135/135 (minor 2 62/62), Level 2 15/15, all 120 invalid vectors rejected with the manifest's rule ID.
- **`kisi_cek verify FILE`:** rule D03, hashes every tensor's bytes against its SHA-256.
- **Conformance kit v2 (package 2):** minor 0 63/63, minor 1 10/10, minor 2 54/54, Level 2 14/14. All 113 invalid vectors are rejected with the exact rule ID from the manifest. The `dump` output of all 9 mini models in package 2 equals `ref/kisi_ref.py dump`, value digests of QPACK tensors included, and `verify` passes on all 9.
- **Bihaba engine runs QPACK:** QPACK is the MLX affine bitstream, so 2/3/4/8-bit weights with groups 32/64 run zero-copy on the existing kernels.
  - Scales and biases of the majority type (FP16 or BF16) stay zero-copy; F32 scales, or a minority type, are converted once at load.
  - 5/6-bit and group 128 are reported as unsupported, never as damaged; so are sharded files.
  - The engine keeps its fixed kernel shapes (head_dim 256, DeltaNet key head 128). The package's mini models (head_dim 32) are therefore reported as unsupported architectures.
- **`scripts/cek_bentuk_kisi.py`:** checks a planned model shape (HF `config.json` or KISI profile keys) against the Bihaba engine before training.
  - WAJIB rules are those the engine enforces: attention head_dim 256 and RoPE 64, DeltaNet key head 128, conv 4, 2/3/4/8-bit with groups 32/64, MoE limits.
  - CEPAT rules are missed fast paths: 4-bit fused projections, MMA (multiples of 64), split-G (even GQA ratio).
  - BF16 DeltaNet `a`/`b` (as the KISI converter writes them) skip the fused 4-bit input projection, but cost nothing measurable on Qwen3.5-0.8B. The same model as MLX 4-bit safetensors (a/b 4-bit) and as KISI QPACK4 (a/b BF16) decodes at 291.5 vs 291.1 tok/s in the same engine, with identical greedy tokens, so there is no rule for it.
  - It also estimates the bytes read per decoded token, the output head's share of them, KV per token and the DeltaNet state size.
- **`banding_kisi_mlx.py`** also measures `qwen35-08b_qpack4/8.kisi4` when present. The MLX side quantises the same matrices as the KISI converter (all except DeltaNet `a`/`b`): QPACK b-bit group g against `nn.quantize` b-bit group g, which is byte-identical; Q8_0 against 8-bit group 32.
- **Measured against mlx_lm 0.32.2 (M1 Max, Qwen3.5-0.8B, 96-token prompt, 128 greedy tokens):** BF16 prefill 41.0 vs 49.8 ms and decode 157.7 vs 149.1 tok/s; Q8 prefill 36.0 vs 47.1 ms and decode 253.1 vs 207.1 tok/s. All 128 greedy tokens are identical to MLX in both formats.

### Bihaba engine runs KISI 4.1 files (Qwen3.5 hybrid, profile family 1)
- **`bihaba-kisi MODEL.kisi4 …`:** the engine opens a `.kisi4` file directly. `kisi::File` checks every container rule first, maps the file read-only, and the whole payload becomes one Metal buffer with no copy.
  - Hyper-parameters come from the KISI profile, which is normative; tokenizer and EOS come from the file's folder.
  - Valid files the engine cannot run yet (another family, a layer kind other than qdelta/qattn, ungated attention) are reported as "not supported", never as damaged.
- **Dense BF16 matrices** (bits 17) run on new kernels in the Bihaba engine only: `kisi_dmv_bf16_h` (matvec, M ≤ 8), `kisi_dmm_bf16_h` (MMA GEMM 64×64 for prefill), `kisi_embed_bf16` and `kisi_silu_mul` (dense SwiGLU). All output half, with an optional residual add.
- **Q8_0** is repacked exactly to MLX affine 8-bit, group 32: `q·s = s·(u − 128)` with `u = q + 128`, scale `s`, bias `−128·s`. The existing fast 8-bit kernels run it with no new kernel.
- **Norms** stored raw with `norm_plus_one` get the +1 the MLX conversion bakes in: input, post-attention, final, q and k norms, but not the DeltaNet gated norm. This matches the float64 reference forward that passed the golden logits.
- **`--dump-logits IDS.i32 OUT.f32`:**
  - writes the logits of every position from the per-token path, for the package's `cek_logit.py`;
  - times a single prefill of the whole prompt;
  - compares that prefill's last-position logits with the per-token path (consistency across prefill splits, evaluation question C9).
- **`scripts/kisi_cek_relatif.py`:** the half-precision logit check proposed to bihaba-creator (argmax except near-ties, top-5 ≥ 98%, max difference ≤ 5% of the logit range), standard library only. On FP16-simulated logits of `mini_bentuk_asli` it measures 0.11% of the range, argmax and top-5 150/150.
- **Measured on M1 Max, Qwen3.5-0.8B KISI 4.1 (96-token golden prompt):** BF16 argmax 96/96, top-5 95/96, max difference 0.10% of the logit range; Q8 argmax 96/96, top-5 95/96, 0.12%. Both pass the half-precision profile. The package's float32 `cek_logit.py` reports 2.98e-2 against a 1.2e-4 tolerance, as expected for half-precision logits. Prefill of the whole prompt and the per-token path agree at the last position (max 0.020 / 0.023, same argmax). The fork check stays identical to qwen35 (9/9, decode −0.2%).
- **`scripts/banding_kisi_mlx.py`:** speed against mlx_lm on the same prompt ids: warm prefill up to the first token and N greedy decode tokens with EOS ignored, best of 3 on both sides, plus how many greedy tokens match MLX. The 8-bit MLX side is `nn.quantize` group 32, the layout the Q8_0 file is repacked into. `--ids-gen` in the Bihaba engine honours `BIHABA_IGNORE_EOS=1` for this.
- The load banner says "KISI 4.1 zero-copy" for `.kisi4` files.
- **qwen35 is untouched**: all of the above lives in `engines/bihaba`.

### Bihaba engine (`engines/bihaba`, `build/bihaba-kisi`): fork of qwen35 for the KISI format
- **A full copy of `engines/qwen35`** (main.mm, kernels.metal, vision.metal and vision.h), with its own kernel files at build and run time (`bihaba_kernels.metal`, `bihaba_vision.metal`). The fork point is the git tree hash of `engines/qwen35` in `engines/bihaba/FORK_QWEN35`: it is content-based, so it matches in every clone, even when commits were applied with `git am` and got different hashes.
  - Work on the KISI format (loader, BF16 kernels, KISI-native layers, KSESI003 sessions) never touches qwen35.
  - Changes to qwen35 never touch the Bihaba engine either.
- **`make kisi`**, also part of `make all`; `install.sh` copies the binary and its kernels.
- **`scripts/sinkron_bihaba.sh`** lists every qwen35 change since the fork point (`--diff` for the full diff, `--set` to record a new fork point after porting), so proven optimisations are ported on purpose and retested, not copied blindly.
- **`scripts/cek_fork_bihaba.py`** runs the same safetensors model through both binaries: greedy with speculation on and off, plus seeded sampling.
  - Pass criteria: every token identical, and decode speed within ±3%.
  - Run it now to prove the starting point, and again after every port.
- In progress: the KISI reader for minor 2 (`kisi_crypto.h`: SHA-256, SHA-512 and Ed25519, checked against FIPS and RFC 8032 vectors; `kisi_json.h`: JSON with Python semantics). Not used yet.

### KISI 4.1: reader and reference forward (format from bihaba-creator)
- **`engines/kisi/kisi_reader.h`:** a header-only C++17 reader for KISI0004 (spec 4.1, format minor 0 and 1).
  - It checks every rule of spec section 13 (H01–H11, T01–T09, L01–L04, K01–K04, S01–S02, P01, M01–M04, R01–R03) before using the bytes that rule protects, and reports the first broken rule as `RULE: message`.
  - The file is mapped read-only and tensors are pointers into the mapping. The payload is 16 KiB-aligned, so it can go to Metal with no copy.
  - Values are read bit-exactly (F32, F16 with subnormals, inf and NaN, BF16, Q8_0, Q4_0, I32, U8).
- **`engines/kisi/kisi_cek.cpp`:** `check` and `dump` commands for the conformance kit.
  - Results against kit v2: minor 0 63/63 and minor 1 10/10 at Level 1, and 9/9 value digests at Level 2.
  - Minor 2 (spec 4.2) is out of scope for now and is rejected with H04 as the spec requires.
- **`scripts/kisi_maju_acuan.py`:** a float64 reference forward for profile family 1 (Qwen3.5 hybrid: gated DeltaNet with conv, L2, decay, delta rule and gated RMSNorm, plus gated GQA attention with q/k norm and partial RoPE using f32 angles), read from a `.kisi4` file.
  - All 6 models of KISI sample package 1 (full precision and Q8_0) pass the package's `cek_logit.py`: max difference about 1e-7 against the float64 golden logits, argmax 150/150. This confirms what every tensor means before any Metal kernel is written.
- **Test:** `TestKisiReader` builds a minimal KISI file with its own writer, independent of the reference package, and checks that a valid file is accepted with a bit-exact value digest, and that each kind of damage is rejected with the right rule.

## v1.9.2
Bihaba Modular release 03b is verified with two skill cards switched per request, a tool call the model starts on its own is now always valid, and the Web Console gets a JSON switch. The README is reorganized, and `CITATION.cff` gives the project citation metadata. All classes of `scripts/uji_semua.py` pass with answers identical to the baseline.

| Measured on Apple M1 Max (64 GB) | Result |
|---|---|
| Bihaba Modular 03b, prompt tokens vs both goldens (`cek_template.py`) | identical, 6/6 prompts |
| Two cards resident, switch per request (`cek_kartu_api.py`) | about 1 ms extra prefill (19.7 → 20.7 ms), no reload |
| Decode per mode, 0.3B | base ≈ 390, coding ≈ 325, indonesian ≈ 310, both cards (experimental) ≈ 305 tok/s |
| Card overhead, runtime vs merged | 16.3–16.5% |
| Voice assistant, first audio (test suite) | 289 ms |

### `tool_choice: auto`: a tool call the model starts is always valid
- Text still uses normal decoding, with speculation. When the model writes `<tool_call>` (an internal stop sequence), the call continues on the lockstep path:
  1. the opening is exactly `\n{"name": "`;
  2. the name comes from `tools`;
  3. the arguments are a JSON object;
  4. the closing is exactly what the template produces.
- After the tag closes, normal decoding resumes, so parallel calls and the text that follows still appear.
- Each segment is a new engine request with the prompt plus everything already generated, so the engine reuses the KV of the shared prefix. Stats carry `tool_segments`; at most 8 calls.
- Only active with `tools` on an engine with lockstep. `StopFilter` now records which stop sequence matched (`stop_hit` in the done event); nothing else on the shared path changes.
- **Web Console: "JSON (always valid)" switch** in the parameter panel. It sends `response_format: {"type": "json_object"}` with chat and best-of-k, and the answer is shown as a formatted `json` code block (raw text when it is not complete JSON, for example cut by `max_tokens`). Off by default and saved with the other parameters.
- Voice stats now include `prompt_tokens`. `cek_suara.py --banding` reports the new tokens after the snapshot and ms/token, to show whether the remaining first-token time is compute or overhead.
- **README reorganized for readers and search/AI crawlers, with no number or table removed:**
  - a short "At a glance" summary of measured results and a contents line near the top;
  - key features and quick start moved before the benchmark tables;
  - an OpenAI Python SDK example, an API endpoint table taken from the server routes, and a FAQ;
  - an updated tagline, and a link to bihaba.id in the introduction.
- **`CITATION.cff`** (authors, licence, version, keywords) for a "Cite this repository" entry and machine-readable project metadata. Its `version` and `date-released` are updated with each release.
- **Measured and closed: short prefill after a prefix** (`scripts/cek_prefill_pendek.py`, Qwythos 9B).
  - The voice first turn has 22 new tokens after the system snapshot: 153 ms, against about 71 ms at the large-batch rate of 3.24 ms/token.
  - Restoring the snapshot costs only about 1.5 ms, and one prefill has a fixed cost of 19 ms.
  - The cost goes up in steps because the prefill GEMM works in 32-row tiles (`(M + 31) / 32`):

    | New tokens | Time |
    |---|---|
    | 9–32 | 152–164 ms |
    | 33–64 | 225–229 ms |
    | 65–96 | 352–364 ms |
    | 128 | 425 ms |

  - Empty rows in a tile are still computed. At 22 tokens about 10 rows (≈ 32 ms) are wasted; the rest (≈ 50 ms) is outside the GEMM.
  - **Possible follow-up:** small tiles for the leftover rows, bit-identical. Expected saving 25–35 ms on the voice first turn, and half a tile on average for short chat follow-ups, about 3× more on 27B.
  - **Not done for now:** the first audio is already 0.29 s, below the natural gap in human conversation. Start from the 27B data if it is picked up later.
- `cek_kartu_api.py`: with two or more cards in the bank (release 03b):
  - per-request switching base → A → B → A → base, where every mode's text must be identical when repeated, with prefill and tok/s per mode;
  - composition of all cards (EXPERIMENTAL, deterministic);
  - unloading one card does not change another card's answer.
- `cek_tools.py --jalan`: `auto` case with 3 tools; every call the model starts must be valid.

## v1.9.1
Guaranteed-valid JSON now works on every model family, function calling streams like any OpenAI client expects, and the voice assistant starts speaking in under 0.3 s. All classes of `scripts/uji_semua.py` pass with answers identical to the baseline.

| Measured on Apple M1 Max (64 GB) | Result |
|---|---|
| Voice assistant, first token of the first turn (`cek_suara.py --banding 3`) | 522 → **160 ms** (−362 ms), same reply in every round |
| Voice assistant, first audio | 653 → **290 ms** |
| `json_object` on Qwythos 9B | 5/5 valid at **97%** of normal decode speed (0/5 valid without the constraint) |
| `json_object` on Bihaba MoE | 5/5 valid at **94%** (0/5 without) |
| `json_object` on Qwen4-35B-A3B | 5/5 valid at **99%** (0/5 without) |
| Streaming with tools vs non-streaming, real engine deltas | identical in every case (`cek_tools.py --jalan`) |

### Constrained decoding on the qwen35 engine (Qwen3.5/3.6 dense and MoE, Qwen4)
- `generate_lockstep` is now in the qwen35 engine too, as an exact copy of the transformer engine's version: the same protocol (`cand`/`lv` → `allow`/`force`/`stop`), the same sampling, no speculation, no pipe, no checkpoint. The ready line announces `lockstep`, so `response_format: {"type": "json_object"}` (and constrained tool calls, once a model uses a Jinja template) now work on 9B/27B/MoE as well.
- Requests with images use the normal path; JSON mode still refuses them.
- The normal decode path is untouched: the lockstep branch only runs when `lockstep` is set in the request.

### Streaming with tools (`stream: true` + `tools`)
- Plain text flows as `content` deltas as usual. A `<tool_call>…</tool_call>` block is held until it closes and is then sent as one OpenAI `tool_calls` delta (`index`, `id`, `type`, `function{name, arguments}`). The last chunk carries `finish_reason: "tool_calls"`.
- Text that might be the start of the tag, and whitespace next to a tool call, is held back. The result is the same as without streaming; this is tested by cutting the text into deltas of 1, 2 and 5 characters, and `cek_tools.py --jalan` checks it with real engine deltas.
- **Invalid blocks:**
  - With streaming, valid calls that were already sent stay, and a block that does not parse is sent as raw content with `bihaba_tool_call_error` in the last chunk.
  - Without streaming, as before, any error means the whole answer is raw text.
- Requests without `tools` use the old streaming path unchanged.

### Voice assistant: system prompt warmed at session start
- When a `/v1/audio/assistant` session starts, the session worker bakes its system prompt into the engine snapshot (the existing `bake` command), at background priority, while the user is still speaking. The first turn then restores the snapshot instead of prefilling about 100 system-prompt tokens; on a 9B model that is most of the first-token time.
- **Correctness does not depend on it:**
  - the engine uses the snapshot only when its ids are exactly the start of the prompt, and the prefill splits are the same as on the cold path;
  - it is skipped when the rendered prefix differs from the bake string, the prefix is under 16 tokens, the template is llama3, or the snapshot is already there;
  - it is cancelled when the first turn arrives first.
- `"warm": false` in the `start` message turns it off.
- Reply stats now include `prefill_ms` and `reused`.
- `cek_suara.py --banding N`: N rounds of cold vs warm. Each round starts from `/v1/state/clear`. Thresholds set before measuring: first token at least 100 ms lower (median), and the same reply in every round.

## v1.9.0
bihaba-serve becomes a full local assistant stack: voice in and out (speech-to-text → LLM → native Metal text-to-speech), Bihaba Modular skill cards that can be switched per request, function calling with the model's own chat template, guaranteed-valid JSON and tool calls, and conversations that survive a server restart. All 6 text classes, the vision row and the new voice row pass `scripts/uji_semua.py` with answers identical to the baseline.

| Measured on Apple M1 Max (64 GB) | Result |
|---|---|
| Voice assistant, question → first audio (`cek_suara.py`) | 657 ms; WER Indonesian 8%, English 0% |
| Supertonic 3 TTS, native Metal | 6.41 s of speech in 133 ms (48× real time), identical to ONNX |
| Bihaba Modular card, runtime vs merged | 16% overhead (41% before fusion), hot swap per request, greedy = golden |
| Best-of-4 candidates, parallel branches | 1556 → 469 ms (3.31×), bit-identical to sequential |
| Same 7.8k-token document after a restart (disk checkpoint) | 25.3 s → 5.6 s |
| Continuing a conversation after a restart (session file) | 5.9 s → 0.31 s (reused 7816 of 7841 tokens) |
| Pipelined greedy decode, qwen35 engine | +3.9% (9B), +8.1% (Bihaba MoE) |
| First request after idle (Metal residency) | 460–480 ms → 83 ms |
| `response_format: json_object` | 5/5 valid at 94% of normal decode speed |
| Function calling prompt vs HF `apply_chat_template` | 5/5 conversations token-identical |

### Constrained tool calls: `tool_choice` required / named → always a valid `tool_calls`
- The rest of the forced `<tool_call>` runs through the JSON lockstep path (transformer engine) with the `ToolCallPrefix` automaton:
  1. the function name must be one of `tools` (required);
  2. the arguments must be a JSON object (`JsonPrefix`);
  3. the closing is exactly what the template produces (`}\n</tool_call>`).
- When the budget is nearly exhausted, the shortest closing is forced, so the result always parses as a tool call even with a small, untrained model.
- `bihaba_stats.tool_call_valid`.
- `auto` stays free (the model decides whether to call). Engines without lockstep (qwen35) keep the forced prefix without constraint.
- `cek_tools.py --jalan`: added a `required` case (3 tools); required/named must be valid.

### Bihaba Modular: chat template Jinja model + function calling (B)
- **Template fix (Policy B):** modular packages are now rendered with their own model's Jinja chat template (`base/chat_template.jinja`), exactly like HF `apply_chat_template`. Previously every `qwen3` model got the built-in `qwen35` renderer, which appends an empty `<think>\n\n</think>\n\n` block, while the Bihaba template knows nothing about thinking. As a result the server prompt was 4 tokens longer than the golden and than HF.
  - Other models (9B/27B/…) are unchanged.
  - Without `jinja2` the server falls back to ChatML with a warning.
- **`tools` + `tool_choice`** (`auto` / `none` / `required` / named) on `/v1/chat/completions`:
  - `tools` → `<tools>` block in the system prompt, assistant `tool_calls` → `<tool_call>`, role `tool` → `<tool_response>`; all of it via the model's Jinja.
  - Responses carry `message.tool_calls` (OpenAI) and `finish_reason: "tool_calls"`.
  - Invalid JSON, an unknown function or an unclosed tag → raw text plus `bihaba_tool_call_error`, never guessed.
  - `required` / named: the start of `<tool_call>` is forced as a prompt prefix, written exactly the way the template renders a tool call.
  - `none`: tools are not rendered at all.
  - Not yet supported (400): `stream`, `n > 1`, `json_object` combined with tools.
  - Tool tags that are 'special' in the vocab are kept when decoding.
- `scripts/cek_tools.py`: 5 test conversations, server tokens vs HF `apply_chat_template` (text + tokens), a token render example for the lab; `--jalan` = tool call end-to-end on the 0.3B.

### Bihaba Modular release 03b: checks for two cards
- `cek_template.py` checks **every** `golden-*` folder (not just the first). It also checks `template_kwargs`: it must contain `enable_thinking: false`, the server's format.
- `cek_kartu.py --kartu NAME`: the card under test follows the golden name (`golden-indonesian` → card `indonesian`).
  - New variant **D**: *all* cards resident, switched per request with no reload: base → the card under test (= golden) → the other card → composition → back to the card under test (still = golden) → base.
  - It reports prefill after a card switch and decode tok/s per mode.
- **Composing several cards** (`"cards": {"coding":1,"indonesian":1}`) already worked since P5. `bihaba_stats` now marks it `cards_experimental: true`, because the lab is still measuring whether it beats a single card.

### Constrained decoding: `response_format: {"type": "json_object"}` (transformer engine, step 1)
- **Result guaranteed to be a valid JSON object**, OpenAI style. `json_schema` gets 400 (not yet). `text` = as before.
- **Design (lockstep), with no 248K mask on the GPU:**
  - At each step the engine sends its top-64 candidates (it already computes them for sampling) and waits for one line from Python.
  - The **JSON automaton** (`jsonmode.py`: object/array/string with escapes/number/literal, depth stack) picks the candidates whose text keeps a *valid prefix* and replies `{"allow":[index…]}`. The engine then samples only among them with the **same sampling code** (temperature/top-k/top-p/min-p/seed); greedy takes the highest valid candidate.
  - If no valid candidate is in the top-64, Python forces the next structural character (`{"force":id}`, e.g. `{` or `"`).
  - Once the top-level object is closed it sends `{"stop":true}`.
  - When the remaining budget ≤ the length of the shortest closer, the closer is forced, so the result is still valid JSON as long as `max_tokens` is enough to close it (an empty value becomes `0`, an open string is closed).
  - More than 16 whitespace characters in a row outside a string is invalid, which prevents empty-line loops.
- No speculation, pipe or session (every token needs a grammar decision). Images and repetition penalty are not supported in this mode. `n > 1` + JSON = sequential.
- **The `qwen35` engine does not have it yet** and gets a clear error. It follows once the design is proven by measurement.
- `scripts/cek_json.py` measures validity and speed. Thresholds set beforehand: 100% valid; tok/s ≥ 80% of greedy without speculation. As information it also reports how many answers *without* the constraint are valid. Tests: `TestJsonMode` (automaton; lockstep picks valid candidates; forcing when none is valid; closing within budget; validation).

### Automatic voice regression test (`cek_suara.py`, new row in `uji_semua`)
- The voice tools already existed (`cek_asisten_suara.py`, `cek_asr_api.py`, `cek_beban.py`), but they were all manual: they needed a running server and `afconvert`, and none gave a PASS/FAIL. Regressions in STT, TTS or the assistant pipeline could therefore slip through `uji_semua`.
- **`scripts/cek_suara.py`** starts its own server (separate port, `--models-dir` to find Qwen3-ASR and Supertonic) and warms up STT/TTS, then runs three checks with no microphone and stdlib only:
  1. **TTS:** Indonesian and English sentences give a valid WAV with a plausible duration and RTF ≤ 0.5.
  2. **STT:** the TTS audio, resampled to 16 kHz, gives WER ≤ 20% in both languages.
  3. **Assistant** (`ws /v1/audio/assistant`, temperature 0): the spoken question "Apa ibu kota Jepang?" gives a filled transcript, an answer containing "Tokyo", reply audio ≥ 0.3 s, and first audio ≤ 3 s after `reply.start`.
- The thresholds were set before measuring. The last output line is a JSON summary.
- **`uji_semua.py`** adds a row `suara (STT→LLM→TTS)` (LLM = the qwen35 dense class). It is *skipped* (not FAIL) if there is no STT/TTS model in `~/models`. Log: `~/bihaba-acuan/log_suara.txt`.

### Continuing a conversation after a restart: exact-token sessions saved alongside the disk checkpoints
- **Problem (measured):** after a restart, continuing a long conversation fell back to the grid checkpoint (9B: 5.9 s for ±7.8k tokens). The end-of-turn snapshot was already on disk, but the Python map from conversation text to exact token ids (`_sessions`) was lost. The history re-rendered from text lacks the empty `<think>` block, so it no longer matched that snapshot.
- **Fix, without touching the engine:** when `BIHABA_CKPT_DIR` / `--ckpt-dir` is set, the exact-token sessions (qwen35, at most 8 conversations) are also written to `<dir>/sessions/<model path hash>.json` (file 0600, folder 0700) after each turn, after `done`, so TTFT is not affected.
  - They are read again when the engine starts, so after a restart or a model switch a continuation uses the *same ids* as inside one process.
  - **Correctness does not depend on this file:** the engine still matches token ids itself, and if the snapshot is gone it prefills those same ids.
  - **Guard:** the file is used only if the tokenizer fingerprint (`tokenizer.json` etc.), template and `enable_thinking` match. A different model at the same path is ignored.
  - Conversations that contain images are not saved; vision-capable models without images are.
- Tests: `TestSessionDisk` (survives a "restart", exact ids including the think block, image sessions skipped, another tokenizer ignored, permissions, off without the env). In `cek_ckpt_disk.py`, B2 is now a threshold: ≤ 1 s.
- **Measured** (9B Qwythos, `cek_ckpt_disk.py`, with a server restart): continuing a ±7.8k-token conversation **0.31 s**, reusing 7816 of 7841 tokens. That compares with 5.9 s using the disk grid checkpoint alone, ±28 s cold, and 0.24 s inside one process. The same document in a new conversation stays at 5.7 s with an identical answer.
- The first version of the test sent A2 again, which is a *regenerate*, not a continuation: that session had already been replaced by the A2 turn itself. B2 is now a real continuation after the last turn, and the cold time is estimated from A1's prefill rate.

### Console best-of-k and `--ckpt-dir`
- **Best-of-k in the Web Console:** a k selector (2/3/4) and a **⧉ answers** button next to Send.
  - The message is sent with `n = k`, the same body as Send (`chatBody()`: model, sampling, seed, cards).
  - The candidates appear side by side, each with tok/s and a **use this** button that adds it to the conversation and continues from it.
  - Closing without choosing puts the message back in the input box.
  - The header shows the candidate count, total time and the mode (parallel / sequential). In parallel mode the engine tok/s is the combined throughput of all branches, so it is shown there as "tok/s combined", not on each answer.
  - With temperature 0 a hint says every answer will be the same.
- **`serve --ckpt-dir DIR`** turns on the SSD checkpoints without typing the env (it sets `BIHABA_CKPT_DIR` before the engine starts). The banner shows `Ckpt : SSD … / RAM only`.
- Checked in headless Chromium with a fake server:
  - ordinary Send still sends the same parameters;
  - best-of-k shows 3 candidates; choosing one adds exactly the user message and that answer;
  - cancelling puts the text back in the input;
  - 0 JS errors.

### B3, 2–4-row verification kernel: measured and closed for this design (`--qmv-bench` kept)
- **Tested** (`--qmv-bench`, which cycles a tensor through all layers so the weights come from DRAM; 27B, two consistent runs; geometric mean × relative to M=1):

  | M | production | w16m (x in registers) | w16t (x in threadgroup memory) | w16t_r4 |
  |---|---|---|---|---|
  | 2 | **1.43×** | 1.43× | 2.05× | 2.10× |
  | 3 | **2.77×** | 9.5× | 3.00× | 2.93× |
  | 4 | **3.28×** | 12.8× | 4.43× | 3.87× |

  The 9B shows the same pattern (production 1.41 / 2.62 / 3.33×). Every variant is bit-identical to M=1.
- **What we learned:**
  - Register pressure is real: w16m with 3–4 rows spills, 9–13×.
  - Threadgroup memory is not the fix: two barriers per K chunk plus threadgroup reads cost more than the L1 cache.
  - The real limit is compute per row. M=1 already reads at ±300 GB/s (bandwidth 326), and each extra row adds ±0.43× of M=1 for dequantisation and dot, which this kernel structure cannot share between rows.
- **Decision** (thresholds set beforehand: bit-identical and M=4 ≤ 1.5×):
  - not met, so the test variants are **withdrawn** (qwen35 shaders compile at every model load);
  - `--qmv-bench` stays, now measuring the production path only, as the tool for the next kernel design;
  - draft speculation on the 27B is closed for now (MTP with one draft at n2 = 1.43× gives only ±1.09×).

### Measured decisions: MoE fusions closed, 27B draft speculation waits for a 2–4-row kernel
- **`BIHABA_BENCH_OVERHEAD` now always measures without the decode pipe.** With the pipe on by default, the command-buffer GPU time was unreadable: (a) showed "GPU −26721708 ms" and every a−x difference was garbage.
- **MoE (Bihaba-bagus-pakai, top-k 4, pipe off):**
  - GPU 8.40 ms/token, of which barriers are 2.73 ms (32%), spread thinly: the largest single point is ±0.5 ms (qmv 0.50, expert 0.49, deltanet 0.47, norm 0.37 in column g).
  - The two fusions proposed from outside fall far below the threshold set beforehand (g ≥ 0.3 ms): router→expert 0.008 ms, combine→rms 0.174 ms. **Closed.**
  - Where the time actually goes: qmv projections 3.36 ms (40%), MoE experts 1.77 ms (21%), lm_head 0.92 ms (11%).
- **27B (`--profile`):** n1 51.8, n2 80.3 (1.55×), n3 132.9 (2.56×), n4 162.3 (3.13×), n8 165.3 ms (3.19×).
  - n3 and n4 cost almost as much as M=8, because they take the MMA path padded to 8 rows.
  - Threshold n4 ≤ 2.0× was not met, so draft speculation on the 27B would lose today. The 2–4-row verification kernel comes first, target n4 ≤ 1.5×.

### Conversation checkpoints on disk (opt-in `BIHABA_CKPT_DIR`, measured on the M1 Max)
- **Measured** (9B Qwythos, `scripts/cek_ckpt_disk.py`, two phases with a server restart between them):

  | After restart | Before (cold) | With disk checkpoint |
  |---|---|---|
  | same ±7.8k-token document in a new conversation | 25.3 s | **5.6 s (4.5×)**, reused 6144 |
  | continuing the old conversation | 25.3 s | **5.9 s**, reused 6144 |

  - Answers are identical before and after the restart.
  - An ordinary follow-up: 161 → 165 ms (+4 ms; threshold 30 ms).
- **Only grid checkpoints are written.** Checkpoints are taken only at grid points (multiples of 2048 from the start of the full prefill path), so `cek_ttft.py` never creates a reusable one: its paste is the third message and its prefill starts at token 66. The disk tier helps where a grid checkpoint exists: a document as the first message, and continuing after a restart.
- **The end-of-turn snapshot does not match after a restart.** The history re-rendered from text differs right after the assistant header (empty `<think>` block), so a continuation falls back to the grid (this limit was noted by the patch author).
- **Candidate for later:** a snapshot right at the end of the prompt (the re-render is identical up to there) would take a continuation to ±0.3 s, at the cost of one state copy per turn. To be measured first.

- **Why:** the per-message checkpoints live only in RAM (2 GB LRU). They are lost when they are evicted, when the pool switches to another model, and when the server restarts. A long conversation or a pasted document then has to be prefilled from zero: on the 9B (about 300 tok/s) a 16k-token history is about 55 s before the first token.
- **How:** with `BIHABA_CKPT_DIR=<dir>` the qwen35 engine also writes each checkpoint as a `.tstate` v2 file (the existing bake format, with its model fingerprint and per-layer size checks) into `<dir>/<model fingerprint>/` (created 0700).
  - Default mode `all` writes every checkpoint when it is made, so it survives restarts and model switches. `BIHABA_CKPT_DISK_MODE=evict` writes only checkpoints that leave RAM.
  - `BIHABA_CKPT_DISK_MB` (default 20480) caps the folder per model; the least recently used files are deleted.
  - Writes run on one serial background queue. A checkpoint still being written is served from its in-memory copy.
  - At start the folder is indexed from the file headers only. Interrupted writes (`.tmp`) and damaged files are deleted; files made for a larger `--max-seq` are kept and skipped.
- **Use:** before the usual checkpoint choice, the longest disk checkpoint whose tokens are a prefix of the prompt, and longer than the live state, the baked prefix and every RAM checkpoint, is loaded into the RAM LRU. The normal path then restores it. A restore is a byte copy, so the answer is the same as a restore from RAM. Not used for conversations with images.
- `clear_state` also deletes the disk checkpoints (they are a conversation cache); baked `.tstate` files are untouched. The `done` line reports `ckpt_disk` (tokens restored from disk).
- **Privacy:** the files hold the conversation's token ids and state. Off by default; point it at a folder only you can read.
- Tested off the Mac: the new index, spill, LRU, restart, promote and cleanup code compiled as C++ against the real `save_snapshot_file` with a stub queue (valgrind clean). The engine itself was not compiled here.

### Pipelined decode for sampled chat: measured and rejected (patch withdrawn)
- **Proposal** (from outside the conversation): the GPU *guesses* the sampled token with a copy of the CPU rng, so the next step can be submitted early; the CPU still samples and discards the step on a miss.
- **Bug found in review:** at an n-gram draft point the patch *finished* the in-flight step with one ordinary draw (copied from the greedy pipe). With sampling that is not equivalent, because the normal loop runs a draft verification there with other rng draws. With speculation on, as in the daemon, seeded output therefore drifted from the no-pipe path. The patch's bench missed this (`max_spec = 0`). Fixed version: the step is discarded at draft points.
- **Measured on the M1 Max** (9B, seed 42, T 0.7):
  - bench without speculation: +1.5% (57.36 → 58.20), identical 128/128, GPU guess 473/473;
  - real daemon path with speculation (`cek_pipa_sampling.py`, 4 prompts): median **−2.6%** (56.5 → 55.0);
  - a prompt without drafts (tok/step 1.0) gained **0%**;
  - JSON (tok/step 1.33) lost **−8.6%**, because every draft point throws away a whole step.
- **Decision** (thresholds set beforehand: identical *and* not slower): **withdrawn.** Either it is fast but not identical (original version) or identical but slower (fixed version); in the real path it never gains.
- Side note for later measurement: seeded output across *two engine processes* can differ, because each process measures its own step-cost table at start and that decides draft points. Within one process (as in the server) it stays deterministic (`cek_antrean`).

### Bihaba Modular, step 6b (P6b): parallel best-of-k (transformer engine)
- **Basis (measured in P6):** a decode step with M=4 rows costs 3.94 ms against 3.36 ms for M=1, an ideal potential of 3.41× (threshold set beforehand: ≥ 2.0×).
- **Design without new Metal kernels:**
  - All k branches step together from the same prompt, so at every step all branches are at the same position.
  - Branch 0 uses the main cache. Branches 1..k−1 get their own buffers (`[n_kv][P + max_tokens][hd]`), and the prompt KV is copied once by blit.
  - RoPE and attention are dispatched per row (M=1, branch offset, `max_seq` = branch stride, concurrent without extra barriers). `attn_split` uses two phases: partials for all rows, one barrier, then merge for all rows.
  - Matvecs, norms and fused cards still run with M = k rows; that is where the speed gain comes from.
  - Normal mode goes through the same helpers with offset 0 and stride `max_seq`, so its dispatch and barrier order is identical to before.
- **Sampling:**
  - The first token of every branch comes from the same prefill distribution. Branch m uses `rng(seed + m)` with one sample call per token, exactly like sequential candidate m with speculation off, so the result should be bit-identical (checked by `cek_bestof.py`).
  - A branch that hits EOS or max_tokens leaves the batch, so M shrinks.
  - After the generation the main cache holds candidate 0, so a next turn that continues it reuses its KV.
- **Safety and fallbacks:**
  - Branch memory is capped at 1 GB (K+V, all layers). Above that the engine answers `branches_unavailable`, and Python continues sequentially, reusing the already-prefilled prompt via `fork`.
  - Images and repetition penalty always take the sequential path.
  - `BIHABA_BRANCHES=0` forces sequential.
  - Stop sequences and the loop guard are applied per branch in Python. The engine keeps stepping that branch until EOS/max, and its output is discarded.
- **Refactor:** `EngineDaemon._payload()` is extracted from `stream_prompt_ids` (the same rules for context room / temperature / model defaults / cards are used by the parallel path).
- **`cek_bestof.py`:**
  - bit-identity of parallel vs sequential (no fork, spec off) on a short prompt, a > 1024-token prompt (`attn_split` per row) and with a card (fused path);
  - greedy: all branches equal the ordinary answer;
  - speed: best-of-4 parallel vs the best sequential path (spec on). Threshold ≥ 1.5×.
- Tests: `TestBestOfParallel` (3): EOS/stop per branch, the three fallbacks (memory, rep penalty, engine without branches), engine contract.

### Bihaba Modular, step 6 (P6, sequential stage): best-of-k (`n`)
- **`n` (1–8) in `/v1/chat/completions`**, non-stream: n candidates in `choices[i]`.
  - A request with seed s gives s, s+1, … (repeatable); without a seed each candidate is random.
  - `bihaba_stats.candidates` holds per-candidate tokens / tok/s / prefill / reused, plus `n` and `total_ms`.
  - `usage.completion_tokens` is the total over all candidates.
  - `stream` with n > 1 gets 400 (not yet).
- **`best_of_check` is refused with 400 and a reason.** Model code is never executed in the server process (agreed at the start). The client tests candidates itself, or uses a separate sandboxed process.
- **Transformer engine `fork` (opt-in):** when the prompt equals the start of the live KV exactly, only the last token is reprocessed, so candidates 2.. need no full prefill.
  - Without the flag the old behaviour is untouched, so an ordinary regenerate stays bit-identical; reprocessing the last token as a one-row decode can shift its logits slightly.
  - The ready line reports `fork` and `step_ms` (decode step cost for M = 1, 2, 4, 8), the basis for the parallel-decode decision.
  - qwen35 already has a checkpoint at the assistant header (`ckpt_at`); `fork` is ignored there.
- **`scripts/cek_bestof.py`** measures fork correctness (reused = prompt − 1), the time for best-of-k with and without fork, and the parallel-decode potential from `step_ms`. Thresholds were set before measuring: ideal_4 ≥ 2.0× → parallel decode is worth building; otherwise the sequential path is final.
- Tests: `TestBestOfK` (2) plus HTTP (n = 3 → seeds 5/6/7, fork F/T/T, usage; n = 9 / stream + n / best_of_check → 400).

### Bihaba Modular, step 7 (P7): per-model sampling defaults and loop guard
- **Default sampling per model, only for Bihaba Modular packages.** Values come from `base/generation_config.json` (temperature / top_p / top_k / min_p). Any that are missing fall back to the values agreed with the modular conversation: 0.8 / 0.8 / 20.
  - Order: request → `--temp` if you set it (its default is now "not set") → model default → old default.
  - **Other models are unchanged:** 0.6 / 0.95 / 40 / 0.05 as before. A test checks this with a fake engine that echoes the payload.
  - The server no longer fills in `top_p/top_k/min_p` itself (None = model default).
  - `/v1/models` shows `defaults`. The console's **Reset default** button uses the active model's defaults.
- **Loop guard (48, 4):** when the last 48 tokens contain only ≤ 4 distinct ids, generation stops (the engine is cancelled as for a stop sequence). `bihaba_stats.loop_guard = true`, finish_reason `stop`, and the console shows a ⟲ chip.
  - Active per model, only for modular packages (both the runtime and merged variants).
  - Golden/uji_semua are untouched: those scripts start the engine without the guard.
- Tests: `TestModelDefaultsLoopGuard` (3) plus 1 pool test.
  - Varied text is not touched; degenerate text stops exactly at the first window.
  - The request always wins; a non-modular model gets `{}`.
  - Model defaults for Reset were checked in headless Chromium.

### Bihaba Modular cards, step 5 (P5b): web console
- **CARDS section** in the right panel, shown only when the active model has a bank.
  - Per card: on/off for the next messages, α slider 0–2 (number field up to 4), rank/layer/module/size info, and a badge (on / off / merged α / wrong base).
  - Buttons: load / unload / merge α.
  - Card choices are remembered in the browser. The card chip on each reply shows the cards and the mode.
- **A/B:** the last user message is answered twice, base and the enabled cards, with seed 42 and the same sampling, one after the other so tok/s readings do not interfere. Results show in two columns (one column on mobile).
- **Performance panel:** last decode tok/s per mode (base / card / merged).
- **Merged variant in the console:** controls lock, the note explains why, and an "unmerge" button appears.
  - `/health` now reports `active_variant`. Polling no longer flips the model choice `X+coding` or `X+coding@merged` back to the base; before, that would have reinstalled the base engine on the next request.
  - The model list marks aliases (🃏 card / merged).
- **Visible limits:** α range, runtime overhead ±18%, merged = one card at base speed, cards only from the server's card folder.
- **Card upload from the browser is deliberately left out.** It would write files on the server from the network. Copy cards into `--cards-dir` and press load.
- Checked with a fake server in headless Chromium:
  - the cards field is sent (`{"coding": 0.7}`);
  - A/B runs;
  - merge → `@merged` choice survives several health polls → unmerge returns to base;
  - 0 JS errors.

### Bihaba Modular cards, step 5 (P5a): API
- **Modular package detected as one model.** `<root>/base/config.json` + `<root>/cards/meta.json` gives name = package folder, engine = base, bank = `cards/`. `scan_models_dir` finds it too. A normal model with `<model>/cards/meta.json` also gets a bank.
- **Cards per request, without reloading the engine:**
  - model alias `X+card[+card]`, case-insensitive;
  - field `cards`, either `{name: α}` (α 0–4, 0 = off) or `[names]`;
  - the two can be combined.
  - Validation happens *before* the queue (an unloaded card, a bad α, or `auto` gets 400). `auto`, the domain router, is not yet supported and says so.
- **Routes:** `GET /v1/cards`, `POST /v1/cards/load|unload|merge|unmerge`, `DELETE /v1/cards/<name>`. `/v1/models` lists the aliases `X+card` and `X+card@merged`. `bihaba_stats` carries `cards` and `card_mode` (runtime | merged).
- **Merged variant is separate.** `@merged` is a different engine instance. When a merged variant is active and a request asks for the base, the base comes back (a separate hot-swap); the base weights are never changed. Bug found by a test: the old "same name → active engine" shortcut would have served the merged variant to a request for the base name. That shortcut is removed.
- **Safety:**
  - load by *name* only (`[A-Za-z0-9_.-]`), with the card file required to be inside the bank folder (`..` and symlinks out are refused);
  - the bank folder is `--cards-dir` or `<model>/cards`;
  - load, unload and merge from the network require `--api-key` (403);
  - a card for a different base is refused (`base_hash`).
- **Card changes are safe for running requests.**
  - Every change reinstalls the engine *through the queue gate* plus gen_lock, so it never closes an engine that is answering.
  - A generation paused by preemption sees the engine change and stops with a clear message.
  - The new engine is started *before* the old one is closed; if it fails, the old one keeps serving and the card state is rolled back.
- **The session cache keys on the card set and α**, both in matching and in the LRU key.
- Tests: `TestCardsAPI` (9). `scripts/cek_kartu_api.py`: end-to-end on the real model (alias == field, base → card → base, unload/load, merge/unmerge, 400 paths).

### Bihaba Modular cards, step 4 (P4): fused card path for decode (target: runtime overhead ≤ 10–15%)
- **Measured after P3** (`cek_kartu.py`, M1 Max): runtime 216 tok/s against 362 merged, a 40% overhead. P3 adds 14 dispatches and 4 barriers to each of the 19 crown layers, and the base has about 8 barriers per layer. A 0.36B model is overhead-bound, so the barriers dominate, not the arithmetic.
- **Four new kernels** (`kernels.metal`). The old kernels are not changed at all, so the path without a card stays bit-identical:
  - `rms_norm_lora`: rms_norm, then t = mult·(x̂·Aᵀ) from the normalized row already in threadgroup memory (q/k/v and gate/up sites);
  - `silu_mul_lora`: silu(g)·u, then t_down from h in threadgroup memory;
  - `dmv_bf16_lora`: a copy of `dmv_bf16` with an epilogue that adds Σ t·B before writing, also with the residual added;
  - `lora_down_t`: only for o, whose input comes from attention. It is the one extra dispatch and barrier left per layer.
- **Data:** at load, A is stored transposed (C × K, so lanes read consecutive addresses), and A and B are combined for all loaded cards in each layer. An inactive card gets multiplier 0, so switching cards rebuilds nothing; only the multiplier vector (Σ rank floats) changes per request.
- **When the fused path is used:** a card is active on the layer, M ≤ 8 (decode and speculative verification), every target is bf16, dim ≤ 8192 and inter ≤ 12288 (threadgroup memory). Otherwise, including prefill and quantized bases, the P3 path is used; it already passes golden. `BIHABA_LORA_FUSE=0` forces P3 for comparison.
- **Rounding:** the epilogue rounds W·x + card once, where P3 rounds twice. Golden still decides, with the near-tie tolerance.
- **First measurement (patch 1):** all golden passed, but the fused path was *slower* (overhead 57.7% vs 40.7% unfused). Cause: the down kernels ran one threadgroup per row, so in decode only 1 of 32 GPU cores read A (60–170 KB) serially, about 4 × 50 µs × 19 layers ≈ 3.7 ms/token, which matches the measurement. **Fix:** grid (ceil(C / nsg), M), one simdgroup per t column, A read as float4 (K must be a multiple of 4, checked by the host), and B stored transposed (N × R) so the epilogue reads lanes sequentially. The norm kernel stays at 256 threads so its reduction order is identical to `rms_norm`; silu and o use 64 threads, so 8 threadgroups for rank 16.
- **Second measurement:** overhead 21.0% (P3 40.1%), all golden passed, pushed to stable at e66b802. **Round 3:** `silu_mul_lora` now runs at 128 threads, half4, 5 iterations per thread. Before it ran 64 threads × 40 serial scalar iterations, a long latency queue, while the base `silu_mul` uses one thread per element. The `dmv_bf16_lora` epilogue now loads t and B *before* the main loop, so their latency hides behind it: one lane per r when Σrank ≤ 32, with a fallback loop above that.
- **`cek_kartu.py`** adds variant B0 (P3 without fusion) and prints the overhead of both against merged. Residency also keeps the fused buffers.
- **Offline tests:** all five parameter structs are the same in C++ and Metal, the kernels and instances exist, and the threadgroup memory limits match the host check. The Metal kernels were syntax-checked as C++ with stub headers; they have not been compiled for Metal here.

### Bihaba Modular cards, step 3 (P3): cards in generation (runtime, hot swap per request) and merged variant
- **Runtime:** a request's `cards` field (`{"name": alpha}`) selects the active cards for that request only.
  - The selection is set at the start of every request, including bake and clear, so a card never carries over from the previous request.
  - With no card active, or on a layer the card does not touch, `enc_layer` is exactly the old path.
- **Where the card enters `enc_layer`:**
  - **q/k/v:** `x·A` alongside the three base projections, then `+t·B` before q/k-norm and RoPE;
  - **o and down:** `x·A` alongside the base matmul, then `+t·B` into the residual;
  - **gate/up:** separate projections in that case, instead of the fused swiglu, so the card term goes in before silu. This also works on a quantized base.

  Two cards are added one after the other into the same output, with a barrier between them, because each is a read-modify-write.
- **Reuse is safe when cards change.** Each card set has a signature (`lora_sig`). Live KV (`live_sig`) and the baked prefix (`snap_sig`) are reused only when they were computed with the same set, so KV computed under another card is never reused. Stem sharing (layers below `crown_start` keyed by tokens only) is a later optimization, as agreed with the trainer.
- **Merged variant (`--merge name[:alpha]`):** W' = bf16(W + scale·α·(A·B)ᵀ), computed once at startup with Accelerate and rounded to the nearest even number, like MLX `astype(bfloat16)`. Only the merged modules point to new buffers; the mmap base is untouched.
  - The model fingerprint changes too, so a `.tstate` baked from the base is not loaded into the merged variant.
  - A request on a merged variant that asks for a different alpha is refused.
  - Only a bf16 base for now; a quantized base would need requantization, to be measured first.
- **Residency** also keeps the card A/B buffers, the work buffer and the merged weights wired.
- **Python:** `EngineDaemon(cards=[(name, path, scale)], merge={name: alpha})` and `stream_prompt_ids(cards={...})`. The `cards` field is sent only when a card is active. The server API (`/v1/cards`, per-request cards, model alias) is step 5.
- **`cek_kartu.py`** checks three engine variants against golden, with and without speculation:
  - no card → base;
  - a card loaded, with base → runtime → base on the same daemon per prompt, which checks hot swapping and that KV does not leak between card sets;
  - merged → merged.

  It also prints median decode per mode and the runtime overhead against merged, as the starting point for P4.
- **Offline tests:**
  - the card selection is set before any command;
  - the signature guards on KV and snapshot;
  - the merge is limited to a bf16 base;
  - the old path when no card is active;
  - `cards` is in the payload only when given.

### Bihaba Modular cards, step 2 (P2): card kernel in the transformer engine, tested against golden vectors
- **First measured** with `cek_kartu.py`: the transformer engine, unchanged, reproduces golden base mode exactly (48/48, 33/33, 8/8 tokens, with and without speculation). `base_hash` matches. So the base path needs no change, and every later difference comes from the card. Base decode bf16: 360–380 tok/s.
- **Two kernels** (`kernels.metal`):
  - `lora_down`: t = scale·α·(x·A) in f32, one simdgroup per output column with a reduction over the input;
  - `lora_up_add`: out += t·B, added to the base matmul output.

  `lora_down` only reads x, so it can run alongside the base matmul on the same x without an extra barrier.
- **`engines/transformer/lora.h`:**
  - reads native cards (`.a`/`.b`, scale from the metadata) and mlx-lm adapters (`.lora_a`/`.lora_b`, scale passed with `--card name=path,scale`);
  - rank, layers and modules are read from the tensor names, whatever their prefix;
  - A and B are copied to GPU buffers;
  - refuses a missing pair, a dtype other than F32, a rank that differs between modules, an unknown module, a layer outside the model, or a duplicate module.
- **Engine:**
  - `--card name=path[,scale]` (repeatable) loads cards at startup, and `add_card` checks that each module's shape matches the base weight (din = K, dout = N);
  - `--card-check` prints a summary;
  - `--lora-test golden.safetensors --lora-layer L --lora-key k --lora-mult s` computes y_base = W·x with the base weight and y_lora = y_base + card, and compares both with the golden vectors. It also compares the card term on its own, (y_lora − y_base), so the card kernel's error is not hidden by the rounding of the base matmul.

  Nothing in generation changes yet; the cards are not used by requests until step 3.
- **`cek_kartu.py`** adds two steps: the engine loads the card with the same modules, rank, layers and scale that Python reads; and the kernel is compared with the golden vectors, within 2 bf16 ulps of the largest |y|, because the golden vectors are stored as bf16.
- **Offline tests:** the parameter struct is the same in C++ and Metal (fields in the same order and type), and the kernels and CLI arguments are present. The Metal kernels were also syntax-checked as C++ with stub headers; they have not been compiled for Metal here.

### Bihaba Modular cards, step 1: loader, validation, base fingerprint, golden check of the base
- **Context:** Bihaba Modular is one frozen base plus LoRA "cards" (format `bihaba-card/1`, the contract in bihaba-trainer's `CARD_FORMAT.md`). The first release is a qwen3 0.36B bf16 base with a `coding` card (rank 16, scale 2, 133 modules on layers 9–27), plus golden numbers that serving must reproduce.
- **`python/bihaba_serve/cards.py`** (standard library only):
  - **Reads banks, native cards and mlx-lm adapters.** Rank, layers and modules come from the tensors, never from `meta.json`: the next card may be rank 64 or touch other layers. Differences with `meta.json` are reported.
  - **Refuses** an A without its B, a non-F32 tensor, a rank that differs between modules, an unknown format, or a card whose `base_hash` differs from its bank.
  - **`base_hash`** is computed exactly as in CARD_FORMAT §4: files sorted by name, then each file's name followed by all its bytes. The result is cached per (path, size, mtime), because hashing 0.6 GB takes 1–2 s.
  - **`check_card_for_base`** refuses a card trained on a different base, and warns about a 4-bit base.
  - Checked against the real tensor names and shapes of the release: 133 modules, layers 9–27, no differences with `meta.json`, and the mlx-lm adapter has the same modules.
- **`scripts/cek_kartu.py`:**
  1. validates the bank and the mlx-lm adapter;
  2. checks that our `base_hash` matches the one in `meta.json`, which proves both sides use the same definition;
  3. runs the golden check in base mode: the engine without a card, greedy 48 tokens from the golden token ids, with and without speculation.

  This must pass before the card kernel: if the base already differs, runtime and merged are ambiguous.
- **Note on the golden criterion:** in the golden data, the trainer's own runtime and merged modes already differ by 0.25–0.31 in the logits, from bf16 rounding order. Our activations and summation order differ from MLX, so a mismatch at a near-tie position is allowed if the gap between the top two tokens there is smaller than that error.
- **Offline tests:**
  - shapes read from the tensors, including rank 64 on layers 3, 5 and 20;
  - four kinds of invalid card;
  - bank notes and refusals;
  - mlx-lm adapter with and without its scale;
  - the base_hash definition, cache, recomputation after a change, refusal on mismatch, and the 4-bit warning.

### Live speech-to-text no longer slows down other users' chat (GPU budget for captions)
- **Measured** with the new `scripts/cek_beban.py` on Bihaba MoE, chat decode tok/s next to each load:

  | Load | Chat decode |
  |---|---|
  | One person speaking (live STT) | **80%** |
  | One person listening (TTS, realtime) | 101% |
  | TTS nonstop (upper bound) | 59% |

  With the threshold set before measuring (above 15% is a priority), live STT was the problem: one live caption costs about 300 ms of GPU and ran every 0.8 s, about 27% of the GPU.
- **While the chat engine is in use** (`gate.busy`), the time between captions is now the larger of 0.8 s and the last caption's cost divided by `BIHABA_PARTIAL_BUDGET` (default 0.10). A 300 ms caption then runs about every 3 s. When the chat engine is idle, nothing changes.
- **Unchanged:** final transcripts and their accuracy and latency, voice detection, and barge-in, which uses voice detection, not captions. Only the live caption text refreshes less often while someone else is chatting. This applies to `/v1/audio/live` and to the voice assistant, including its own answer.
- **Offline tests:**
  - caption spacing when idle, when busy, with a cheap caption, without the hook, and when the hook fails;
  - `gate.busy`;
  - the wiring in the server and the assistant.

### `BIHABA_MMA_MIN_M4` to measure 2–3-row verification through the MMA kernel (test only)
- 3-row verification is the most expensive step per token (dense FFN 2.54× a decode step at M=3, 1.41× at M=2). llama.cpp PR #29869 (Oct 2026) moved 2–16-row Metal mat-muls to 8×8 simdgroup MMA, because mat-vec cost grows with every row; on an M3 Ultra MMA won from 3 rows for Q4_K and from 2 for most types. Our `qmm_*_mma8` already handles any M ≤ 8 (rows past M are zero-filled), but only from M=4.
- `BIHABA_MMA_MIN_M4=2|3` lowers that threshold for 4/2-bit so the `n2=`/`n3=` cost lines can be compared on an M1 Max. The default stays 4. With it set, M=2..3 verification is no longer bit-identical to M=1 decode, as M≥4 already is.

### Pipelined greedy decode for the qwen35 engine (on by default, `BIHABA_PIPE=0` turns it off)
- **Measured on the Mac (M1 Max):**

  | Model | Without pipe | Pipelined | Gain |
  |---|---|---|---|
  | 9B (bench) | 58.3 | **60.6 tok/s** | **+3.9%** |
  | Bihaba MoE (bench) | 111.3 | **120.3 tok/s** | **+8.1%** |
  | 27B (`uji_semua`) | 19 | **20** | |

  Both bench checks pass, identical 128/128 and discarded-step 128/128. `BIHABA_PIPE=1 uji_semua` passes everything with identical answers. On a server with the pipe on, `cek_antrean` passes: answers with `seed` stay identical under concurrency. `cek_sela` also passes: preemption works with the discarded pipeline step, and the long answer now takes 3.6 s instead of 4.1–4.2 s. All the acceptance criteria are met, so the pipe is on by default, as in the transformer engine since 1.8.4.dev19.
- **Greedy only** (temperature 0, no repetition penalty), and not while speculation has a draft. Chat with sampling, such as the Web Console default of 0.6, does not gain; that would need sampling on the GPU.
- **`BIHABA_MMA_MIN_M4=3` measured (9B):** 3-row verification gets more expensive, n3 42.8 → 51.7 ms. The dense FFN at M=3 takes 31.85 ms, the same as M=8 (32.06 ms), because mma8 pads 3 rows to 8. Moving the threshold is not the answer; a dedicated 2–4-row kernel that reads each weight once for several rows is the next candidate. The default stays 4, and the variable stays as a measuring tool.
- **What:** the transformer engine has overlapped decode steps since 1.8.4.dev18 (step N+1 is submitted before step N finishes, +22% on 0.3B). qwen35 was left out (§37.5) because the extra step at EOS updates the DeltaNet/conv state in place and cannot be rewound. Now each DeltaNet layer has a second state buffer: the pipelined step reads the current state and writes the other one, and the engine swaps the two. Throwing away the extra step is just swapping back, so it costs no extra memory traffic and the arithmetic is the same as before.
- **Scope:** greedy M=1 without repetition penalty, dense and MoE Qwen3.5. Qwen4 (CPU PLE needs the token) and requests with images (CPU MRoPE) keep the normal loop. When n-gram speculation has a draft, the loop leaves the pipeline for that step.
- **Cost:** one extra copy of the DeltaNet/conv state (about 48 MB on 9B).
- **Bench checks:** the bench prints the pipelined and unpipelined numbers side by side, checks that the tokens are identical, and checks that a thrown-away step leaves the same output (`identik N/N, buang N/N`). If either check fails, the bench line falls back to the normal number.

### The first request after a pause is no longer slow (Metal residency)
- **Measured** with `scripts/cek_ttft.py --idle` on Bihaba MoE: after 10 s or more of idle, a 22-token prefill took 460–480 ms instead of 83 ms. macOS read 0–11 MB back from disk, so the pages were still in RAM. The weights are file mappings wrapped with `newBufferWithBytesNoCopy`; Metal wires such a buffer only while a command uses it and releases it about 2 s later, so the next request waited for the weights to be wired again. It was not a cold start, and not a new-conversation path: `--awal` showed only the first request after a pause is slow.
- **`engines/residency.h`**, used by the qwen35 and transformer engines (chat, and speech-to-text):
  - one `MTLResidencySet` with the weight buffers, including the GPU segments of split files (Qwen4's CPU-only PLE table stays out), plus the KV caches and DeltaNet/conv state;
  - a heartbeat (a GCD timer every 500 ms) calls `requestResidency` until `BIHABA_RESIDENCY_KEEP_S` seconds after the last request (default 600). After that, or when macOS reports memory pressure (`kern.memorystatus_vm_pressure_level` above normal), it calls `endResidency`, so an idle server gives the memory back as before;
  - the set is not attached to the command queue: a command buffer from a queue that holds a set waits for the whole set to be wired, which would make the first request after the set is released slower still;
  - this is the same approach as llama.cpp's Metal backend.
- Daemon mode only. The bench path that `uji_semua` measures is unchanged, and only timing changes, not results. Needs macOS 15 or later; on older systems it does nothing. `BIHABA_RESIDENCY_KEEP_S=0` turns it off.
- **`scripts/cek_ttft.py`** measures TTFT per scenario: first message, follow-up, and pasted text of N tokens. It also prints the share of TTFT that is prefill, which bounds what prefill-while-typing could save. `--awal` tells new-conversation cost from first-after-pause cost; `--idle 0,10,30,…` waits and also counts macOS page-ins. The measurements also settled prefill-while-typing:
  - follow-ups already take 89 ms;
  - only long pastes would gain, and to keep answers identical the background prefill must stop on the 2048-token chunk grid, so a 1000- or 2000-token paste would gain nothing;
  - a background chunk cannot be interrupted for a voice turn.

  It is not built.

### Code is not read aloud
- **The voice assistant read code blocks symbol by symbol** ("def hitung open paren x colon…"); `speakable()` only removed the backticks. A ```` ``` ```` block is now replaced by one short cue in the speech language ("Kodenya ada di layar." / "The code is on the screen."), and is silent in other languages. The code itself still appears in the chat.
- **The cleanup stays prefix-stable, as the sentence splitter needs.** Like an unclosed `<think>`, an unclosed code block cuts the text there: nothing from inside it is spoken, and once it closes it becomes the cue.
- **The Web Console's 🔊 read-aloud already skipped code blocks;** it now speaks the same cue.
- **Offline test:** a reply with a code block, streamed in 3-character deltas, with and without the cue. The code is never spoken, and the prose before and after it is complete.

### Preemption between turns: a voice turn does not wait for a long chat
- **Measured first:** continuous batching is not worth it on this hardware yet. `--profile` component times, with the batch-able parts (FFN/MoE, lm_head) shared and DeltaNet and attention per conversation, give 1.1–1.5× total throughput for 2–4 users on Bihaba MoE, Qwythos 9B and Qwen4. MoE tokens pick different experts, and the dense M=2–4 kernels are not yet efficient (dense FFN 1.41× at M=2, 2.54× at M=3). Only 8 users would reach 1.3–2.5×, and each user would get slower. What hurt in practice was latency: a voice turn or a short chat waiting behind a long answer.
- **Engine (qwen35):**
  - SIGUSR2 = yield. It stops at the next step boundary like a cancel, but keeps the end state in the checkpoint LRU through the proven `snap_end` path.
  - `ready` announces `"yield": true`, and `done` reports `"cancelled"`.
  - Continuing needs no new engine code: a request with the prompt plus every token already emitted matches the snapshot, restores it and prefills one token.
  - The transformer engine is unchanged (no yield, so its requests are never interrupted).
- **Gate:**
  - `should_yield(tk)` is checked per token. It is true when a higher-priority ticket waits, or, with `--queue-slice N` (default 2 s; 0 turns it off), when another client's chat waits and the holder has held the engine for N seconds.
  - `resume_wait(tk)` releases the slot and waits again: in front of its class after a higher-priority interruption, or in normal round-robin after a slice.
  - The hold time counts only the time actually holding the engine.
  - A client that disconnects during the pause is dropped without disturbing the new holder.
  - The dashboard shows how many requests were preempted.
- **Daemon:** `ModelPool.session` attaches a hook. `stream_prompt_ids` sends SIGUSR2 at a token boundary, absorbs the tokens already in flight, and releases `gen_lock` and the gate while paused. It then sends the continuation with the same detokenizer and stop filter, so the client sees one uninterrupted stream. Statistics cover the whole answer, plus `preempted` and `paused_ms`. If the model is swapped during the pause, the stream ends with a clear error and no output leaks. Never interrupted: requests with `seed`, images, audio, or a repetition penalty ≠ 1. `bihaba_stats` now also has `queue_ms`.
- **`scripts/cek_sela.py`** measures, on a running server, a short chat and a voice turn entering during a long chat: how long they wait, the long chat's pause, and whether its text stays the same as running alone. The voice connection, including loading the speech models, is opened with a warm-up turn before the measurement.
- **Measured** on M1 Max with Bihaba MoE (`--top-k 4`) during a 400-token answer (4.1 s alone):

  | Case | Before | Now |
  |---|---|---|
  | Voice turn: waiting for the engine | about 3.0 s | 10 ms |
  | Voice turn: first token | about 3.1 s | 101 ms |
  | Voice turn: first audio | about 3.3 s | 234 ms |
  | Second user's short chat (with `--queue-slice 2`) | 2.95 s | 1.12 s |
  | Long answer, per interruption | – | 108–120 ms (largest token gap 126–139 ms) |

  With a 2 s slice, that is under 5% of the long answer's speed, and only while users compete. The default is therefore 2 s. The long answer's text differs from running alone at the same place whether or not it is interrupted; that comes from the speculative estimate carried across requests without `seed`, not from the continuation.
- **Offline tests (87):**
  - a fake engine with qwen35 yield semantics: the continued text is identical to the uninterrupted one, with two pauses, and the snapshot is reused;
  - end to end through the real `ModelPool.session`: a voice turn interrupts a long chat on the same daemon and enters at a token boundary, and the chat text stays identical. A mutation run confirmed this test catches the deadlock that holding the engine-pipe lock through the pause would cause; that was found and fixed before delivery;
  - no interruption with seed or penalty;
  - a model swap during the pause gives an error with no leak;
  - gate: voice interrupts, and the chat resumes before another waiting chat; slice alternation; a cancel during the pause; `gen_lock` released while paused.

### Fair, bounded queue for the chat engine
- **Before:** every chat request simply waited on one lock. The queue had no limit and no timeout, and the order was not guaranteed. A client that had already gone still got its turn and used the engine, and a voice-assistant turn waited behind long chat answers.
- **`gate.py` (standard library only)** sits in front of the engine for chat completions, `state/bake` and `state/clear`, and for assistant turns:
  - **Priority:** voice, then chat, then background (kept for later pre-encoding and prefill work).
  - **Fairness between clients:** the OpenAI `user` field or the IP identifies a client, and each assistant connection is its own client. Only each client's oldest request competes, and the client that has waited longest since it was last served goes next.
  - **Limits:** `--queue-max` (16) waiting and `--queue-per-client` (4) running or waiting give `429`. `--queue-timeout` (120 s) gives `503`. Both answers carry `Retry-After`, from a moving average of how long a request holds the engine, and an error `code` (`queue_full`, `client_limit`, `queue_timeout`).
  - **Cancellation while waiting:** an HTTP client that disconnects (EOF seen with `MSG_PEEK`) is dropped and recorded as 499; an assistant turn interrupted by barge-in, or a closed connection, is dropped too. Neither touches the engine.
  - **Reentrant** on the same thread, so a nested session cannot deadlock. A request on an idle engine takes the fast path with no waiting.
- **Visible:**
  - the assistant sends `reply.queued` with the position;
  - `/v1/metrics` has `queue`, and each request has `queue_ms`;
  - `/health` has `queued`;
  - the dashboard shows the engine queue and the refusals;
  - the chat shows "retry in N s" from `Retry-After`, and CORS exposes the header.
- **Requests with `seed` no longer depend on earlier requests.** `cek_antrean.py` found one answer out of six that differed by one token under concurrent load (`$10` vs `10` after about 45 tokens). The cause was not the queue but the speculative decoder: since 1.8.4.dev2 its acceptance estimate is carried from request to request for speed (§37). So the draft length, and with it the verification batch size and the floating-point summation order, depended on whatever ran before, and a near-tie token could flip at temperature 0. A different order of requests was enough, even for one user. Now a request that carries `seed` starts from a fresh estimate, like the bench path, so the same prompt with the same seed gives the same answer whatever ran before or alongside it. Requests without `seed` keep the carried estimate and its speed. Both engines (qwen35, transformer), one call site each; the bench path and `uji_semua` are unchanged.
- **`scripts/cek_antrean.py`** checks a running server. It compares answers under concurrent load with sequential ones (temperature 0), so the session cache must not mix users. It also checks that users alternate and that `429` comes past the per-client limit.
- **Offline tests (80):**
  - priority and round-robin order;
  - a sequential client cannot starve others;
  - full queue, per-client limit, timeout and cancellation, with no ticket left behind;
  - reentrancy;
  - the queue position;
  - over HTTP: `429` with `Retry-After`, a disconnect while waiting that leaves the engine unused, and 499, 429 and `queue_ms` in `/v1/metrics`;
  - assistant: `reply.queued`, barge-in while waiting, and priority over a chat request that was queued earlier.

  All existing HTTP tests now run through the real queue.

### Server mode (simple) and `/v1/metrics`
- **Request recorder** (`metrics.py`, standard library only). Every `/v1/*` request is recorded once it finishes, apart from the UI's own polling: method, endpoint, status, duration, and for chat and speech the model, tokens in and out, time to the first token or first audio, and tok/s. It keeps bounded buffers (the last 200 requests, the last 500 durations per endpoint) and costs a few microseconds per request; summaries are computed only when asked for. Status is taken from `send_response`, so errors and refusals are counted as well. Exceptions are recorded as 500.
- **`GET /v1/metrics`** (API key when set): totals, requests in flight, requests per minute (last minute and 15-minute average), tokens in and out, per-endpoint p50/p95 duration with TTFT p50/p95 and average tok/s, the 50 most recent requests, engine processes per slot with their resident memory (one `ps` call), RAM and the model memory budget, access settings, and the chat model and catalog.
- **🖥 server mode in the Web Console.** It hides the chat and shows a dashboard:
  - summary cards;
  - an endpoint table;
  - the most recent requests;
  - processes and memory;
  - access details, with a warning when the server is open to the network without an API key, and copyable `curl` examples for chat, speech and transcription.

  The Services, Model and Connection panels stay on the right. The dashboard polls every 3 s only while server mode is open; the choice is remembered, and every label is in both ID and EN.
- **Deferred on purpose.** Time-series charts, a Prometheus `/metrics` endpoint and GPU utilization from `ioreg` can be built on the same recorder when needed.
- **Offline tests.** Percentiles, counters and ordering of the recorder. `/v1/metrics` over HTTP: 401 without a key; a successful and a failed chat request counted with model, tokens and TTFT; UI polling not counted; process list present.

### Choosing the speech-to-text and text-to-speech models
- The server now keeps a TTS catalog, in this order: `--tts-model`, then every folder in `--models-dir` that a TTS adapter recognizes (such as Supertonic 3), then `system` (the macOS voices, when `say` exists). Without `--tts-model`, the first TTS folder in `--models-dir` becomes the default, the same way speech-to-text models are found there.
- `POST /v1/services` accepts `"model"` with `"action": "load"` for the `stt` and `tts` slots. The current model is released first, then the chosen one is loaded, with the same memory-budget check as before. The switch is refused, with a clear message, while the model is in use: an open live or assistant session, or a running transcription or synthesis. `GET /v1/services` lists `choices` for each slot. `/health` reports the TTS model by name.
- In the Web Console's Services panel, a slot with more than one model shows a picker; choosing one switches the model, and the voice list is reloaded. The panel does not refresh while a picker is open.
- Offline tests: catalog discovery and the default choice, switching that releases the old model, refusal while in use, and unknown names, for both slots.

### Web Console: answers read aloud (no microphone needed)
- With `--tts-model`, every answer gets a **🔊 read** button. Pressing it again stops.
- The **🔊 auto** switch in the composer reads each new answer sentence by sentence while it is still being written. A sentence is sent to `/v1/audio/speech` (streaming PCM) once it ends with punctuation followed by a space. Fragments under 12 characters wait for more text. Code blocks are skipped, and the text is stripped of markdown and `<think>`.
- Each sentence's audio is fetched while the previous one plays, and the PCM pieces are scheduled back to back on one AudioContext, so there are no gaps. Stop, Esc or a new question cancels the downloads and the audio.
- A voice picker lists `/v1/audio/voices`. It is loaded only when opened, so the TTS slot is not loaded just by opening the page. The language is the dictation language if one is chosen, otherwise the interface language. The switch and the voice are remembered.

### Web Console: Services panel and English interface
- **Services panel.** Shows each slot from `GET /v1/services`: chat, speech-to-text and text-to-speech, with its model, a loaded/unloaded dot, size, idle time, automatic-unload time, open live sessions and the TTS family. The optional slots have a load/unload button (`POST /v1/services`); the memory budget is shown in the header. It refreshes with the health check every 5 s. With chat only, it explains how to add voice.
- **Indonesian by default, English on request.** An ID / EN button in the header switches every interface string: buttons, labels, placeholders, tooltips, ARIA labels, status, toasts, the starter prompts, the sampling labels and the export header. The choice is stored in the browser. All strings live in one `I18N` dictionary (138 keys, the same set in both languages, checked), so adding a language means adding one block. Conversations still titled "Percakapan baru" are treated as untitled and shown in the current language. Error messages that come from the server stay in the server's language.

### Live STT, streaming step 1: local agreement with a forced prefix (measurement build)
- With `strategy: "stream"`, every partial used to transcribe the whole open segment again: for 10 s of speech that means about 130 audio tokens of prefill (cheap) and about 40 transcript tokens decoded one by one (expensive). Now, words at the start that two consecutive partials agree on (LocalAgreement-2; the last word of the newest hypothesis is never committed, since the audio may end mid-word) become a committed prefix. That prefix is appended to the prompt after `language X<asr_text>`, so the next partial prefills it and decodes only the continuation. It is used only once the language is known: the one given, or the one detected in the segment.
- Partial events now carry `stable` (the committed text, which no later partial in the segment changes), `ms` (transcription time) and `forced` (prefix length). Final events carry `ms` and `forced`.
- Finals stay **exact** by default: they are decoded in full, as on the file path, so accuracy is unchanged. `"final": "fast"` reuses the committed prefix for the final too; whether its accuracy holds is to be measured with `scripts/cek_asr_live.py --final fast` before it becomes the default. `"agree": false` restores the old full partials for A/B comparison (`--tanpa-awalan`).
- Measured on the M1 Max, Qwen3-ASR-1.7B, 28 s of Indonesian streamed in real time (`id_30s`):

  | | Partial median (max) | Final median | WER |
  |---|---|---|---|
  | Before (full partials) | 441 ms (708) | 548 ms | 1.8% |
  | Agreement, final exact (**default**) | **300 ms** (549) | 545 ms | **1.8%**, same text |
  | Agreement, final fast | 302 ms (581) | 273 ms | 3.6% |

  The default is 32% faster per partial, so 29 partials fit where 26 did, with the same final text. `final: "fast"` halves the final time but doubled the WER: one forced prefix ended in a word the full decode later corrected, giving "dapat berjalan Bapat berjalan", and punctuation shifted. It stays opt-in and is not recommended. (The "final latency" of about 3.4 s in this clip comes from the forced 12 s cuts in continuous speech: the cut is placed at the quietest point up to 4 s back, so the segment's end time is earlier than the moment of the cut. It is not transcription time.)
- Events now also carry the engine's breakdown (`enc_ms`, `prefill_ms`, `decode_ms`, `tokens`), and `cek_asr_live.py` prints their medians, to decide whether engine-level reuse is worth it.
- This step changes only the server. Engine-level reuse (keeping the decoder's KV for the audio already prefilled, and windowed encoding of only the new audio) comes next if the measured prefill and encoder times justify it.

### Supertonic: float32 GEMM on simdgroup matrices
- The vector estimator and the vocoder ran every float32 GEMM through a simple 16×16 tiled kernel (`st_gemm_f32`), which was most of the 230 ms for 8 flow steps. `st_gemm_f32_sg` computes 32×32 tiles with four simdgroups using `simdgroup_float8x8`, with K in steps of 32 through threadgroup memory (edges zero-filled) and vector loads when K is a multiple of 4. Inputs, accumulation and outputs stay float32, so the precision class is unchanged: only the order of summation differs. `BIHABA_ST_GEMM=naive` switches back to the old kernel for A/B comparison.
- Measured on the M1 Max, still identical to ONNX (every step's SNR unchanged, vocoder SNR 87.5 dB, duration equal to the SDK):

  | | Before | After |
  |---|---|---|
  | Vector estimator, per step | 29 ms | 13.6 ms (2.1×) |
  | Vocoder | 29 ms | 10.4 ms (2.8×) |
  | 6.41 s of speech, end to end | 274 ms (23× real time) | 133 ms (48×) |
  | Two paragraphs, 16.3 s | 668 ms | 326 ms (50×) |

  The official ONNX path runs at 4.5× real time. Only Apple's Accelerate (`cblas_sgemm`, CPU) is outside code; every GPU kernel is ours.
- `--ve-test … --profil` prints the GPU time per kernel type (ConvNeXt GEMM, dwconv+LN, attention, projection GEMM, RoPE, residual/mask, residual+LN). Each type gets its own command buffer, so the total is higher than a normal step; the numbers are for comparing parts.

### Voice assistant: measured, first sound sooner, honest default prompt; `uji_semua` refuses to run beside a server
- **Measured on the M1 Max** (Qwen3.6 MoE chat, Qwen3-ASR-1.7B, Supertonic 3 native, spoken question streamed like a microphone): end of speech → final 222 ms, → first token +374 ms, → first audio +1171 ms. The 17 s spoken reply was fully synthesized 1.5 s after the turn began, so playback never waits after the first sound.
- **First audio sooner.** Most of the wait was the first sentence, which the LLM often makes long. The first chunk may now end at `", "` after at least 32 characters; later chunks stay whole sentences. `"3,5"` is never split, because a space is required after the comma.
- **Default assistant prompt asks for honesty.** In the test the model invented an operator, place names and a call-centre number, and a spoken answer is easier to believe than a written one. The default system prompt now asks it to say when it does not know, and not to state numbers, schedules, prices, addresses, organisations or phone numbers it is not sure of. A `system` sent in `start` still replaces it.
- **`scripts/uji_semua.py` stops before testing if another bihaba engine or server is running** (exit code 2, with the PIDs listed; `--paksa` overrides). A server left running in another terminal had made every speed number drop at once (MoE decode 107 → 43, ViT 186 → 438 ms) while every answer stayed identical, and that read as a failed build.
- The typed-history test now waits for the first reply to finish before sending the second turn; before, the second turn could cut off the first through barge-in.

### Voice assistant and streaming speech
- **Voice assistant, `/v1/audio/assistant` (WebSocket).** The microphone stream is segmented and transcribed as in `/v1/audio/live`, and each final goes to the chat model with the conversation so far. The reply is cut into sentences while the model is still writing (`SentenceSplitter`: a sentence ends at punctuation followed by a space, so "3.5" is not split; very short sentences are joined to the next; text that runs past 160 characters without an ending is cut at a comma). Each sentence is synthesized and sent as a binary PCM16 frame, right behind its JSON header, while generation continues. The first words are therefore heard after the first sentence, not after the whole answer.
- **What gets spoken.** `<think>` blocks and markdown marks are removed. The cleanup never rewrites text it has already emitted, so sentence positions stay valid as text keeps arriving.
- **Barge-in.** If the user speaks for 300 ms or more while a reply is in progress, the LLM generator is closed (the daemon discards what the engine still sends), synthesis stops, and the client gets `reply.cancelled` so it stops playback. Utterances that arrive during a reply are merged into one turn. History is kept per connection; `history` in `start` continues an existing text chat. Turns can also be typed (`{"type":"text"}`). The TTS slot is not unloaded while a conversation is open.
- **Streaming speech, `/v1/audio/speech` with `"stream": true`.** Audio arrives as each sentence is synthesized: raw `pcm`, or `wav` with an open-ended header. `"stream_format": "sse"` sends OpenAI-style `speech.audio.delta` / `speech.audio.done` events. Input errors still come back as JSON 400 before any audio is sent. The native Supertonic adapter streams in chunks of up to 150 characters; whole requests keep the SDK's 300.
- **Web Console.** A 🗣 assistant button, shown when STT and TTS are both configured. The transcript and the reply go into the current chat, which is also sent as history. Audio is played gap-free as it arrives and stopped on barge-in.
- **`scripts/cek_asisten_suara.py <file.wav | --teks "…">`** measures what the user feels: end of speech → STT final → first token → first audio, and saves each reply to a WAV file.
- **Offline tests.** Splitter and cleanup cases. A full microphone turn over the WebSocket with a fake STT/LLM/TTS: each audio header matches its PCM frame, the TTS gets exactly the three sentences in the STT language, and the slot user count returns to zero. History across typed turns. Barge-in cancels a slow reply and closes the LLM generator early. Streaming speech as SSE and as WAV, plus the JSON 400 on empty input.

### `align`: crash-safe and documented correctly
- The README and `--help` called `align` an in-place edit. It never was: each shard is written as a copy and swapped in with `os.replace`, so readers that already map the file keep the old complete file. The documentation now says so (prompted by an outside review).
- Gaps that the review exposed, now closed:
  - **Crash safety.** The copy is fsynced before the rename and the folder after it, so a power loss right after the swap cannot leave an empty or partial file.
  - **Clean interruption.** On Ctrl-C or an error the temporary copy is deleted, and a leftover from an earlier crash is removed on the next run.
  - **Checks before the swap.** The header is validated first (a JSON object, every tensor offset inside the data block). Before the swap the copy's size and header are checked, and with `--verify` the SHA-256 of the data block, computed while copying and again from the fsynced copy, must match. File permissions are kept.
  - **HuggingFace cache symlinks are skipped.** Rewriting a `blobs/<hash>` file would make its content no longer match its name, and replacing the link with a real file would double the disk use.
- One implementation: `scripts/align_safetensors.py` now calls the same module as `bihaba-serve align`. The two copies differed: only the script checked the size of the copy. New flags `--check` (report only) and `--verify`. The exit code is non-zero if any shard fails or, with `--check`, needs aligning.
- Offline tests cover the two cases the review asked for:
  - interrupting `align` midway leaves the original byte for byte and readable, with no temporary file left behind;
  - a reader that has the file `mmap`ed during `align` keeps reading the old bytes, while a new open gets the aligned file.

  The other tests check that tensor bytes and the header are preserved, `--check` changes nothing, leftover temporary files are cleaned up, symlinks are skipped, and a header with out-of-range offsets is refused.

### Supertonic 3 native is the default TTS path
- Measured end to end on the M1 Max (`scripts/cek_supertonic_metal.py`): the character ids for the reference sentence equal the SDK's exactly (96 of 96), and the duration equals the SDK's (relative difference 1.5e-7). 6.41 s of speech in 274 ms, 23× real time (text and duration 14 ms, 8 flow steps 230 ms, vocoder 30 ms), against 4.5× for the ONNX bridge. Two paragraphs through the adapter, with chunking and the 0.3 s pause: 16.32 s in 668 ms (24×). Engine ready in 0.74 s.
- `make all` builds `bihaba-supertonic`, and `install.sh` installs it with its kernels.

### Supertonic 3 native port, stage 2d: full pipeline and `supertonic-metal` adapter
- Measured in the previous stages, every module matches ONNX: vocoder cosine 1.000000 (SNR 87.5 dB), vector estimator per step SNR 106–112 dB, 8 chained steps plus the vocoder against the SDK waveform cosine 1.000000 (SNR 77.3 dB), text encoder SNR 123.3 dB, duration within 1.4e-7. Time on the M1 Max for 6.4 s of speech: text encoder 14 ms and duration 2 ms on the CPU, flow matching about 29 ms per step and the vocoder 30 ms on the GPU.
- `bihaba-supertonic --serve <model>` is a daemon with the same NDJSON style as the other engines. It takes character ids, a voice, a speed, a step count and an optional seed, and writes PCM16. The pipeline follows the SDK's `Supertonic.__call__`: duration divided by speed, latent length and mask computed the same way (float32 arithmetic as in numpy), Gaussian noise, the flow steps, the vocoder. Voice styles are read from `voice_styles/*.json`.
- Text preprocessing (`python/bihaba_serve/supertonic_text.py`, standard library only) is a direct port of the SDK's Python: NFKD, emoji and symbol cleanup, punctuation spacing, closing period, language tags, the unicode indexer, and the paragraph/sentence chunking (300 characters, 120 for Korean). Keeping it in Python with the same regular expressions and `unicodedata` gives the same character ids as the SDK. Chunks are joined with 0.3 s of silence, as in the SDK.
- `--tts-model ~/models/supertonic-3` now picks the native engine when the converted weights exist (`<model>/bihaba/*.safetensors`, written once by `~/tts-env/bin/python scripts/supertonic_konversi.py <model>`); otherwise it keeps the ONNX worker. `BIHABA_TTS_BACKEND=onnx` forces the old path. The native path needs no Python packages or onnxruntime at run time. Supertonic's speed range is 0.7–2.0; values outside it are refused with a clear message.
- `python3 scripts/cek_supertonic_metal.py <model> [<reference dir>]` checks the chain end to end: the character ids for the reference sentence must equal the SDK's recorded ids exactly, the engine's duration must equal the SDK's, and it prints per-stage timings and writes WAV files to listen to. The starting noise is our own random generator, so waveforms are not compared sample by sample.
- Offline tests: preprocessing and chunking cases, the indexer, the adapter protocol against a fake engine (chunks, silence, errors), and the native/ONNX selection.

### Supertonic 3 native port, stage 2c: text encoder and duration predictor (CPU, test only)
- Both modules are small (9.0M and 0.86M parameters) and run once per utterance over about 100 characters, so they run on the CPU through Accelerate (`cblas_sgemm`), which takes milliseconds, while the GPU stays busy with the vector estimator and the vocoder.
- Text encoder: character embedding, 6 ConvNeXt blocks (dilations 1 1 2 2 4 4, symmetric edge padding), 4 VITS encoder layers (relative-position attention with a window of 4, 4 heads × 64), plus the ConvNeXt output. Then two attentions to the voice style (keys from a fixed learned table through tanh, values from the voice), where the second attention's residual goes back to the input of the first, as in the graph, and a final LayerNorm.
- Duration predictor: a sentence token in front of the character embedding, 6 ConvNeXt blocks, 2 VITS encoder layers (2 heads × 32), the sentence token's output projected and joined with the 128-value duration style, then 192 → 128 → PReLU → 1 → exp, giving the duration in seconds.
- `./build/bihaba-supertonic --text-test ~/bihaba-acuan/supertonic` compares both with the ONNX references. The `.npz` reader now also reads int64 and float64 arrays (the text ids).

### Supertonic 3 native port, stage 2b: vector estimator on Metal (test only)
- The flow-matching vector estimator (64M parameters, called once per step, 8 steps by default) is written from its ONNX graph. Classifier-free guidance is inside the graph, so each step runs two branches: conditional (text, voice style) and unconditional (learned special tokens). Each branch runs proj_in, then four groups of: four ConvNeXt blocks (kernel 5, dilations 1 2 4 8), a time embedding added, a ConvNeXt block, cross-attention to the text with rotary positions scaled by length, a ConvNeXt block, and attention to the 50 voice-style tokens. After four more ConvNeXt blocks comes proj_out, then the Euler update with the guidance weights read from the weights file.
- The text keys and values (with rotary positions) and the voice-style keys and values are computed once per utterance on the CPU with Accelerate and reused for every step; the GPU runs the rest of each step. The scalar constants of the graph (padding, head shape, attention scale, guidance weights, time-embedding frequencies) are read from the weights file, not copied into the code. Float32 throughout.
- `./build/bihaba-supertonic --ve-test ~/bihaba-acuan/supertonic [--wav out.wav]` checks every recorded step against ONNX, comparing the change each step makes (out − x), which is stricter than comparing the output. It then chains all steps from the recorded starting noise using its own outputs, runs the Metal vocoder on the result, and compares the final waveform with the official SDK's.
- The ConvNeXt depthwise kernel is now shared: kernel size, left padding and per-branch rows are parameters, so the vocoder uses the same kernel (its numbers are unchanged).

### Supertonic 3 native port, stage 2a: vocoder on Metal (`make supertonic`, test only)
- New engine `engines/supertonic/` (binary `bihaba-supertonic`, not yet part of `make all` or the server). The vocoder (25.3M parameters) is written from the ONNX graph: unpacking the 144-channel latent to 24 channels × 6 frames, the input conv, 10 ConvNeXt blocks with dilations 1 2 4 1 2 4 1 1 1 1, BatchNorm, and the conv + PReLU + conv head, 512 samples per frame at 44.1 kHz. Every convolution is causal with edge padding, so it runs as im2col plus the existing half-precision GEMM (`vis_gemm_k16`, float accumulation); the residual stream stays in float32, and the ConvNeXt layer scale is applied in float rather than folded into half weights.
- A float32 precision path (`--mode f32`: float weights and activations in every GEMM, a tiled float GEMM kernel) sits beside the half path, to measure how much of the difference from ONNX is half precision. Measured on 6.41 s of audio: the float32 path matches ONNX (cosine 1.000000, SNR 87.5 dB, max difference 0.00004) in 30.2 ms (212× real time); the half path gives cosine 0.999809, SNR 34.2 dB in 12.4 ms (516×). So the port is exact and the whole gap was half precision. Float32 is the default, because the vocoder runs once per utterance and 212× real time leaves ample room.
- `./build/bihaba-supertonic --vocoder-test ~/bihaba-acuan/supertonic [--mode half|f32|both] [--wav out.wav]` feeds the recorded latent from `ref/vocoder_0.npz` and compares the waveform with the ONNX output (cosine, SNR, max difference) and prints the speed. Pass mark: cosine ≥ 0.9999.

### Supertonic 3 adapter (ONNX bridge)
- `--tts-model ~/models/supertonic-3` picks the adapter from the folder (`onnx/vector_estimator.onnx` + `vocoder.onnx`). Supertonic 3 (99M parameters, 31 languages including Indonesian, flow matching + vocoder) runs through its official SDK in a worker process in a separate Python env (`--tts-python`, default `~/tts-env/bin/python`), with NDJSON over stdin/stdout like the engines. The server core keeps no dependency; onnxruntime and `supertonic` live only in the worker env. One failed request does not stop the worker.
- This is a bridge: it gives Supertonic speech through the same `/v1/audio/speech` now, and it is the correctness reference for the native Metal port. The graph is small and standard (text encoder 9.0M, duration predictor 0.9M, flow-matching vector estimator 64.0M run for several steps, vocoder 25.3M; Conv1d, LayerNorm, GELU, attention), measured at 6.35 s of audio in 1.81 s on the CPU through ONNX.
- Measured: 5.8 s of Indonesian speech in 1.29 s (4.5× real time, 44.1 kHz) from the CLI; through the server, the speech transcribed back by our own STT gave the same sentence, except the Acehnese place name "Ulee Lheue" heard as "Uli Loe".
- `scripts/supertonic_ekstrak.py` prepares the native port: a detailed dump of every graph (each node with its inputs, outputs and attributes), the weights as safetensors, and reference inputs and outputs of every ONNX call while the official SDK synthesizes a test sentence (recorded by wrapping `onnxruntime.InferenceSession.run`, so the text ids and voice style vectors are exactly the SDK's), plus the SDK's Python source for the text preprocessing.
- The model weights are under BigScience Open RAIL-M (use restrictions such as no impersonation); bihaba does not bundle them.

### Text-to-speech slot: `/v1/audio/speech`, `/v1/audio/voices`, adapter interface
- `POST /v1/audio/speech` (OpenAI-style: `input`, `voice`, `response_format` wav/pcm/flac/aac, `speed`, plus `language`) and `GET /v1/audio/voices` talk only to a `TtsBackend` interface: `voices()` and `synthesize(text, voice, language, speed) → PCM16`. A new model is a new adapter chosen by `--tts-model`; the planned families are non-autoregressive flow/diffusion models with a vocoder (Supertonic 3 first) and LLM + audio codec models (the LLM part reusing the existing engines).
- First adapter, `system`: the voices built into macOS (`say`), present on every Mac with no download, Indonesian included (Damayanti). It tests the contract end to end and gives working speech now; switching to a better adapter later changes no client.
- `tts` is a slot in the service registry: loaded on first use, released when idle, listed and controlled in `/v1/services`. `bihaba-serve speak "teks" --language id -o out.wav` (and `--voices`) works without a server.

### Service registry, first step: slots, memory budget, idle unloading
The server now treats each capability as a slot. `chat` (LLM with vision) is always loaded; `stt` (Qwen3-ASR) is optional, loaded on first use and released after `--idle-unload-min` minutes without requests (default 15, 0 = never). It is never released while a live WebSocket session is open, and an unload waits for a transcription in progress. Before an optional slot is loaded, the model sizes (the `.safetensors` files, which mmap maps one to one) are checked against `--mem-budget-gb` (default 75% of RAM); the request is refused with a clear message instead of pushing macOS into swap. `GET /v1/services` reports every slot (loaded, model, size, idle time, open live sessions) and `POST /v1/services {"slot":"stt","action":"load"|"unload"}` loads or releases it. TTS and image generation will plug into the same slots.

## v1.8.5
Qwen4 arrives with text, long context, speculation and image input, and bihaba gains speech-to-text, for files and live. All 6 text classes and the vision row pass `scripts/uji_semua.py` with answers identical to the baseline.

| Qwen4-35B-A3B vs mlx-lm PR #2141 (M1 Max) | bihaba | mlx-lm | Difference |
|---|---|---|---|
| Decode, 512-token prompt | 73.7 tok/s | 42.1 | +74.9% |
| Prefill, 512 tokens | 529 tok/s | 458 | +15.5% |
| Decode at 8k | 62.1 tok/s | 38.0 | +63.6% |
| Prefill, 8k tokens | 587 tok/s | 520 | +12.9% |
| Image prompt (229 tokens): time to first token | ≈724 ms | ≈861 ms | −16% |
| Image conversation decode | 67–71 tok/s | 35.7 | +88–99% |

Speech-to-text (Qwen3-ASR-1.7B, BF16): files at 16–23× real time with WER 0–0.6% on the test clips; live finals 0.6–0.7 s after a pause. Also in this release: hybrid MoE prefill (Qwen3.6 MoE 719 → 773 tok/s), cheaper 2-row verification on MoE (Qwen4 1.83× → 1.55× a decode step), corrected speculation claims, and the runtime renamed to Bihaba-Metal.

### Live speech-to-text: WebSocket `/v1/audio/live` and dictation in the Web Console
- One API for other apps (web, mobile, server-to-server): the client sends PCM 16-bit 16 kHz mono in binary frames, the server answers with JSON events `ready`, `partial`, `final` (text, start/end in seconds, language) and `end`. Control messages: `{"type":"start","language","prompt","strategy","silence_ms"}` and `{"type":"stop"}`. The WebSocket handshake and framing (RFC 6455) are written on the standard library, so the server still has no web dependencies. Browsers cannot set an Authorization header on a WebSocket, so the API key may also come as `?key=`.
- Segmentation runs in the server, so every client behaves the same: 20 ms frame energy against an adaptive noise floor, speech after 60 ms above threshold (keeping 200 ms before the onset), a segment ends after `silence_ms` (default 500) of silence, and segments longer than 12 s (`max_segment_s`, 4–30) are cut at the quietest point. Segments with less than 300 ms of speech are dropped as noise. The language of the first segment is kept for the rest.
- `strategy: "segment"` sends a final per pause (level 1). `strategy: "stream"` also re-transcribes the open segment every 0.8 s while the transcriber is idle and sends it as `partial` (level 2 at the API level; an incremental engine path with a windowed encoder and reused KV can later serve the same protocol).
- Web Console: a 🎙 button (shown when the server has an ASR model) streams the microphone and writes partial and final text into the message box, with a language choice (auto, Indonesian, English). ASR models are no longer offered in the chat model list.
- The ASR service transcribes 0.5 s of silence once when it loads, so the audio encoder is ready before the first user speaks.
- Measured with real Qwen3-ASR-1.7B at microphone speed: WER of the joined finals 0.0% (Indonesian 28 s) and 0.3% (English 5 min, streamed 4× faster); a final arrives 0.63–0.68 s after the end of a pause; `stream` sent 26 partials over 28 s, the text growing while the audio played. The test clips have no 500 ms pauses, so the first segment was cut at the old 20 s limit and its final came 2.1–3.2 s late; hence the 12 s default and the warm-up.
- `scripts/cek_asr_live.py` streams a WAV file at microphone speed (or faster) and reports every event, the final latency (receive time minus segment end) and the WER of the joined finals.

### Speech-to-text in the server: `/v1/audio/transcriptions`
- OpenAI-compatible endpoint (multipart `file`, `language`, `prompt`; `response_format` json, text or verbose_json) and `bihaba-serve transcribe FILE --model <Qwen3-ASR>`. Start the server with `--asr-model <folder>`, or put the model in `--models-dir`; the ASR engine is loaded on the first transcription and kept apart from the chat model.
- Any audio CoreAudio reads (wav, mp3, m4a/aac, flac, caf, aiff) is converted to 16 kHz mono WAV with macOS `afconvert`.
- The prompt follows mlx-audio's `_build_prompt` with one `<|audio_pad|>`; the transformer engine runs the audio encoder, expands the pad to the N encoder tokens and injects the embeddings in prefill (the same path as `--asr-test`). The KV before the audio is reused; from the audio on it is recomputed. The language is auto-detected (`language X<asr_text>`) unless given (ISO codes such as `id` map to Qwen3-ASR names).
- Audio longer than 40 s is cut at the quietest 20 ms frame in the 8 s before each 30 s mark, and the language detected in the first segment is used for the rest. One 392 s pass could lose its way: the Indonesian 5-minute clip as M4A was detected as Malay and repeated itself (WER 40.8%, against 1.8% as WAV).
- Qwen3-ASR models are detected (`qwen3_asr`) and kept out of the chat catalog. `scripts/cek_asr_api.py` checks that the prompt ids equal mlx-audio's and measures WER and speed through the server path, also with M4A input.

### Cheaper 2-row verification on MoE models
Verifying a 1-token draft (2 rows) on Qwen4 cost 1.83× a decode step, measured with `--profile`; ideally it is closer to 1.2× outside the experts. Two causes:
- The split-K hyper-connection path, chosen for M ≥ 2 because it is fastest at M=8, is the slowest at M=2: 93 µs per sub-layer against 58 µs for the plain down-projection plus the fused up/mix. It now starts at M=4 (`BIHABA_Q4_SK_MIN`). Sweep: n2 25.3 → 21.0 ms, n3 31.1 → 28.9 ms; n4–n8 keep split-K.
- The wide 2-row kernels (`w16m`) were off for every MoE model. They are now on for M=2 (Qwen4 lm_head at M=2: 2.13 → 1.52 ms). The 3-row variant stays off: it made n3 worse (31.1 → 42.2 ms).
Qwen4 n2: 1.83× → 1.5× a decode step, n3: 2.21× → 2.08×. All test classes stay identical, the MoE chat answers included. This matters most for n-gram speculation on real text, where many steps verify only 1–2 draft tokens.
`scripts/spek_nyata.py` (new) measures n-gram speculation on everyday text through the daemon path: prose, chat, code, rewriting a given text, JSON extraction and a two-turn code revision. It reports greedy and speculative tok/s, tokens per step and acceptance, and checks that the speculative text is identical to greedy.
Results, and two corrections to earlier claims: on everyday single replies the speedup is median 1.00× (Qwen4) and 1.02× (9B), at most 1.09×, not the 1.2–2× the README stated; prose and chat get almost no drafts (1.00 tokens per step). And speculation is not bit-identical to plain greedy on real text: 5 of 12 replies branched. The script's diagnosis (first branch token, then the top-5 logits of plain M=1 decode there through `--ids-gen`) shows every branch is to a top-3 token at a near-tie: two exact ties in the fp16 logits, gaps 0.016 and 0.094, and one 0.41 after 79 tokens on Qwen4 (verify-written KV cache plus MoE routing sensitivity). Plain greedy re-run through the CLI matched the daemon up to every branch point. The README now says this instead of "lossless".

### Qwen4 MTP (preparation, no engine change yet)
- `scripts/ambil_mtp_q4.py` extracts the Qwen4 MTP layer (31 `mtp.*` tensors, which MLX conversions drop) from the last three shards of the original `Qwen/Qwen4-35B-A3B` checkpoint into `<model>/mtp/mtp.safetensors` (66 tensors, 0.46 GiB). Nothing is guessed: the conversion rules are calibrated on the backbone tensors that the same shards contain against the MLX model (cos 0.993–0.995 for every quantized type, norms stored as 1 + w, `block_inject_weight` appended to `input_mix_weight_down`, experts gate before up: cos 0.995 against −0.0003).
- `scripts/ukur_mtp_q4.py` measures draft acceptance offline with mlx-lm (prose, chat, code; draft depth 1–3, teacher-forced like a speculative verify step), before any kernel is written.
- Result (128 greedy tokens per prompt): first-draft acceptance 47% on prose, 65% on chat, 94% on code; the second and third drafts drop to 13–60% conditional. With the measured verify costs (n2 1.5×, draft ≈ 0.09×), one gated draft gives about 1.0× on prose, 1.09× on chat and 1.19× on code. The engine implementation is deferred: the gain is moderate, and n-gram speculation already covers much of chat and code. The structure is confirmed: adding the next-token embedding to every stream is required (68.5% against 14.8% without).

### Name: Bihaba-Metal
- The runtime is now called **Bihaba-Metal** everywhere (README, source headers, startup banners of both engines, `"engine"` in the server response). Taalas is the name of an existing AI chip company, and one name for the runtime is clearer.
- The legacy single-file formats are removed: the `.taalas2` loader (`TAALAS02`, about 100 lines) had no writer in the repo, and `.taalas` for the transformer engine had no loader at all. Models load from a folder (`config.json` + `*.safetensors`); a file path now gives a clear error. `uninstall.sh` no longer looks for the old `com.taalas.qwen35` LaunchAgent. The FP16-scale kernel path (`IS_BF16_C = false`) stays as a function constant.

### Qwen4-35B-A3B (`qwen4_moe`) in the qwen35 engine (text)
- Written from the mlx-lm PR #2141 reference (`qwen4_exp`). The residual stream is 4 hyper-connection streams in f32. Each sub-layer starts with a GatedResidual: per-group RMSNorm, a low-rank mix and a per-stream inject. A final mixer replaces the final norm.
- PLE n-gram at layer 2. The hash (splitmix64 over 2- and 3-grams, reset at EOS) and the lookup of 16 rows from the 4-bit tables (about 11 GB, zero-copy mmap) run on the CPU. The gate, the dilated conv and its state run in Metal. The PLE state and n-gram history live in the DeltaNet conv buffer, so reset, snapshot and `.tstate` include them automatically.
- DeltaNet output gate is sigmoid (`output_gate_type`); the BF16 router uses a new dense matvec kernel.
- Long context (QSA indexer, above 2048 tokens) is implemented: raw and block keys are cached in an extra K-cache slot, so snapshots and `.tstate` include them. Scores are computed in tiles, the top 512 blocks are chosen by a 4-pass radix select on the GPU, and attention runs on copies of the decode and flash-prefill kernels with a block bitmask. The Qwen3.5 kernels are untouched. Speculation is still off and vision is not supported yet.
- QSA speed: decode builds a list of selected blocks, and attention is split across 16 threadgroups per head and merged. Prefill uses a **per-query gather** (`q4_qsa_gather`): one threadgroup per token × KV head, with the 8 GQA query heads forming an 8×256 MMA tile. Measured: the union of choices across 32 neighbouring queries covers 100% of tiles at 8k, so masked dense with tile skipping gained nothing (99 ms vs 76 ms dense per layer); the gather takes 33 ms. Indexer scoring uses MMA (14.4 → 3.4 ms per layer).
- Parallel expert grouping for MoE prefill (`moe_grp_count/scan/scatter`, output identical): 3.05 → 0.17 ms per layer at M=2048. It is used only for top-k ≥ 6 or when there is no shared-expert overlap; at top-4 the old single-threadgroup kernel stays hidden behind the shared swiglu (719 old vs 711 parallel).
- Expert tiles for MoE prefill (all bit-identical to t32): the down-proj now uses a 32-token × 64-feature tile (`moe_down_t32n64`, 3.35 → 3.63 TFLOPS at M=2048); gate+up stays t32 (n64 3.12, K-step 64 2.44 TFLOPS). The K-step-64 variant was dropped. `BIHABA_MOE_SW` / `BIHABA_MOE_DN` (0 t32, 1 n64).
- Speculative decoding for Qwen4: verify steps do not advance the PLE conv state or the n-gram history. Both are committed together with the DeltaNet state (`pending_dn_commit`) for the first n_acc tokens: the GPU state from `xc` rows still in the buffer, the history on the CPU before the next step's embedding. The QSA indexer cache needs no commit; rejected positions are recomputed, as in the KV cache.
- Qwen4 speculative verify (M=8): the split-K down-proj per stream and the separate act+up+mix path are now used from M ≥ 2 (before: only in prefill). Measured per layer: down N=260 with MMA-8 162 µs vs split 44 µs; fused upmix 104 µs vs separate 29 µs. M=1 decode keeps the fused path. `BIHABA_Q4_SK_MIN`.
- Qwen4 vision (first stage): the tower is standard Qwen3-VL (27 blocks, 2D RoPE, bilinear learned `pos_embed`, 2×2 merger → 2048), so the existing encoder is reused. The loader accepts the `model.vision_tower.` prefix and a 2D `patch_embed` (Linear [hid, C·T·P·P]). The QSA indexer uses MRoPE (t, h, w) for image tokens: indexer queries at `positions.tokens`, block keys at the block's first token (`positions.blocks`), as in mlx-lm. `scripts/acuan_vision_q4.py` builds the reference from mlx-lm (same format as `acuan_vision.py`).
- `--vision-gen` now runs prefill twice and reports the warm time (and the cold time separately), as `--ids-gen` does. The first run includes page-in of the weights. `acuan_vision_q4.py --bench` measures mlx-lm bf16 warm (ViT, prefill, decode separately, 3 trials) without writing the reference.
- Hybrid MoE expert tiles for prefill with t16 (policy B): experts with ≤ `BIHABA_MOE_SMALL` tokens (default 8; sweep 0/2/4/8/12/16 → image prompt 601/569/548/542/550/562 ms) use `moe_*_g4` (SIMD dot, weights read once per ≤4 tokens, no dequantization into threadgroup memory), dispatched concurrently with the MMA tiles of the busy experts. Measured cause: at t16 the cost follows the number of tiles, not the number of pairs. The 229-token image prompt routes 1832 pairs to 206 experts (102 with ≤4 tokens, t16 tiles 45% full, gate+up 1.24 TFLOPS), while the same prompt as text routes them to 96 experts (192 tiles, 1.68 TFLOPS). Image prompt 229 tokens: 601 → 542 ms (mlx-lm bf16 684 ms); text prefill 512 in uji: Qwen3.6 MoE 719 → 773, Qwen4 507 → 524 tok/s. t32 (large chunks) is unchanged. `BIHABA_PF_LAYERS=1` prints per-sub-layer GPU time for prefill without skipping any kernel (MoE routing stays real); the Qwen4 microbench prints the routing spread.
- Long-context vision check: `acuan_vision_q4.py --panjang N` puts the image first, then about N tokens of coded notes, then a question about the image, so the QSA indexer (above 2048 tokens) must select the image blocks using MRoPE positions. `cek_vision_gen.py --ref <dir>` compares against that reference, raises `--max-seq` when needed and passes extra engine options (e.g. `--prefill-chunk 2048`).
- The Long Bench now warms up with the full L-token prompt, matching `mlx_lm.benchmark` (a warmup run, then averaged trials). The old 256-token warmup never touched the QSA path or far KV pages, so 8k prefill swung between 355 and 565 tok/s from run to run, while a second prefill was steady at 592.
- Qwen4 vs mlx-lm PR #2141 at 8k (3 interleaved rounds): decode 61.9 vs 38.0 tok/s (+62.7%), prefill 581 vs 520 tok/s (+11.8%).
- Testing tools: `--ids-gen FILE [N] [TOP5]` and `scripts/cek_qwen4.py` (mlx-lm oracle and comparison).
- Correctness is measured against MLX in float32 (`cek_qwen4.py --f32`, `cek_qwen4_lapis.py` per layer), because mlx-lm in bf16 already drifts from float32 after about 8 tokens. bihaba's hidden-state error is never above mlx-lm's at any of the 80 measured points, and is 2–7× lower through layer 16. Greedy 64 tokens vs float32: bihaba 27–35 identical, mlx-lm bf16 8. The router writes f32 logits (with half logits, near-tied experts swapped).
- Speed vs mlx-lm PR #2141 (512-token prompt, interleaved rounds): decode 73.0 vs 41.4 tok/s (+76%), prefill 500 vs 460 tok/s (+9%). Load 1.6 s after `scripts/align_safetensors.py` (6 of 7 shards of the mlx-community checkpoint were misaligned, which forced 18 GB of copies).
- Speed work: n-gram tables are kept out of GPU residency (Metal buffers per segment), fused act+up+mix for decode, the BF16 router uses an MMA GEMM in prefill, and the down-proj is split-K per stream in prefill. Profiling switches: `BIHABA_Q4_MB`, `BIHABA_Q4_SKIP`, `BIHABA_Q4_FUSE`, `BIHABA_Q4_SPLITK`.
- Prefill diagnosis at M=512: the down-proj with N=260 (256 low-rank + 4 inject rows) wasted a whole 64-row GEMM tile (802 µs vs 544 µs at N=256). The inject rows now run in a separate kernel, concurrent with the 4 split-K GEMMs. Dense BF16 weights would gain only 13–18% for about 700 MB of RAM, so they were not adopted; the 4-bit up GEMM already reaches 4.1 TFLOPS (reference 4.6).
- Prefill compared with Qwen3.6-35B-A3B on the same architecture: `uji_semua` runs the Qwen3.6 class with `--top-k 4`, so 719 vs 494 tok/s is not a like-for-like comparison. At top-8 with the same prompt, Qwen4 is about 12% slower, which matches the 11.6% extra FLOPs of the hyper-connections. The remaining prefill headroom is in the MoE expert kernels, shared by both models.

### Speech-to-text, first stage: Qwen3-ASR in the transformer engine
- Audio encoder (AuT) in Metal: log-mel features on the CPU through Accelerate, a convolution stem built from im2col and the existing GEMM, windowed attention over 104 tokens, and 24 encoder layers. It matches a NumPy reference written from the specification with cosine 1.000000.
- Audio embeddings are injected into the Qwen3 decoder during prefill, and greedy decode is pipelined.
- The transformer engine can now load plain BF16 weights zero-copy (`dmv_bf16` for decode, `dmm_bf16` for prefill). That lets it run the official Qwen3-ASR checkpoint. The mlx-community 8-bit checkpoint loops on long Indonesian audio (41% WER), so BF16 is the quality reference.
- Against mlx-audio 0.6.9 with the same BF16 weights, the transcripts are identical on all four test clips:

| Clip | bihaba | mlx-audio | WER |
|---|---|---|---|
| Indonesian, 28 s | 16.3× real time | 15.9× | 0% |
| English, 21 s | 16.9× | 17.0× | 0% |
| Indonesian, 392 s | 14.4× | 12.9× | 1.8% |
| English, 307 s | 17.0× | 15.5× | 0.4% |

- Testing tools: `--audio-enc-test`, `--asr-test`, `scripts/banding_asr.py`, `scripts/cek_asr_encoder.py`, `scripts/cek_asr_e2e.py`. There is no server endpoint yet.

## v1.8.4
bihaba now leads mlx-lm in every cell measured: 5 models × decode and prefill × 512-token and 8k-token prompts, with min–max ranges that do not overlap. It also leads mlx-vlm on image conversations, on the encoder, time to first token and decode. All 5 text classes and the vision row pass `scripts/uji_semua.py` with answers identical to the baseline.

| Model | 512 tok: decode / prefill vs mlx-lm | 8k tok: decode / prefill vs mlx-lm |
|---|---|---|
| MNN-Pocket-0.3B | +85.3% / +19.4% | +16.9% / +4.9% (prefill was −3.8%) |
| Bihaba-AI-1.7B | +22.2% / +13.4% | +7.4% (was +0.2%) / +3.3% |
| Qwythos-9B | +4.0% / +8.3% | +2.1% (was +0.6%) / +3.7% (was +1.0%) |
| Qwen3.8-27B | +3.2% / +10.0% | +1.8% / +4.7% |
| 35B-A3B MoE | +36.7% / +2.0% | +33.3% / +1.9% |

### Flash prefill for every chunk, and a wider tile for head dim 64 (transformer engine)
Flash prefill attention used to start only at 2048 tokens of context, so shorter prompts used the slow scalar kernel. It now covers every prefill chunk above 8 tokens. On the 0.3B, a 512-token prompt went from 5365 to 7042 tok/s, with attention down from 28.9 to 6.4 ms; the 1.7B went from 1386 to 1489 tok/s. For head dim 64 a new tile gives each simdgroup 8 queries over the full head dimension, 64 queries per threadgroup, and skips fully masked causal blocks. That took the 0.3B at 8k from 4533 to 4950 tok/s. Head dim 128 keeps the old tile, because the new one was 12% slower there. Prefill check: 32/32 identical. `BIHABA_PF_W=0` restores the old tile.

### 2048-token prefill chunks for the 9B
Dense Qwen3.5 models with hidden size ≤ 4096 now prefill in 2048-token chunks, as MoE and the transformer engine already did: 9B at 8k 300 → 308 tok/s. The 27B stays at 512, because a 2048 chunk would hold one command buffer for about 22 s.

### Cheaper speculative verification (dense 4-bit)
Verifying a 1-token draft (2 rows) used to cost 1.93× a normal decode step on the 9B model, because 2–3 rows went through an old multi-row kernel that reloaded the input for every weight row. New 2–3-row kernels read each weight once and keep the input rows in registers. The arithmetic per row matches the 1-row decode kernel, so verification is bit-identical to plain decode.

| 9B, 2 rows | Before | Now |
|---|---|---|
| LM head | 3.99 ms | 2.71 ms |
| Dense FFN | 18.8 ms | 13.9 ms |
| Whole step (n2) | 33.6 ms (1.93×) | 27.2 ms (1.55×) |

The 3-row cost is now measured instead of interpolated. MoE keeps the old path. `BIHABA_W16M=0` restores it for dense models.

### Pipelined greedy decode (transformer engine)
For Qwen3/Llama models, greedy decode now submits step N+1 before step N finishes. The next step reads the previous token straight from GPU memory, so the GPU no longer idles while the CPU reads the token and encodes the next step. Output is identical (128/128 tokens): 0.3B 417 → 510 tok/s (+22%), 1.7B 154 → 164 tok/s (+6.6%). It applies only to greedy decoding without repetition penalty. `BIHABA_PIPE=0` disables it. Qwen3.5 models keep the old loop, because their recurrent DeltaNet state cannot be rolled back after the extra step.

### Faster greedy token selection (both engines)
The final argmax scanned the whole vocabulary (248K entries on Qwen3.5) with a single threadgroup, i.e. one GPU core. It now runs in two stages across about 60 threadgroups, with the same tie-breaking, so the chosen token is identical. Decode: 9B 57.4 → 58.5 tok/s, 0.3B 403 → 419, 1.7B 150 → 153, MoE 107 → 110. `BIHABA_ARGMAX2=0` restores the old kernel.

### Faster top-64 sampling (both engines)
The top-64 selection used for temperature sampling had the same single-threadgroup scan. It now also runs in two stages and replays the same top-8 insertion rule, so the result is identical, ties and the CPU-fallback flag included. Seeded sampling on the 9B: 55.96 → 56.67 tok/s, identical 128/128 tokens. `BIHABA_TOPK2=0` restores the old kernel.

### Cautious first speculation attempt
A draft order with no evidence in the current process is first tried with at most 2 draft tokens instead of 7, so a wrong first guess costs about 10–13 ms instead of 37 ms (`BIHABA_SPEC_EXPLORE_K`). Image-conversation decode through the server now ties mlx-vlm: 448² 56 / 56 tok/s (was 55 / 56–57), 1024×768 55 / 55.

## v1.8.3
All 5 text classes and the vision row pass `scripts/uji_semua.py` with answers identical to the baseline, and the vision encoder output stays bit-identical (cosine vs mlx-vlm 0.999937).

### The vision encoder overtakes mlx-vlm
`scripts/bench_mlx_vit.py` (new) times MLX on the exact ViT shapes. It showed MLX's fp16 GEMM about 40% faster than ours. At 3072 patches MLX ran at 6.2–6.4 TFLOPS against our 4.2–4.5; at 784 patches it ran at 4.1–4.6 against our 2.6–2.8. Our attention was equal or better.

`vis_gemm_k16` takes the same approach as MLX's GEMM ("steel"):
- 64×64 tiles with a K step of 16;
- 6 KB of threadgroup memory instead of 15–18 KB, so many threadgroups fit on a core and occupancy, rather than prefetching alone, hides memory latency;
- register prefetch and a register epilogue;
- the same per-element accumulation order, so the output is bit-identical.

| Image | Vision encoder, v1.8.2 | Vision encoder, v1.8.3 | mlx-vlm |
|---|---|---|---|
| 448² | 202 ms | **180 ms** | 191 ms |
| 1024×768 | 812 ms | **751 ms** | 811 ms |

`scripts/banding_vision.py`, 3 rounds, medians:

| Image | Time to first token, bihaba / mlx-vlm |
|---|---|
| 448² | **939 / 1323 ms (−29%)** |
| 1024×768 | **3346 / 3728 ms (−10%)** |

`BIHABA_VIS_GK16=0` restores the previous 128-token tiles.

### Steadier benchmarks
- **Live Decode Bench is the best of 3 repetitions** in one process, in both engines. A 128-token decode on the 0.3B model lasts about 0.31 s, and a single run varied by ±5%, the size of the test threshold. Two identical binaries (v1.8.2 and the dev build) measured 381–412 and 374–414 tok/s. The threshold stays at 5%; only the measurement was made steadier.

### Tried and dropped
- Choosing 64-token GEMM tiles for narrow GEMMs on small images made no difference beyond noise.

### Still behind
- **Decode in an image conversation:** 54 vs 55–57 tok/s. It is measured through the daemon, whereas text decode is measured by the engine benchmark, where bihaba leads.
- **1.7B decode at 8k context:** a tie (+0.2%).

## v1.8.2
**Long context now leads or ties mlx-lm on all 8 cells.** `banding_mlx.py --prompt 8192` is new; it prefills an 8192-token prompt, then decodes 128 tokens after it. All earlier comparisons used a 512-token prompt and hid a different picture at 8k.

| Model | Prefill 8k at the start | Prefill 8k in v1.8.2 | Decode @8k at the start | Decode @8k in v1.8.2 |
|---|---|---|---|---|
| 1.7B | 367 vs 1110 (−67%) | **1151 vs 1111 (+3.6%)** | 97.4 vs 100.5 (−3.1%) | 100.4 vs 100.2 (tie) |
| 9B | 280 vs 297 (−5.8%) | **300 vs 297 (+1.0%)** | 52.9 vs 53.3 (−0.7%) | **53.5 vs 53.2 (+0.6%)** |
| 35B-A3B MoE | 461 vs 602 (−23%) | **614 vs 602 (+2.0%)** | 64.7 vs 64.8 (tie) | **84.1 vs 64.7 (+30.1%)** |
| 27B | 82 vs 84 (−2.3%) | **88 vs 84 (+4.7%)** | 17.5 vs 17.5 (tie) | **17.8 vs 17.6 (+1.3%)** |

All 5 text classes and the vision row pass `scripts/uji_semua.py` with answers identical to the baseline. Every change below is either bit-identical or went through policy B: an automatic logit check plus a manual long-chat review.

### Prefill
- **Flash prefill in the transformer engine.** `tr_attn_pf_flash` (head dims 64/128/256) is a port of the qwen35 kernel. It is on from 2048 tokens of context. At 8k on 1.7B, prefill goes from 22.3 s to 7.3 s, with the same top-1 and max |Δlogit| 0.016.
- **2048-token prefill chunks.** `MAX_P` goes from 512 to 2048 in both engines, matching mlx-lm's `prefill_step_size`. MoE: with 512-token chunks each expert got about 16 tokens per chunk (8k: chunk 512/1024/2048 = 471/511/542 tok/s). Transformer 1.7B @8k: chunk 128/256/512 = 940/982/1065 tok/s. Dense qwen35 stays at 512: 9B is flat, and a 2048-token 27B chunk would be about 22 s in one command buffer.
- **Head-dim-256 attention tile.** `attn_pf_flash256_w` covers 32 query positions × 4 quarters of the head dimension, with 16-key blocks and 512 threads. That is 16.4 KB of threadgroup memory and 32 FLOP/byte, up from 16 for the previous 16-query tile. Register prefetch is included and bit-identical. At 8k: MoE prefill 15.1 → 14.3 s, 9B 289 → 297 tok/s.
- **Flash prefill for MoE.** It is on from 2048 tokens. In a long-chat review against the old kernel, the answers were of equal quality, with prefill 7–13% faster.
- **32-token MoE expert tiles.** `moe_swiglu_t32`/`moe_down_t32` are bit-identical to the 16-token tiles and dequantize each expert's weights half as often. They are picked automatically when a chunk averages at least 32 tokens per expert (8k: +5.2%). Short prompts keep the 16-token tiles, which are 4% faster there.

### Decode at long context
- **GQA-shared split decode.** `attn_split_g` lets one threadgroup serve 2–4 query heads that share a K/V head, so each K/V row is read once. It is bit-identical, 1.7B gets +5.2% at 8k, and 9B gets +1.4%.
- **Split decode for MoE.** It was disabled since v1.7.6 because routing amplifies small differences. In a long-chat review of 3 questions on a 5k-token document, the answers were of equal quality, and decode went from 78 to 95 tok/s. At 8k it is +30% vs mlx-lm.

### Tests and tooling
- **`uji_semua.py` is robust to bimodal GPU timing.** The same 16 speculative steps take 892 or 930 ms depending on the process. The test now saves its baseline as the best of 2 processes and re-measures up to 2× before failing. The 5% threshold is unchanged.
- **CI on `macos-15`.** `.github/workflows/ci.yml` builds both engines, compiles all shaders with `scripts/cek_shader.m`, and runs the offline tests plus the Metal lint. It compiles through the runtime Metal API, the same way the engine does; since Xcode 26, `xcrun metal` needs a separate toolchain download.
- **New A/B benchmarks** (`BIHABA_BENCH_LONG`):
  - `BIHABA_BENCH_LONG=L` runs the Long Bench, with three A/B checks: `BIHABA_PF_AB`, `BIHABA_SPLIT_G_AB` and `BIHABA_MOE_T32_AB`.
  - Prefill attribution per kernel group: `BIHABA_BENCH_PFCTX` (attribute after a C-token history) and `BIHABA_BENCH_PFSEG` (length of the attributed segment).
- **Long-chat review scripts:** `scripts/cek_pf_moe.py [--uji split]` and `scripts/cek_sesi.py`.

### Tried and dropped
These were all slower or not bit-identical, and the details are in the engineering notes:
- split-K for short prefill tails;
- 16-query prefill rows;
- smaller split-decode blocks (128: −5%, 64: −14%);
- multi-token ILP in split decode, which was not bit-identical and gave no gain.

## v1.8.1
All 5 text classes and the vision row pass `scripts/uji_semua.py` with answers identical to the v1.8.0 baseline. The test prompts stay below the 2048-token threshold, so the new attention path is covered by its own A/B check and a manual long-chat check.

### Long-context prefill: causal flash attention
Profiling prefill after a long history showed attention, not the matmuls, was the bottleneck. On 9B, the share taken by attention when prefilling 512 more tokens grew with the history:

| History | Attention share |
|---|---|
| 2048 tokens | 16% |
| 4096 tokens | 28% |
| 8192 tokens | 45% (1.3 s at only 0.43 TFLOPS) |

The old kernel computed each prompt token on its own with scalar dot products.

- **`attn_pf_flash256`** is a causal flash kernel for head dim 256.
  - Each threadgroup handles 32 query positions × 1 head, with 8 simdgroups: 4 query groups × 2 halves of the head dimension. This keeps register use low enough; a 16-row vision variant had been slower because of register pressure.
  - Partial scores of the two halves are exchanged through threadgroup memory. Online softmax runs on the fragment registers. Key blocks above the tile's last position are skipped.
  - K/V are prefetched into registers. This is bit-identical and saves 1.4% at 8k.
- **Default:** on for dense models once position + chunk ≥ 2048 (`BIHABA_PF_FLASH_MIN`). `BIHABA_PF_FLASH=0/1` forces it off or on.
- **MoE stays on the old kernel.** The logit difference was 0.6–0.7 (vs ≤ 0.016 on dense) because small attention differences shift top-8 expert routing. It needs its own long-chat review before it is enabled.

  Results with `BIHABA_BENCH_PREFILL=1 BIHABA_BENCH_PFCTX=…` (prefill 512 more tokens after the history; tail = 64 more tokens):

  | Model | 2048 history | 4096 history | 8192 history | Tail of 64 after 8192 | Max \|Δlogit\| |
  |---|---|---|---|---|---|
  | 9B | +10% | +20% | **+41%** (2917 → 2048 ms) | 372 → 288 ms | 0.016, same top-1 |
  | 27B | – | +18% | +12% | 1094 → 1050 ms | 0.008, same top-1 |

- **Tried and dropped:** split-K for short tails gave only −4% on a 64-token tail. The tail is dominated by the 64-token matmuls, not attention.

### Multi-conversation session cache
- **The engine stores the end-of-turn state.** A request with `snap_end` stores the state after the answer in the existing checkpoint LRU, after the `done` line is sent, so the client does not wait. Older end-of-turn snapshots of the same conversation are dropped, while per-message checkpoints stay for edits and regenerations. There are no snapshots for images or cancelled requests.
- **The server remembers 8 conversations instead of 1** (exact token ids, keyed by messages plus image identity).
- **Correctness does not depend on the cache.** The engine matches token ids, and an evicted snapshot just means a normal prefill.
- **`scripts/cek_sesi.py`** (9B, 3824-token conversation):

  | Step | Reused | Prefill |
  |---|---|---|
  | A1, first turn, no cache | – | 14.8 s |
  | A1 → A2, live state | 3834 tokens | 250 ms |
  | A1 → B1 → A2, from snapshot | 3834 tokens | **236 ms**, answer identical |
  | B2, from snapshot | – | 197 ms |

### Tools
`BIHABA_BENCH_PFCTX` (prefill attribution after a history of C tokens, plus an A/B logit check of the attention kernels) and `scripts/cek_sesi.py`.

## v1.8.0
All 5 text classes pass `scripts/uji_semua.py` with answers identical to the v1.7.5 baseline, plus the new vision row.

### Image input (Qwen3.5 vision)
The Qwen3-VL vision encoder runs natively: 27 ViT blocks (hidden 1152, 16 heads × 72), a learned 48×48 position embedding (bilinearly interpolated), 2D RoPE, and a 2×2 patch merger into the decoder width. Images are decoded with ImageIO/CoreGraphics, with no Python image libraries.
- **Preprocessing** follows mlx-vlm: smart resize to multiples of 32, normalization, 2×2 merge-block patch order and temporal duplication. Pixel values match mlx-vlm.
- **Decoder:** image embeddings are injected into the token stream, with interleaved multimodal RoPE (sections [11, 11, 10]). Text-only prompts are unchanged and bit-identical.
- **API and Web Console:** OpenAI `image_url` parts with base64 data URLs. Remote URLs are rejected, so the server never downloads anything. Images are cached by content hash, so the same image is never encoded twice. The Web Console has an attach button, paste and drag-and-drop, with images downscaled in the browser to ≤1024 px. `/v1/models` reports `vision`.
- **Follow-up turns** in an image conversation reuse the GPU state when every image is identical and in the same position. One reported case went from 9.3 s TTFT per turn to a normal tail prefill (test: 346 of 367 tokens reused, 1017 → 156 ms).
- **Encoder kernels:**
  - `vis_gemm128`: 128 tokens × 64 features per threadgroup, 8 simdgroups, register prefetch of the next K tile, and an epilogue written straight from registers.
  - `vis_flash_r`: fused non-causal attention with online softmax done on the fragment registers. There is no N×N score matrix; the old path needed 37 MB at 3072 patches and tens of GB at the maximum image size.
  - Encoder speedup at 1024×768: 2988 → 812 ms.

  Measured with `scripts/banding_vision.py` (Qwythos-9B, 3 rounds, medians):

  | Image | TTFT bihaba / mlx-vlm | Vision encoder bihaba / mlx-vlm | Decode |
  |---|---|---|---|
  | 448×448 (784 patches) | **950** / 1325 ms (−28%) | 202 / **189** ms | 55 / 57 tok/s |
  | 1024×768 (3072 patches) | **3404** / 3756 ms (−9.4%) | 812 / **795** ms | 54 / 55 tok/s |

- **Correctness:**
  - 9B image embedding vs mlx-vlm: cosine 0.99994, L2 error 1.1%.
  - 27B: cosine 0.99999; MoE: cosine 0.9998. Both were measured on the first encoder path; on 9B the fast path moved the cosine by only 0.000003.
  - The greedy text agrees with mlx-vlm for the first 164 characters, then splits at a near-tied token ("deep blue" vs "dark blue"). Both are FP16-vs-BF16 implementations about 1.1% apart, so exact text match is not a stable test.
- **The vision row in `uji_semua.py`** therefore checks two things: (1) encoder output against mlx-vlm, cosine ≥ 0.9999; (2) greedy tokens identical to bihaba's own reviewed baseline (`--simpan-acuan --hanya vision`).
- **Tried and dropped** (slower, kept in the engineering notes): 16 query rows per simdgroup in attention (464 vs 213 ms), a 128×128 GEMM tile with 16 simdgroups (861 vs 815 ms), and a 64-key attention block (258 vs 213 ms).

### Other changes
- **Split attention for dense decode from 2048 tokens of context:**

  | Model | 4k | 8k |
  |---|---|---|
  | 9B | 50.4 → 54.5 (+8%) | 46.5 → 52.1 (+12%) |
  | 27B | 17.5 → 18.5 (+5%) | 16.4 → 17.9 (+9%) |

  Split attention is not bit-identical (the softmax summation order differs): 64/64 tokens were identical in the sweep, with max |Δlogit| ≤ 0.39. It is off for MoE, where small attention differences changed top-8 routing. Disable with `BIHABA_ATTN_SPLIT=0`.
- **Installer fix:** the `bihaba-serve` wrapper pointed `BIHABA_SHADER_DIR` at a stale shader copy while the engine binary came from `build/`. After a kernel was added, the engine failed with "Function … was not found". Shaders now always come from the engine binary's own folder.
- `scripts/banding_vision.py` (vision head-to-head), `scripts/cek_vision*.py` and `scripts/acuan_vision.py` (mlx-vlm reference).
- `BIHABA_VIS_PROF=1` prints the encoder's GPU time per operation with effective TFLOPS. `BIHABA_VIS_FAST=0`, `BIHABA_VIS_FREG=0`, `BIHABA_VIS_GPF=0` and `BIHABA_VIS_G128=0` select older kernels for A/B testing.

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
