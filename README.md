<div align="center">

# bihaba-serve

**Zero-dependency native Apple Metal LLM inference engine and OpenAI-compatible server for Apple Silicon.**

*Direct `.safetensors` `mmap()` · 256-expert MoE · voice assistant under 0.3 s · guaranteed-valid JSON and streaming tool calls*

<p>
  <a href="https://github.com/boybarley/bihaba-serve/releases"><img src="https://img.shields.io/github/v/tag/boybarley/bihaba-serve?label=version&color=111111&style=flat-square" alt="Version"></a>
  <img src="https://img.shields.io/badge/platform-Apple_Silicon_(Metal)-111111?style=flat-square&logo=apple" alt="Apple Silicon">
  <a href="https://huggingface.co/Bihaba"><img src="https://img.shields.io/badge/models-Hugging_Face-111111?style=flat-square" alt="Hugging Face"></a>
  <a href="https://huggingface.co/kisi-community"><img src="https://img.shields.io/badge/KISI_models-kisi--community-111111?style=flat-square" alt="KISI models on Hugging Face"></a>
  <a href="https://bihaba.id/"><img src="https://img.shields.io/badge/ecosystem-bihaba.id-111111?style=flat-square" alt="bihaba.id"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache_2.0-111111?style=flat-square" alt="License"></a>
  <a href="https://doi.org/10.5281/zenodo.25661442"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25661442-111111?style=flat-square" alt="DOI 10.5281/zenodo.25661442"></a>
</p>

</div>

---

**bihaba-serve** is an inference runtime written in Objective-C++ and Apple Metal (the custom **Bihaba-Metal** compute runtime), created by **Boy Barley** from **[Bihaba — Team Pasai Aceh](https://bihaba.id/)**. Bihaba models are published on [Hugging Face](https://huggingface.co/Bihaba).

It runs quantized **Qwen4 MoE, Qwen3.5 dense and 256-expert MoE (with image input), Qwen3, Qwen2.5 and Llama** models, plus **Qwen3-ASR speech-to-text** (file and live), straight from standard `.safetensors` folders through zero-copy `mmap()`. There is no format conversion, no extra disk copy, and no PyTorch, MLX runtime, FastAPI or Conda: the server is Python's standard library plus `tokenizers`.

**At a glance** (Apple M1 Max, 64 GB; every number is measured, and the method is linked):
- **Faster than mlx-lm in all 10 head-to-head cells:** decode +36.7% on a 35B-A3B MoE and +85% on a 0.3B model ([benchmarks](#benchmarks-apple-m1-max-64-gb)).
- **Voice assistant:** the first audio arrives 290 ms after the spoken question ends, on a 9B model.
- **Structured output:** `json_object` answers are 5/5 valid at 94–99% of normal decode speed, and tool calls follow the OpenAI API, including streaming.
- **Regression gate:** every build must reproduce the saved answers exactly across 6 model classes, vision and voice before it ships.

**Contents:** [Key features](#key-features) · [Quick start](#quick-start) · [API endpoints](#api-endpoints) · [Usage](#usage) · [Supported models](#supported-models) · [Benchmarks](#benchmarks-apple-m1-max-64-gb) · [Architecture](#architecture) · [FAQ](#faq) · [Release history](#release-history)

## Key features

- **Hand-tuned Metal kernels.** Hardware MMA (`simdgroup_half8x8`) GEMM for prefill with 64-token tiles (about 4.7 TFLOPS on M1 Max), 16-byte wide-read 4-bit decode matvec (about 320 GB/s on M1 Max), fused SwiGLU and projection kernels, register-only 32-lane SIMD top-k routing, grouped MoE expert kernels, and native BF16/FP16 affine dequantization (2/3/4/6/8-bit).
- **Zero-copy `.safetensors` `mmap()`.** Point at any MLX-format model folder: no GGUF conversion and 0 GB extra disk. `bihaba-serve align` pads each header so the tensor data starts on a 64-byte boundary, for a cold start of about 270 ms. It is not an in-place edit: each shard is written as a copy next to the original, fsynced, then swapped in with an atomic rename. A program that already has the file mapped (mlx-lm, another engine) keeps the old complete file, and an interrupted run leaves the original untouched. Tensor bytes and the header JSON do not change. It needs free space for one shard; `--verify` compares SHA-256 of the data before and after, and `--check` only reports. HuggingFace cache symlinks are skipped, so the cache blobs keep matching their hashes.
- **Image input (Qwen3.5 vision).** The Qwen3-VL vision encoder runs natively in Metal, with no Python image stack. Images are decoded with ImageIO, and the encoder uses 128×64-token FP16 GEMM tiles and a fused attention kernel that does softmax in registers, so there is no N×N score matrix. Image embeddings and multimodal RoPE (MRoPE) go into the decoder. Follow-up turns in an image conversation reuse the GPU state instead of re-reading the whole history. Images are sent as OpenAI `image_url` data URLs, or attached in the Web Console (button, paste or drag-and-drop).
- **Long-context prefill.** Prompt attention uses a causal flash kernel with hardware MMA and softmax in registers. It is on by default for dense models once the context reaches 2048 tokens. With 8k tokens of history, prefilling 512 more tokens on 9B goes from 2.9 s to 2.0 s.
- **Multi-conversation session cache.** The server remembers the exact tokens of the last 8 conversations, and the engine keeps their GPU state as end-of-turn snapshots, within a 2 GB budget by default (`BIHABA_CKPT_MB`). Switching tabs, or two users taking turns, no longer re-prefills the history: a 3.8k-token conversation resumes with a 236 ms prefill instead of a full one (14.8 s from scratch).
- **Speculative decoding.** N-gram drafting with up to 7 draft tokens, verified by the model, so every emitted token is the model's greedy (or sampled) choice. For Qwen3.5, the FP32 DeltaNet state is read once, draft tokens are stepped in GPU registers, and only accepted tokens are committed. On the synthetic bench the output equals plain greedy (`=greedy 128/128`); on real text it can branch at near-ties (see the benchmark footnote).
- **Baked prefix state (`.tstate`).** Shared system prompts are snapshotted in GPU RAM, and can be baked to disk (`bihaba-serve bake`, `POST /v1/state/bake`). On the 35B-A3B MoE, multi-user TTFT drops from about 1.3 s to about 62 ms.
- **Exact sampling.** GPU top-64 with CPU fallback, plus `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `seed` and `stop`, all compatible with speculation.
- **Speech-to-text (Qwen3-ASR).** The audio encoder and decoder run in Metal. Files go through the OpenAI-compatible `/v1/audio/transcriptions` (any format macOS can read; long audio is cut at quiet points), and live audio through the WebSocket `/v1/audio/live`, with a final per pause and optional growing partial text. The Web Console has a 🎙 dictation button.
- **Guaranteed-valid JSON and function calling.**
  - `response_format: {"type": "json_object"}` is decoded under a JSON automaton in lockstep with the engine, so the answer is always a valid JSON object, on every model family, at 94–99% of normal decode speed. Without it, 0 of 5 answers from the large models were strictly valid.
  - `tools` / `tool_choice` follow the OpenAI API, including streaming `tool_calls`. Prompts are rendered by the model's own chat template, token-identical to Hugging Face `apply_chat_template`. With `required` or a named function, the call itself is constrained, so it always parses.
- **Voice assistant in under 0.3 s.** Speech-to-text, the chat model and native Metal text-to-speech (Supertonic 3, 48× real time) in one WebSocket. The first audio arrives 235 ms after the question ends on a 9B model, with barge-in.
- **Text-to-image on Metal.** Mage-Flow-Turbo (1024×1024 in 10.6 s) and Krea 2 Turbo (8 steps, about 2.5 minutes), behind a mandatory content filter and with an invisible watermark in every image. See [Text-to-image](#text-to-image).
- **DBagah draft model for Qwen3.8-27B.** An opt-in native DFlash 2 drafter: greedy decode 1.62× on average, 1.28× faster than mlx-dspark, with output identical to plain greedy. See [Draft model](#draft-model-dbagah).
- **Bihaba Modular skill cards.** LoRA cards on one shared base, switched per request with no reload. Fused Metal kernels keep the card overhead at 16% of decode, and best-of-k candidates decode as parallel branches (3.3× faster than one after another).
- **OpenAI-compatible server and Web Console.** `/v1/chat/completions` (SSE streaming), `/v1/audio/transcriptions`, `/v1/audio/live` and `/v1/audio/assistant` (WebSocket), `/v1/audio/speech` (with streaming), `/v1/models`, `/v1/state/bake`, `/health`, multi-model hot-swap, and a built-in Web UI with live telemetry.
- **Secure by default.** Binds `127.0.0.1`, Bearer `--api-key`, 16 MB request limit, CORS only with `--cors`, and HTTP baking confined to `--state-dir`.

## Quick start

**Requirements:** an Apple Silicon Mac (M1–M4), macOS 14+, Xcode Command Line Tools (`xcode-select --install`), and Python 3.9+. `./install.sh` installs the single Python dependency, `tokenizers`. Bihaba Modular packages also use `jinja2` (`pip3 install jinja2`) to render their own chat template; without it they fall back to ChatML and tools are unavailable.

```zsh
git clone https://github.com/boybarley/bihaba-serve.git
cd bihaba-serve
./install.sh
```

If `~/.local/bin` is not in your `PATH` yet:
```zsh
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.zshrc && source ~/.zshrc
```

Start the server with the Web Console, then open `http://127.0.0.1:8090/`:
```zsh
bihaba-serve align ~/models/Bihaba-bagus-pakai          # optional, once: zero-copy mmap (copy + atomic rename)
bihaba-serve serve --models-dir ~/models --model ~/models/Bihaba-bagus-pakai --port 8090
```

### Use it from the OpenAI SDK
Any OpenAI client works by pointing `base_url` at the server. The API key can be any string, unless the server was started with `--api-key`.
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8090/v1", api_key="local")
model = client.models.list().data[0].id

stream = client.chat.completions.create(
    model=model, stream=True,
    messages=[{"role": "user", "content": "Explain unified memory on Apple Silicon in two sentences."}],
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)

# Always a valid JSON object (constrained decoding)
r = client.chat.completions.create(
    model=model, response_format={"type": "json_object"},
    messages=[{"role": "user", "content": "Three Indonesian cities with their provinces, as JSON."}],
)
print(r.choices[0].message.content)
```

## API endpoints

All endpoints are served by one process (default `http://127.0.0.1:8090`). With `--api-key`, send `Authorization: Bearer <key>`.

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/chat/completions` | Chat (OpenAI-compatible). Supports SSE streaming, images, `n` (best-of-k), `response_format: json_object`, `tools` / `tool_choice`, and `cards` |
| `GET` | `/v1/models` | Available models and aliases, with `vision` flags |
| `POST` | `/v1/audio/transcriptions` | Speech-to-text from a file (OpenAI-compatible) |
| `POST` | `/v1/audio/speech` | Text-to-speech (WAV or PCM, optionally streamed) |
| `POST` | `/v1/images/generations` | Text-to-image (`--image-model`, OpenAI-compatible, base64 PNG). Every prompt passes a mandatory content filter |
| `GET` | `/v1/audio/voices` | Text-to-speech voices |
| `WS` | `/v1/audio/live` | Live speech-to-text with partials |
| `WS` | `/v1/audio/assistant` | Voice assistant: speech in, speech out, with barge-in |
| `GET` / `POST` | `/v1/cards`, `/v1/cards/load`, `/unload`, `/merge`, `/unmerge` | Bihaba Modular skill cards (changing them over the network needs the API key) |
| `DELETE` | `/v1/cards/{name}` | Unload a card |
| `POST` | `/v1/state/bake`, `/v1/state/clear` | Bake a system prompt into a GPU snapshot, or clear it |
| `GET` / `POST` | `/v1/services` | Chat, speech-to-text and text-to-speech slots: status, load and unload |
| `GET` | `/v1/metrics` | Latency p50/p95, TTFT, tok/s, recent requests |
| `GET` | `/health` | Status, active model and variant |
| `GET` | `/` | Web Console |

## Usage

| Task | Command |
|---|---|
| List compatible models | `bihaba-serve list ~/models` |
| Terminal chat | `bihaba-serve chat --model ~/models/Bihaba-bagus-pakai --temp 0.6` |
| Single-model server | `bihaba-serve serve --model ~/models/Bihaba-bagus-pakai --temp 0.6 --port 8090` |
| Bake a system prompt to disk | `bihaba-serve bake --model <dir> --system-file deploy/system_prompt.example.txt --out sys.tstate` |
| Serve with a baked prompt | `bihaba-serve serve --model <dir> --load-state sys.tstate --port 8090` |
| Benchmark and roofline | `bihaba-serve bench --model <dir> --profile --tokens 128` |

**Mixture-of-experts models: leave `--top-k` unset.** The model then uses the number of experts it was trained with (8 for Qwen3.5-35B-A3B). Fewer experts decode a little faster but answer clearly worse. Qwen3.5-35B-A3B 4-bit (`Bihaba-bagus-pakai`), 160 automatically graded questions (8 skills × 20, one seed, thinking off):

| `--top-k` | Correct | Word problems | Decode (`bench`, 128 tokens) |
|---|---|---|---|
| unset (8) | **104/160** | **17/20** | 102.9 tok/s |
| 6 | 94/160 | 3/20 | 101.1 tok/s |
| 4 | 70/160 | 6/20 | 118.1 tok/s |

**Exposing on the LAN.** Always use an API key, and allow HTTP baking into one folder only:
```zsh
bihaba-serve serve --model ~/models/Bihaba-bagus-pakai --host 0.0.0.0 \
  --api-key "$(openssl rand -hex 24)" --state-dir ~/.bihaba/states --cors '*'
```

**Web Console.** Served by the same server at `/`, so it needs no `--cors`. It offers:
- streaming chat with markdown, copyable code blocks and collapsible `<think>` reasoning;
- a model picker for hot-swap (needs `--models-dir`);
- live telemetry: tok/s, TTFT, prefill time, tokens per speculative step and reused prefix;
- sampling controls;
- a system prompt with a one-click **Bake to GPU** button;
- local chat history with edit, regenerate, and Markdown/JSON export and import;
- 🎙 dictation into the message box when the server has a speech-to-text model (`--asr-model`), and a 🗣 voice assistant when it also has text-to-speech (`--tts-model`);
- reading answers aloud when the server has text-to-speech: a 🔊 read button on every answer, a 🔊 auto switch that reads each new answer sentence by sentence while it is being written (no microphone needed), and a voice picker;
- a **Services** panel: each slot (chat, speech-to-text, text-to-speech) with its model, size, idle time and automatic unload time, a load/unload button for the optional slots, and a model picker when more than one is available (`--models-dir` models and `--asr-model`/`--tts-model` for speech-to-text; for text-to-speech also `system`, the voices built into macOS);
- a **🖥 server** mode that replaces the chat with a monitoring dashboard: status, uptime, requests per minute, requests in flight, errors, tokens in and out, chat TTFT p50/p95 and tok/s; a per-endpoint table (count, errors, p50/p95 duration, TTFT, tok/s); the last 50 requests; engine processes with their memory; and access details (URL, bind, API key, CORS, with a warning when the server is open to the network without a key) with ready-to-copy `curl` examples. It polls `GET /v1/metrics` every 3 s only while it is open;
- Indonesian by default, with an **ID / EN** switch in the header (remembered by the browser). All interface text lives in one dictionary in `web/index.html`, so another language is one more block.

When the server uses `--api-key`, enter the key in the Connection panel.

**Images over the API.** Send a base64 data URL in an OpenAI-style content part (the server never downloads remote URLs):
```zsh
IMG=$(base64 -i photo.jpg)
curl -s http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,'"$IMG"'"}},
    {"type": "text", "text": "Describe this image."}]}]}'
```
`/v1/models` reports `"vision": true` for models that accept images.

### Speech-to-text
Add a Qwen3-ASR model next to the chat model; it is loaded on the first transcription and kept apart from the chat engine:
```zsh
bihaba-serve serve --model ~/models/Bihaba-bagus-pakai --asr-model ~/models/Qwen3-ASR-1.7B --port 8090
bihaba-serve transcribe meeting.m4a --model ~/models/Qwen3-ASR-1.7B --language id     # without a server
```

**A file** (OpenAI-compatible; `language` is optional, e.g. `id` or `en`; `prompt` gives context or terms; `response_format` is `json`, `text` or `verbose_json`):
```zsh
curl -s http://127.0.0.1:8090/v1/audio/transcriptions -F file=@meeting.m4a -F language=id -F response_format=verbose_json
```
Any format macOS reads works (wav, mp3, m4a/aac, flac, caf, aiff). Audio longer than 40 s is cut at the quietest point before each 30 s mark, and the language found in the first segment is kept.

**Live, over WebSocket** `ws://127.0.0.1:8090/v1/audio/live` (with `--api-key`, add `?key=<key>`; browsers cannot set headers on a WebSocket):

| Direction | Message |
|---|---|
| client → server | optional first: `{"type":"start","language":"id","prompt":"…","strategy":"stream","silence_ms":500,"max_segment_s":12}` |
| client → server | binary frames: PCM 16-bit little-endian, mono, 16 kHz (100–200 ms each is a good size) |
| client → server | `{"type":"stop"}`: the rest is transcribed, then `end` |
| server → client | `{"type":"ready","model":…,"sample_rate":16000,"strategy":…}` |
| server → client | `{"type":"partial","segment":n,"text":…}`: only with `strategy: "stream"`, the open segment re-transcribed about once a second |
| server → client | `{"type":"final","segment":n,"text":…,"start":s,"end":s,"language":…}`: after each pause (`silence_ms`), or at `max_segment_s` |
| server → client | `{"type":"end","text":<all finals>}` or `{"type":"error","message":…}` |

The server finds the pauses itself, so every client behaves the same. A minimal browser client:
```js
const ws = new WebSocket("ws://127.0.0.1:8090/v1/audio/live"); ws.binaryType = "arraybuffer";
const mic = await navigator.mediaDevices.getUserMedia({ audio: true });
const ctx = new AudioContext({ sampleRate: 16000 }), proc = ctx.createScriptProcessor(4096, 1, 1);
ws.onopen = () => ws.send(JSON.stringify({ type: "start", language: "id", strategy: "stream" }));
ws.onmessage = (e) => { const m = JSON.parse(e.data); if (m.type === "final") console.log(m.text); };
proc.onaudioprocess = (e) => {
  const f = e.inputBuffer.getChannelData(0), pcm = new Int16Array(f.length);
  for (let i = 0; i < f.length; i++) pcm[i] = Math.max(-32768, Math.min(32767, f[i] * 32767));
  if (ws.readyState === 1) ws.send(pcm.buffer);
};
ctx.createMediaStreamSource(mic).connect(proc); proc.connect(ctx.destination);
// later: ws.send(JSON.stringify({ type: "stop" }))
```
`scripts/cek_asr_live.py <file.wav>` is a complete Python client that streams a file at microphone speed.

### Text-to-speech
```zsh
bihaba-serve serve --model <chat model> --asr-model ~/models/Qwen3-ASR-1.7B --tts-model system --port 8090
curl -s http://127.0.0.1:8090/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input":"Selamat pagi, ini suara dari Mac.","language":"id"}' -o pagi.wav
curl -s http://127.0.0.1:8090/v1/audio/voices                      # voices of the active adapter
bihaba-serve speak "Selamat pagi." --language id -o pagi.wav      # without a server
```
`--tts-model system` uses the voices built into macOS (Indonesian included). `--tts-model ~/models/supertonic-3` uses Supertonic 3 (31 languages, Indonesian included; weights under BigScience Open RAIL-M, downloaded by the user) on the native engine `bihaba-supertonic`: the flow matching and the vocoder run on Metal, the text encoder and duration predictor on the CPU through Accelerate, with no Python packages at run time. It matches the official SDK (same character ids, same duration, every module checked against ONNX) at 23× real time on an M1 Max. Convert the weights once with `~/tts-env/bin/python scripts/supertonic_konversi.py ~/models/supertonic-3`, which needs the `onnx` package. Without the converted weights, or with `BIHABA_TTS_BACKEND=onnx`, the official ONNX SDK runs in a separate Python env (`python3 -m venv ~/tts-env && ~/tts-env/bin/pip install supertonic`).

**Streaming speech.** Add `"stream": true` to `/v1/audio/speech` to receive audio as each sentence is synthesized (`response_format` `pcm` or `wav`; the sample rate is in `X-Bihaba-Sample-Rate`). `"stream_format": "sse"` sends OpenAI-style events: `speech.audio.delta` with base64 PCM16, then `speech.audio.done`.

### Voice assistant
`ws://127.0.0.1:8090/v1/audio/assistant` (needs `--asr-model` and `--tts-model`; `?key=` as for `/v1/audio/live`) turns a microphone stream into a spoken conversation. Speech is segmented and transcribed as in `/v1/audio/live`, each final goes to the chat model with the conversation so far, and the reply is cut into sentences while the model is still writing. Each sentence is synthesized and sent as soon as it is complete, so the first words are heard after the first sentence rather than after the whole answer. If the user starts speaking (300 ms or more) while a reply is playing, the reply stops: generation and synthesis are cancelled and the client is told to stop playback. Send `"barge_in": false` without echo cancellation. Messages:
- `start` (optional): `language`, `voice`, `system`, `model`, `max_tokens`, `speed`, `silence_ms`, `history`, `warm`.
- Binary microphone frames (PCM16, 16 kHz).
- `{"type":"text"}` for typed turns.
- `stop`.

The server answers with `final`/`partial` (transcript), `reply.start`, `reply.delta` (tokens), `audio` followed by a binary PCM16 frame for each piece of speech, and `reply.done` with timings or `reply.cancelled`.

When a session starts, its system prompt is prefilled into the engine snapshot while the user is still speaking (`"warm": false` turns this off). Measured with `scripts/cek_suara.py --banding 3` on the 9B, the first turn's first token drops from 522 to 160 ms and the first audio from 653 to 290 ms, with the same reply. The Web Console has a 🗣 assistant button, and `scripts/cek_asisten_suara.py <file.wav | --teks "…">` measures the delays.

**Metrics.** `GET /v1/metrics` (needs the API key when one is set) returns JSON:
- totals, requests in flight, requests per minute, and tokens in and out;
- per endpoint: count, errors, p50/p95 duration, TTFT p50/p95 and average tok/s;
- the most recent requests (status, duration, model, tokens, TTFT);
- engine processes with their resident memory, and the access settings.

Every `/v1/*` request is recorded once it finishes, apart from the UI's own polling (`/v1/metrics`, `/v1/services`, `/v1/models`, `/v1/audio/voices`). Recording costs a few microseconds and keeps only bounded buffers (the last 200 requests, the last 500 durations per endpoint).

**Queue and multiple users.** The chat engine serves one request at a time, so every chat, bake and state request passes through a queue in front of it (`gate.py`):
- **Priority.** Voice-assistant turns go first, then chat, then background work.
- **Fair between clients.** A client is identified by the OpenAI `user` field, or otherwise its IP; each assistant connection counts as its own client. Of each client only its oldest request competes, and the client that has waited longest since it was last served wins. A client that sends many requests at once cannot push others back, and one that sends them one after another cannot starve the rest.
- **Bounded, with clear refusals.** When `--queue-max` requests (default 16) are already waiting, or one client already has `--queue-per-client` requests (default 4) running or waiting, the answer is `429` with `Retry-After`, estimated from the average time a request holds the engine. A request that waits longer than `--queue-timeout` seconds (default 120) gets `503` with `Retry-After`. The error carries `code`: `queue_full`, `client_limit` or `queue_timeout`. `0` turns a limit off.
- **No wasted work.** A client that disconnects while waiting is dropped from the queue without touching the engine (recorded as status 499). An assistant turn interrupted by barge-in while waiting is dropped the same way.
- **Preemption between turns (qwen35 engine).** A waiting voice-assistant turn does not wait for a long chat answer to finish. The chat stops at the next token boundary, and the engine keeps its state in the checkpoint cache (SIGUSR2, the same path as `snap_end`). The voice turn runs, then the chat continues from that state with one token of prefill, ahead of other chats. The client sees one uninterrupted stream. With `--queue-slice N` (default 2 s, `0` turns it off), a chat also gives way after N seconds when another client's chat is waiting, so a second user does not wait for a long answer. A single user is never affected. Requests with `seed` (so their answers stay deterministic), images, audio or a repetition penalty are never interrupted. Without the snapshot (evicted, or `BIHABA_CKPT_MB=0`) the continuation is still correct, through a full prefill. `scripts/cek_sela.py` measures it on a running server. Measured on M1 Max with Bihaba MoE during a 400-token answer:
  - a voice turn waits 10 ms instead of about 3 s, with its first token after 101 ms and its first audio after 234 ms;
  - with the default slice, a second user's short chat finishes in 1.12 s instead of 2.95 s;
  - the long answer pauses about 110 ms per interruption.
- **Visible.** The assistant sends `reply.queued` with the position when it has to wait, and the Web Console shows "waiting for the engine". `/v1/metrics` has a `queue` section (waiting, running, limits, wait p50/p95, average hold, counts of served, refused, timed-out and cancelled requests), each recent request has `queue_ms`, `/health` has `queued`, and the 🖥 dashboard shows the queue and the refusals. `scripts/cek_antrean.py` checks a running server: answers under concurrent load identical to sequential ones (requests with `seed` start the speculative decoder from a fresh estimate, so their answers do not depend on what ran before), alternation between users, and `429` past the per-client limit.

**Fast after a pause.** The engines keep the model weights and KV caches wired for the GPU with a Metal residency set while the server is in use, and for `BIHABA_RESIDENCY_KEEP_S` seconds after the last request (default 600, `0` turns it off). Without it, macOS releases file-mapped weights about 2 s after the last GPU work, and the first request after 10 s of idle waited for them: a short prefill took about 470 ms instead of 83 ms. Under memory pressure the engines let go early, and an idle server gives the memory back. Needs macOS 15 or later.

**Slots and memory.** The chat model is always loaded; the speech-to-text model is loaded on first use and released after `--idle-unload-min` minutes idle (default 15; never while a live session is open). Before loading, the server checks the model sizes against `--mem-budget-gb` (default 75% of RAM). `GET /v1/services` shows each slot; `POST /v1/services` with `{"slot":"stt","action":"load"}` or `"unload"` controls it.

Measured on M1 Max with Qwen3-ASR-1.7B (BF16): files run at 16–23× real time with WER 0–0.6% on the test clips (`scripts/cek_asr_api.py`); live, a final arrives 0.6–0.7 s after a pause, and the joined finals have the same WER as the file path (`scripts/cek_asr_live.py`).

### Text-to-image
Start the server with an image model next to the chat model; it is loaded on the first image:
```zsh
bihaba-serve serve --model ~/models/Bihaba-bagus-pakai --image-model ~/models/Mage-Flow --port 8090
curl -s http://127.0.0.1:8090/v1/images/generations -H 'Content-Type: application/json' \
  -d '{"prompt":"Sabang harbour at sunrise, photo","size":"1024x1024","seed":42}' | jq -r '.data[0].b64_json' | base64 -d > sabang.png
```
`--image-model` takes a Mage-Flow-Turbo (4 steps) or Krea 2 Turbo (8 steps) folder. `n` (1–4), `seed` and `steps` are accepted; the answer is always `b64_json`. The Web Console has a 🎨 studio.

- **Content filter.** Every prompt is judged first by the model's own text encoder; this cannot be turned off. An error or an unclear verdict blocks the prompt, and a blocked prompt returns `400 content_policy_violation` without a reason.
- **Watermark.** Every image carries an invisible Gaussian-Shading watermark in its starting noise. The same seed gives the same image.
- **Memory.** Krea 2 needs about 26 GB. Next to a large chat model, the server releases it between prompts and pauses the chat engine while drawing; chat answers stay identical, but a chat sent during drawing waits 14–22 s.
- **Licenses.** Follow the license of the image model you use. Krea 2 is licensed under the Krea 2 Community License Agreement (https://krea.ai/krea-2-licensing), which requires content filtering, forbids removing the watermark or provenance, and has a revenue threshold for commercial use.

### Draft model (DBagah)
For Qwen3.8-27B dense, a native DFlash 2 drafter proposes up to 8 tokens and the model verifies them in one step, so every emitted token is still the model's own choice:
```zsh
hf download incoai/Qwen3.8-27B-DFlash2
bihaba-serve serve --model ~/models/qwen3.8-27b --draft incoai/Qwen3.8-27B-DFlash2 --port 8090
```
Greedy decode, 6 tasks × 200 tokens: 1.62× on average (chat 20.5, prose 19.7, arithmetic 34.3, summary 40.8, code 31.2, JSON 39.8 tok/s against 19.2 without), all identical to plain greedy, and 1.28× faster than mlx-dspark 0.21.4 at its fastest setting. Through the server at temperature 0.6 the gain is 1.10×, and chat and summaries were 2–4% slower, so `--draft` is off by default. It is not used for seeded requests, image prompts or MoE models. Drafter weights: [incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) (Apache-2.0); DFlash architecture by Z Lab (MIT).

### Structured output and function calling

**JSON.** `response_format: {"type": "json_object"}` always returns a valid JSON object. Every model family supports it, and it is checked by `scripts/cek_json.py`:
```zsh
curl -s localhost:8090/v1/chat/completions -d '{"messages":[{"role":"user","content":"Capital of Indonesia as JSON"}],
  "response_format":{"type":"json_object"}}'
```

**Tools.** Bihaba Modular packages render `tools` with their own chat template. Other models answer a `tools` request with HTTP 400.
```zsh
curl -s localhost:8090/v1/chat/completions -d '{"messages":[{"role":"user","content":"Weather in Jakarta?"}],
  "tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object",
  "properties":{"city":{"type":"string"}},"required":["city"]}}}],
  "tool_choice":{"type":"function","function":{"name":"get_weather"}}}'
```
- **`tool_choice`:**
  - `auto`: the model decides;
  - `none`: the tools are not shown to the model;
  - `required` or a named function: the call is constrained (the name comes from `tools`, the arguments are a JSON object, the closing matches the template), so it always parses.
- **The answer** carries OpenAI `message.tool_calls` with `finish_reason: "tool_calls"`. With `"stream": true`, text arrives as `content` deltas and each call as one `tool_calls` delta when it is complete.
- **Assistant messages** with `tool_calls` and `role: "tool"` messages are rendered exactly as Hugging Face `apply_chat_template` renders them; `scripts/cek_tools.py` compares the tokens.
- **Invalid model output is never guessed.** It comes back as raw text with `bihaba_tool_call_error`.
- **Not yet supported with tools:** `n > 1` and `json_object`.

### Bihaba Modular cards (LoRA)

A Bihaba Modular package (`<model>/base` + `<model>/cards`) is served as one model. At startup, every card in the bank whose `base_hash` matches the base is loaded. A card can be switched on per request with no reload:

```zsh
curl localhost:8090/v1/chat/completions -d '{"model":"Bihaba-Modular-1-0.3B-preview-modular+coding","messages":[...]}'
curl localhost:8090/v1/chat/completions -d '{"cards":{"coding":0.7},"messages":[...]}'   # alpha 0–4
```

| Route | Purpose |
|---|---|
| `GET /v1/cards` | Bank cards: rank, layers, loaded, merged, base match |
| `POST /v1/cards/load` `{"name","scale"?}` | Load a card from the bank (name only, never a path) |
| `DELETE /v1/cards/<name>` | Unload a card |
| `POST /v1/cards/merge` `{"name","alpha"}` | Build a separate merged variant `<model>+<card>@merged` (fastest decode; the base is never changed) |
| `POST /v1/cards/unmerge` | Drop the merged variant |

**Safety.**
- Cards load only from the bank folder, which is `--cards-dir` or `<model>/cards`. Paths that escape that folder are refused.
- Changing cards from the network requires `--api-key`.
- A card for a different base is refused.
- The session cache keys on the card set and alpha.
- When a card change fails, the old engine keeps serving.

**Best-of-k.** In the console, pick k (2–4) and press **⧉ answers**: k answers appear side by side, and you choose one to continue. The API equivalent is `"n": k`. On transformer models the candidates are decoded as parallel branches (best-of-4 is ±3.3× faster than sequential).

**SSD checkpoints (qwen35).** `serve --ckpt-dir ~/.bihaba/ckpt` keeps conversation checkpoints across restarts and model switches. On the 9B, a ±7.8k-token document sent again after a restart comes back in 5.6 s instead of 25 s, with an identical answer. The folder holds conversation tokens (0700). Size cap: `BIHABA_CKPT_DISK_MB`.

**Model defaults.** Modular packages get their own sampling defaults: `generation_config.json`, otherwise 0.8 / 0.8 / 20. Their answers also stop automatically when they start looping (the last 48 tokens contain ≤ 4 distinct tokens). Other models are unchanged.

**Console.** When the active model has a bank, the CARDS section appears in the right panel. It has per-card on/off with an α slider, load/unload/merge, **A/B** (the last message answered by the base and by the cards side by side, same seed) and the last tok/s per mode.

**Speed** (M1 Max, 0.36B base, decode): base 364 tok/s; one runtime card 302 tok/s (17.5% overhead with the fused kernels); merged variant 366 tok/s. Checks: `scripts/cek_kartu.py` (golden) and `scripts/cek_kartu_api.py` (API).

## Supported models

| Engine | Architectures | Example models | Quantization |
|---|---|---|---|
| `engines/qwen35/` | `qwen3_5`, `qwen3_5_moe` (DeltaNet + full attention `hd=256`, partial RoPE / YaRN); `qwen4_moe` (4-stream hyper-connections, n-gram PLE, QSA sparse-attention indexer) | Qwen3.5 0.8B, 9B, 27B, 35B-A3B MoE; Qwen3.6 / 3.8 MLX fine-tunes; Qwen4-35B-A3B | MLX affine `.safetensors`: 2/3/4/8-bit, `gs=32/64`, BF16/FP16 |
| `engines/transformer/` | `qwen2`, `qwen3`, `llama`, `mistral` | Qwen2.5 0.5B/1.5B, Qwen3 1.7B, Llama-3.2 1B, MNN-Pocket 0.3B | MLX affine `.safetensors`: 2/3/4/6/8-bit, `gs=32/64`, BF16/FP16 |
| `engines/inkling/` (preview) | `inkling2`, `inkling2_loop` (looped MoE + ViT) | Inkling 2 Mini | NVFP4 and MLX affine 4-bit |
| `engines/mage/` (text-to-image) | Mage-Flow-Turbo, Krea 2 Turbo (DiT + VAE) | `--image-model` folders | DiT and VAE in FP16 |

Vision: Qwen3.5 and Qwen4 models that ship a `vision_config` and vision tower weights (tested on Qwythos-9B, Qwen3.8-27B, the 35B-A3B MoE and Qwen4-35B-A3B). Single images are supported; video input and remote `http(s)` image URLs are not.

Speech-to-text: Qwen3-ASR (`qwen3_asr`) in the transformer engine, tested with the official BF16 `Qwen/Qwen3-ASR-1.7B` checkpoint (the mlx-community 8-bit one repeats itself on long Indonesian audio). It needs a `tokenizer.json`; the server prints the one-line command to create it if it is missing.

KISI model files (`.kisi4`): the `bihaba-kisi` engine (`engines/bihaba/`, a fork of the qwen35 engine that is checked to stay identical to it) runs Qwen3.5 dense and MoE-hybrid models and Qwen4 MoE from a single KISI file, zero-copy, at the same decode speed as the `.safetensors` folder. The file carries the weights, tokenizer, chat template, RoPE scaling, EOS list and a self-test, and while the model loads the engine checks the file's structure, metadata hash, root hash and signature in the background; `kisi_cek verify` also hashes every tensor against its SHA-256. The reader (`engines/kisi/`, `kisi_cek check|verify|dump`) implements KISI 4.3 Level 2 for minors 0–3 and passes conformance kit 4 (97 vectors) on Linux and macOS. The format itself (specification, reference reader, conformance kits and example models) is published separately at [boybarley/kisi-format](https://github.com/boybarley/kisi-format) (specification 4.3.4, [doi:10.5281/zenodo.25401295](https://doi.org/10.5281/zenodo.25401295)). `make kisi` builds the engine; the server lists every `.kisi4` in the models folder as its own model. Ready-made KISI models, including Qwen3.5-35B-A3B and Qwen4-35B-A3B, are shared at [huggingface.co/kisi-community](https://huggingface.co/kisi-community); [kisi-convert](https://github.com/boybarley/kisi-convert) makes your own.

Not supported yet: GGUF containers, native text-to-speech models (the macOS system voices work through `--tts-model system`).

## Benchmarks (Apple M1 Max, 64 GB)

### Head-to-head with mlx-lm 0.32.2
Measured with [`scripts/banding_mlx.py`](scripts/banding_mlx.py): both engines in the same session, alternating order, 3 rounds, 20 s cooldown. Each run uses a 512-token prompt and 128 decode tokens (`mlx_lm.benchmark -p 512 -g 128`). Values are medians in tok/s, with the min–max range.

| Model | Metric | bihaba v1.8.4 | mlx-lm 0.32.2 | Difference |
|---|---|---|---|---|
| **35B-A3B MoE** (native top-8) | Decode | **97.5** (97.4–97.6) | 71.3 (71.3–71.4) | **+36.7%** |
| | Prefill | **561** (561–561) | 550 (550–551) | **+2.0%** |
| **MNN-Pocket-0.3B** (4-bit) | Decode | **513** (507–515) | 277 (277–277) | **+85.3%** |
| | Prefill | **7034** (7020–7039) | 5890 (5870–5906) | **+19.4%** |
| **Bihaba-AI-1.7B** (6-bit) | Decode | **163.5** (161.5–163.9) | 133.8 (133.1–134.0) | **+22.2%** |
| | Prefill | **1489** (1489–1490) | 1313 (1308–1314) | **+13.4%** |
| **Qwen3.8-27B** (4-bit) | Decode | **19.2** (19.1–19.3) | 18.6 (18.4–18.6) | **+3.2%** |
| | Prefill | **91** (91–91) | 82.7 (82.5–82.8) | **+10.0%** |
| **Qwythos-9B** (4-bit, DeltaNet) | Decode | **58.3** (58.2–58.4) | 56.0 (56.0–56.1) | **+4.0%** |
| | Prefill | **316** (316–316) | 291.8 (291.6–292.0) | **+8.3%** |

bihaba leads all 10 cells, and in every one the ranges do not overlap. Both engines run on the GPU only (checked with `powermetrics`: GPU about 31–36 W, Neural Engine 0 mW during mlx-lm runs), so every difference is kernel work. The 0.3B prefill figure was measured before the head-dim-64 tile landed; the release build measures about 7170 tok/s in the test suite.

### Long context: 8k-token prompt vs mlx-lm 0.32.2
Measured with `scripts/banding_mlx.py --prompt 8192`. Each run prefills an 8192-token prompt from scratch, then decodes 128 tokens after it (`mlx_lm.benchmark -p 8192 -g 128`). The protocol is the same as above. Values are medians in tok/s, with the min–max range.

| Model | Metric | bihaba v1.8.4 | mlx-lm 0.32.2 | Difference |
|---|---|---|---|---|
| **35B-A3B MoE** (native top-8) | Decode @8k | **86.5** (86.5–86.6) | 64.9 (64.6–65.0) | **+33.3%** |
| | Prefill 8k | **614** (614–614) | 602 (602–602) | **+1.9%** |
| **MNN-Pocket-0.3B** (4-bit) | Decode @8k | **231.4** (229.7–232.7) | 198.0 (197.8–198.5) | **+16.9%** |
| | Prefill 8k | **4950** (4938–4965) | 4718 (4710–4722) | **+4.9%** |
| **Bihaba-AI-1.7B** (6-bit) | Decode @8k | **106.9** (106.8–107.0) | 99.5 (99.3–99.7) | **+7.4%** |
| | Prefill 8k | **1147** (1146–1147) | 1111 (1111–1111) | **+3.3%** |
| **Qwen3.8-27B** (4-bit) | Decode @8k | **17.9** (17.9–17.9) | 17.6 (17.6–17.6) | **+1.8%** |
| | Prefill 8k | **88** (88–88) | 84.1 (84.0–84.1) | **+4.7%** |
| **Qwythos-9B** (4-bit, DeltaNet) | Decode @8k | **54.6** (54.5–54.6) | 53.5 (53.4–53.7) | **+2.1%** |
| | Prefill 8k | **308** (308–308) | 297.1 (296.8–297.1) | **+3.7%** |

bihaba leads all 10 cells here too, with no overlapping ranges. At the start of v1.8.2 development this comparison was mostly a loss: prefill was behind on all four models then measured (1.7B by 67%, MoE by 23%) and decode was behind or tied.

### Qwen4-35B-A3B vs mlx-lm (PR #2141)
Qwen4 is a new architecture: 4-stream hyper-connections around every layer, per-layer n-gram embeddings (PLE), sigmoid-gated DeltaNet, and a QSA sparse-attention indexer that picks 512 key blocks per query once the context passes 2048 tokens. mlx-lm supports it through the experimental PR #2141, which is the reference here. Measured with `scripts/banding_mlx.py --mlx-python <env with the PR>` on the 1.8.5 development build, with the same protocol as above (3 rounds, alternating order, 20 s cooldown). Values are medians in tok/s, with the min–max range.

| Context | Metric | bihaba 1.8.5-dev | mlx-lm PR #2141 | Difference |
|---|---|---|---|---|
| 512 tokens | Decode | **73.7** (73.5–73.7) | 42.1 (42.1–42.2) | **+74.9%** |
| | Prefill | **529** (527–534) | 458 (455–460) | **+15.5%** |
| 8192 tokens | Decode @8k | **62.1** (61.9–62.1) | 38.0 (37.9–38.0) | **+63.6%** |
| | Prefill 8k | **587** (586–588) | 520 (520–520) | **+12.9%** |

Correctness is checked against mlx-lm in float32, not bf16: mlx-lm's own bf16 output drifts from float32 after about 8 tokens. Speculative decoding reaches 159–162 tok/s on the synthetic `bench` prompt; on everyday text it is about 1.0× (see the footnote below).

With an image (448×448 test image, 196 image tokens, 229-token prompt, warm runs; mlx-lm bf16 measured with `scripts/acuan_vision_q4.py --bench`, 3 trials):

| Metric | bihaba 1.8.5-dev | mlx-lm PR #2141 | Difference |
|---|---|---|---|
| Time to first token (encoder + prefill) | **≈724 ms** | ≈861 ms | **−16%** |
| Prompt prefill | **542 ms** | 684 ms | **−21%** |
| Vision encoder | 180–184 ms | **175–177 ms** | +3–5% (behind) |
| Decode | **67–71 tok/s** | 35.7 tok/s | **+88–99%** |

The vision encoder is the one figure where mlx-lm is still ahead, by a few milliseconds. The image path is checked end to end: encoder cosine similarity 0.99997 against mlx-lm float32, greedy output identical for 48/48 tokens, and with the image followed by about 3000 tokens of text (3259 tokens, so the QSA indexer has to select the image blocks through multimodal RoPE positions) 46/48 tokens equal mlx-lm float32's argmax. The two that differ are mlx-lm's own second choice, within 0.25 logit.

### Vision: head-to-head with mlx-vlm
Qwythos-9B with an image, measured with [`scripts/banding_vision.py`](scripts/banding_vision.py): the same image and question in both engines, on the v1.8.4 release build (one round; earlier rounds during development agree within 1 tok/s and a few ms).

| Image (patches) | Metric | bihaba v1.8.4 | mlx-vlm | Difference |
|---|---|---|---|---|
| 1024×768 (3072) | Time to first token | **3260 ms** | 3685 ms | **−11.5%** |
| | Vision encoder | **746 ms** | 794 ms | **−6.0%** |
| | Decode | **56 tok/s** | 55 tok/s | **+1.8%** |
| 448×448 (784) | Time to first token | **926 ms** | 1320 ms | **−29.8%** |
| | Vision encoder | **179 ms** | 191 ms | **−6.3%** |
| | Decode | **58 tok/s** | 56 tok/s | **+3.6%** |

bihaba now leads on all three: time to first token (encoder plus prompt prefill, which is what a user waits for), the vision encoder alone, and decode in an image conversation, which goes through the full server path. The encoder's image embedding matches mlx-vlm with cosine similarity 0.99994, and the test suite checks it on every build.

### Full test suite (`scripts/uji_semua.py`)
Every build is gated by this suite: greedy output, prefill correctness and chat answers must match the saved baseline, and no speed number may drop by more than 5%.

| Class | Model | Decode | Prefill (512 tok) | Speculative k=7¹ |
|---|---|---|---|---|
| Transformer, small | MNN-Pocket-0.3B (4-bit) | 516 | 7173 | 1283 |
| Transformer, medium | Bihaba-AI-1.7B (6-bit) | 163 | 1491 | 471 |
| Qwen3.5 dense | Qwythos-9B (4-bit) | 58 | 316 | 139 |
| Qwen3.5 MoE | 35B-A3B (4-bit, `--top-k 4`)² | 111 | 773 | 246 |
| Qwen3.5 dense, large | Qwen3.8-27B (4-bit) | 19 | 91 | 44 |
| Qwen4 MoE | Qwen4-35B-A3B (4-bit) | 74 | 526 | 162 |
| Vision | Qwythos-9B + test image | 58 | ViT 177 ms | – |

¹ `bench` uses a synthetic repeating prompt, the best case for n-gram drafting. On everyday single replies, measured with [`scripts/spek_nyata.py`](scripts/spek_nyata.py) (prose, chat, code, rewriting a given text, JSON extraction, a two-turn code revision; 256 tokens each), the gain is small: median 1.00× on Qwen4 and 1.02× on 9B, at most 1.09×. It helps most when the reply copies from the context (rewriting reaches 1.45 tokens per step on 9B). Every accepted token is the greedy choice of the verification step, but the verification kernels are not bit-identical to the decode kernels, so at near-ties the text can branch from plain greedy: 5 of 12 replies did, always to a token in the top 3, with logit gaps of 0.000–0.41 (two were exact ties).

² The suite keeps `--top-k 4` for this class so every build is compared with the same baseline. For answers, use the default ([Usage](#usage)).

Older measurements (cold start, baked-prefix TTFT, v1.0 → v1.5) are kept in the [CHANGELOG](CHANGELOG.md#historical-benchmarks-v11v15-era-apple-m1-max-64-gb).

## Testing every build

```zsh
python3 -m unittest discover -s tests          # offline tests: no GPU or model needed
python3 scripts/uji_semua.py --simpan-acuan    # once, on the version you trust
python3 scripts/uji_semua.py                   # every new build: one table, PASS/FAIL against the baseline
python3 scripts/banding_mlx.py                 # optional: alternating head-to-head with mlx-lm
python3 scripts/banding_vision.py <model>      # optional: vision head-to-head with mlx-vlm
```

The rules every contributor (human or AI) follows are in [`docs/CATATAN_TEKNIS.md`](docs/CATATAN_TEKNIS.md) §0. That file also records every experiment that did not win, so they are not retried.

## Architecture

```text
bihaba-serve/
├── engines/
│   ├── qwen35/          # Qwen3.5 dense / MoE engine (Objective-C++ + Metal)
│   └── transformer/     # Qwen2.5 / Qwen3 / Llama / Mistral engine
├── python/bihaba_serve/ # control plane: CLI, detector, templates, OpenAI API, Web Console
├── scripts/             # test suite (uji_semua.py), mlx-lm comparison, kernel microbenchmarks
├── tests/               # offline tests
├── docs/                # engineering notes (CATATAN_TEKNIS.md)
├── deploy/              # example system prompt
├── Makefile             # make qwen35 · make transformer · make all
├── install.sh
└── uninstall.sh         # never touches ~/models
```

The engines talk to the Python control plane through a single NDJSON stdin/stdout contract, so kernels can be optimized or rewritten without touching the API server or CLI.

## FAQ

**What is bihaba-serve?**
A local LLM inference engine and OpenAI-compatible server for Macs with Apple Silicon. The engines are written in Objective-C++ and Metal, and the HTTP/WebSocket server in Python. It serves chat, vision, speech-to-text, text-to-speech and a voice assistant from one process.

**Does it need PyTorch, MLX, llama.cpp or a cloud GPU?**
No. Models run on the Mac's own GPU through native Metal kernels. The server needs only Python's standard library plus `tokenizers`; `jinja2` is optional and is used by Bihaba Modular packages.

**Which Macs and model formats are supported?**
Apple Silicon (M1–M4) with macOS 14 or newer, and MLX-format `.safetensors` folders (2/3/4/6/8-bit affine, BF16/FP16). The model must fit in unified memory. GGUF is not supported.

**How fast is it compared to mlx-lm?**
In the head-to-head on an M1 Max, bihaba-serve leads all 10 cells. Decode is +36.7% on a 35B-A3B MoE and +85% on a 0.3B model, and prefill is +2% to +19%. The protocol and the script are described under [Benchmarks](#benchmarks-apple-m1-max-64-gb). Only measured comparisons are published; other runtimes have not been measured yet.

**Can I use my existing OpenAI client or tools?**
Yes. Set `base_url` to `http://127.0.0.1:8090/v1` (see [Use it from the OpenAI SDK](#use-it-from-the-openai-sdk)). Chat, streaming, `n`, JSON mode, function calling, transcription and speech follow the OpenAI request and response shapes.

**Is JSON output really guaranteed to be valid?**
For `response_format: {"type": "json_object"}`, yes. A JSON automaton chooses the allowed tokens in lockstep with the engine, and near the token limit the shortest valid closing is forced. `json_schema` is not supported yet and returns HTTP 400.

**Does it support function calling?**
Yes, for models whose chat template renders tools (currently the Bihaba Modular packages). It supports `tool_choice` `auto`, `none`, `required` and named functions, as well as streaming `tool_calls`. A call is constrained so it always parses, and invalid model output is returned as raw text with an error flag instead of being guessed.

**Is my data sent anywhere?**
The server binds to `127.0.0.1` by default, never downloads remote image URLs, and writes conversation tokens to disk only with the opt-in `--ckpt-dir` (folders `0700`, files `0600`).

**What license is it under?**
Apache License 2.0.

## Release history

See [CHANGELOG.md](CHANGELOG.md). Recent releases:
- **v1.10.1:** KISI models reach their first token about twice as fast from a cold start.
  - The file is read in parallel as soon as it is opened, before the warm-up: Qwen4-35B 16.3 → 7.5 s, Qwen3.5-35B 10.7 → 5.1 s, Inkling 2 Mini 8.1 → 4.2 s; warm starts unchanged, answers identical.
- **v1.10.0:** text-to-image, a draft model for the 27B, and faster short prompts.
  - Mage-Flow-Turbo and Krea 2 Turbo on native Metal at `/v1/images/generations`, with a mandatory content filter and an invisible watermark (Krea 2: 40.42 dB against fp32, gate 4/4 equal to the official verdict).
  - DBagah, an opt-in DFlash 2 drafter for Qwen3.8-27B: greedy decode 1.62×, 1.28× faster than mlx-dspark, output identical.
  - First token on short prompts: 27B 570 → 158 ms (9 tokens), 9B 153 → 50 ms; voice first audio 295 → 235 ms.
  - MoE examples run without `--top-k 4`: 104 against 70 of 160 questions right, at 13% lower decode speed.
  - Inkling 2 Mini as a preview engine.
- **v1.9.7:** image input and 27B models from a single KISI file.
  - `bihaba-kisi` runs the vision tower stored in a `.kisi4`; an image gives the same tokens as from the MLX folder (Qwen3.8-27B and Qwen4-35B-A3B, 48/48).
  - The KISI reader follows kisi-format 4.3.4, so Qwen3.5-27B and its fine-tunes load from a `.kisi4`.
- **v1.9.6:** Qwen4 MoE from a single KISI file.
  - `bihaba-kisi` reads profile family 3 as frozen by kisi-format 4.3.3; kisi-convert 0.4.0 writes the file from the MLX checkpoint, vision included.
  - Qwen4-35B-A3B: tokens identical to the MLX folder (9/9 with the same kernels), decode −0.5 %, cold load +0 %, 0 tensors copied at load against 5 for the folder.
- **v1.9.5:** a `.kisi4` is a true single file.
  - The server takes the tokenizer, chat template and end-of-turn tokens from the files embedded in the `.kisi4` when its folder has none; answers are token-identical to the same file next to its tokenizer.
  - Zero-copy load, now reported for every model: 0 tensors copied for a `.kisi4` against 187 for the same model as `.safetensors`.
  - Works with bihaba-convert 0.3.0, which can embed system-prompt states (`--state`) and a self-test (`--selftest`) and run the file in `bihaba-kisi` (`--uji-engine`).
- **v1.9.4:** a KISI file can carry a ready system prompt.
  - Embedded prompt state (KISI 4.3 §6) is checked once at load and used automatically as a prefix, so there is no new API.
  - On Qwen3.5-0.8B with an 868-token system prompt, the first request takes 49 ms instead of 288 ms (5.9×). State + user turn is bit-identical to a full prefill.
  - `scripts/tanam_state_kisi.py` writes the engine's own state into a `.kisi4`. The reader follows KISI 4.3.1.
- **v1.9.3:** single-file KISI models.
  - The `bihaba-kisi` engine runs Qwen3.5 dense and MoE-hybrid `.kisi4` files zero-copy, at the same decode speed as `.safetensors` and token-identical to the qwen35 engine.
  - Qwythos-9B as KISI: all tensors byte-identical, same tokens, cold start 236–259 ms against 245 ms.
  - The reader implements KISI 4.3.0 Level 2 and passes conformance kit 4 (97/97) on Linux and macOS.
- **v1.9.2:**
  - Bihaba Modular release 03b verified with two skill cards switched per request: about 1 ms per switch, and the prompt tokens identical to both goldens.
  - A tool call the model starts on its own (`tool_choice: auto`) is constrained, so it always parses.
  - A JSON switch in the Web Console.
  - A reorganized README and `CITATION.cff`.
- **v1.9.1:**
  - Guaranteed-valid JSON on every model family: Qwythos 9B 97%, Bihaba MoE 94% and Qwen4-35B-A3B 99% of normal decode speed, 5/5 valid (0/5 without the constraint).
  - Streaming `tool_calls`.
  - The voice assistant's first audio drops from 653 to 290 ms, because the system prompt is warmed while the user speaks.
- **v1.9.0:** a complete local assistant stack.
  - **Voice:** a voice assistant (speech-to-text → LLM → native Metal Supertonic 3 text-to-speech at 48× real time).
  - **Bihaba Modular cards:** switched per request, 16% overhead with fused kernels.
  - **Structured output:** function calling token-identical to Hugging Face `apply_chat_template`, constrained tool calls, and `json_object`.
  - **Best-of-k:** parallel best-of-k, 3.31× faster.
  - **Restarts:** disk checkpoints and session files: on the 9B, a ±7.8k-token document after a restart takes 5.6 s instead of 25.3 s, and continuing the conversation takes 0.31 s.
  - **Queue:** a fair queue with voice-first preemption.
- **v1.8.5:** Qwen4-35B-A3B support (text, long context with the QSA indexer, speculation, image input), ahead of mlx-lm PR #2141 by 64–75% in decode and 13–16% in prefill at 512 and 8k tokens. Speech-to-text with Qwen3-ASR: `/v1/audio/transcriptions`, live WebSocket `/v1/audio/live` and Web Console dictation. Hybrid MoE prefill (Qwen3.6 MoE 719 → 773 tok/s, Qwen4 image prompt 601 → 542 ms) and cheaper 2-row verification on MoE (Qwen4 1.83× → 1.55× a decode step). The speculation claims are corrected with measurements on everyday text. The runtime is now named Bihaba-Metal, and the unused single-file `.taalas2` format is removed.
- **v1.8.4:** leads mlx-lm in all 20 cells (5 models × decode/prefill × 512 and 8k tokens, no overlapping ranges) and mlx-vlm on image conversations. Pipelined greedy decode in the transformer engine (0.3B +22%, 1.7B +6.6%). Two-stage argmax and top-64 sampling instead of a one-core vocabulary scan (9B decode 57.4 → 58.5). Flash prefill for every chunk, plus a wider head-dim-64 tile (0.3B prefill +31% at 512 and +9% at 8k). Cheaper speculative verification (2-row step 1.93× → 1.55× a decode step). 2048-token prefill chunks for the 9B. Output is identical to v1.8.3 in the test suite.
- **v1.8.3:** the vision encoder is now faster than mlx-vlm: 448² 180 vs 191 ms, 1024×768 751 vs 811 ms. Its GEMM uses 64×64 tiles with a K step of 16 and 6 KB of threadgroup memory, and is bit-identical to the old kernel. Benchmarks are steadier: decode is the best of 3 runs.
- **v1.8.2:** leads or ties mlx-lm on all 8 cells at an 8k-token context:
  - MoE decode +30%;
  - prefill +1–5% on every model.

  Also: flash prefill for the transformer engine and MoE, 2048-token prefill chunks, GQA-shared split decode, 32-token MoE expert tiles, a GitHub Actions CI, and a test suite that is robust to bimodal GPU timing.
- **v1.8.1:** causal flash attention for long-context prefill on dense models (9B: +10% at 2k, +20% at 4k, +41% at 8k of history; 27B: +12–18%). Multi-conversation session cache: resuming any of the last 8 conversations reuses its full history.
- **v1.8.0:** image input for Qwen3.5 dense and MoE models. A native Metal vision encoder beats mlx-vlm on time to first token (−28% at 448², −9% at 1024×768). Image conversations reuse state on follow-up turns. Dense decode uses split attention from 2048 tokens of context (9B +8% at 4k, +12% at 8k). Fixed an installer bug that paired a new binary with old shaders.
- **v1.7.5:** the host now spin-waits on each command buffer instead of sleeping, which removes the wake-up latency between tokens. Decode rises 3–7% in every class (1.7B 140 → 150, MoE 100 → 107 tok/s) and output is bit-identical. bihaba now leads mlx-lm in all 8 cells.
- **v1.7.4:** parallel DeltaNet prefill (about 1024 simdgroups instead of 32 threadgroups) and shared-expert overlap. MoE top-4 prefill 655 → 718 tok/s, and 9B/27B prefill up 3%. Output is bit-identical. bihaba now leads mlx-lm in 7 of 8 cells.
- **v1.7.3:** prefill GEMM with 64-token tiles (dense prefill +7–9%, bit-identical), prefill chunk 512 for the transformer engine (1.7B prefill 1143 → 1383 tok/s); bihaba now leads mlx-lm prefill on 1.7B, 9B and 27B.
- **v1.7.2:** 16-byte wide-read 4-bit decode matvec and fused dense projections (27B decode about +5%, 9B about +7%, identical output); corrected head-to-head with mlx-lm.
- **v1.7.1:** MoE expert MMA prefill kernel (top-8 prefill 402 → 512 tok/s), prefill chunk 512 for every Qwen3.5 model.

## Uninstall

```zsh
cd bihaba-serve && ./uninstall.sh
```
Removes `~/.local/bin/bihaba-serve`, `~/.local/share/bihaba-serve`, `build/`, and any installed `launchd` service. Your `~/models` directory is never modified.

## Citation

If you use bihaba-serve in research or a product, please cite it. GitHub's "Cite this repository" button reads
[`CITATION.cff`](CITATION.cff); the archived release is on Zenodo.

> Boy Barley (2026). *bihaba-serve: native Apple Metal LLM inference engine and OpenAI-compatible server for Apple
> Silicon* (v1.10.0). Zenodo. https://doi.org/10.5281/zenodo.25661442

## Credits

Created by **Boy Barley** from **Bihaba — Team Pasai Aceh**. Released under the Apache License 2.0.
