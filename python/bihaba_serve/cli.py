#!/usr/bin/env python3
"""
bihaba-serve CLI — Unified Entrypoint for serve | chat | transcribe | bench | align | bake | list
Created by Boy Barley from Bihaba (Team Pasai Aceh)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from . import __version__
from .align import align_model_dir
from .daemon import EngineDaemon, ModelPool, default_prefill_chunk, engine_env, find_engine_binary
from .detector import detect_model, resolve_draft, scan_models_dir
from .server import port_problem, run_server


def _repo_root() -> Path:
    env = os.environ.get("BIHABA_SERVE_HOME")
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def _run_chat(daemon: EngineDaemon, max_tokens: int, system_text: str | None) -> None:
    print(
        f"══ bihaba-serve v{__version__} Chat [{daemon.model_name} | topK={daemon.active_top_k} | "
        f"temp={daemon.default_temp} | spec=k{daemon.max_spec}] ('/clear' or 'exit') ══"
    )
    transcript_ids: list[int] = []
    prefix_len = 0
    if system_text:
        sys_ids = daemon.tok.encode_raw(f"<|im_start|>system\n{system_text}<|im_end|>\n")
        transcript_ids.extend(sys_ids)
        prefix_len = len(sys_ids)
        print(f"  [system prompt: {prefix_len} toks — auto-cached in GPU snapshot]")

    im_end_nl = daemon.tok.encode_raw("<|im_end|>\n")
    asst_hdr = daemon.tok.encode_raw(
        "<|im_start|>assistant\n<think>\n" if daemon.enable_thinking
        else "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )

    while True:
        try:
            user_msg = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_msg or user_msg.lower() in ("exit", "quit"):
            break
        if user_msg.lower() == "/clear":
            transcript_ids = transcript_ids[:prefix_len]
            print("  [conversation cleared — system prompt snapshot retained]")
            continue

        transcript_ids.extend(daemon.tok.encode_raw(f"<|im_start|>user\n{user_msg}<|im_end|>\n"))
        transcript_ids.extend(asst_hdr)

        print("AI > ", end="", flush=True)
        stats, raw_ids, err = {}, [], None
        turn_start = len(transcript_ids) - len(asst_hdr) - len(daemon.tok.encode_raw(f"<|im_start|>user\n{user_msg}<|im_end|>\n"))
        for ev in daemon.stream_prompt_ids(transcript_ids, prefix_len=prefix_len, max_tokens=max_tokens):
            if "delta" in ev:
                print(ev["delta"], end="", flush=True)
            elif "error" in ev:
                err = ev["error"]
            elif ev.get("done"):
                stats, raw_ids = ev["stats"], ev["raw_ids"]
        if err:
            transcript_ids = transcript_ids[:max(prefix_len, turn_start)]
            print(f"\n   ✗ {err} — ketik /clear untuk memulai percakapan baru.")
            continue

        transcript_ids.extend([t for t in raw_ids if t not in daemon.tok.eos_ids])
        transcript_ids.extend(im_end_nl)
        print(
            f"\n   ⚡ {stats.get('tps', 0):.1f} tok/s ({stats.get('tokens', 0)} toks in {stats.get('ms', 0):.0f} ms | "
            f"{stats.get('tok_per_step', 1.0):.2f} tok/step | prefill {stats.get('prefill_ms', 0):.0f} ms, reused={stats.get('reused', 0)})"
        )


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="bihaba-serve",
        description="bihaba-serve — Zero-Dependency Native Apple Metal LLM Engine (Boy Barley — Bihaba / Team Pasai Aceh)",
    )
    ap.add_argument("--version", action="version", version=f"bihaba-serve {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_srv = sub.add_parser("serve", help="Start OpenAI-compatible HTTP server (0 web dependencies)")
    p_srv.add_argument("--model", default=None, help="Path to local model folder (~/models/<dir>)")
    p_srv.add_argument("--models-dir", default=None, help="Scan directory for multi-model hot-swap (/v1/models)")
    p_srv.add_argument("--asr-model", default=None,
                       help="Model speech-to-text (Qwen3-ASR) untuk /v1/audio/transcriptions; dimuat saat dipakai pertama")
    p_srv.add_argument("--tts-model", default=None,
                       help="Text-to-speech untuk /v1/audio/speech: 'system' (suara macOS) atau folder model")
    p_srv.add_argument("--tts-python", default=None,
                       help="Python pekerja untuk adapter TTS ONNX (default ~/tts-env/bin/python)")
    p_srv.add_argument("--image-model", default=None,
                       help="Folder Mage-Flow-Turbo atau Krea 2 Turbo untuk /v1/images/generations; dimuat saat dipakai pertama "
                            "(Krea 2 butuh ±26 GB di samping model chat)")
    p_srv.add_argument("--idle-unload-min", type=float, default=15.0,
                       help="Lepas model opsional (STT) setelah sekian menit tanpa permintaan (0 = tidak pernah)")
    p_srv.add_argument("--mem-budget-gb", type=float, default=0.0,
                       help="Batas total ukuran model yang dimuat (default 0 = 75%% RAM)")
    p_srv.add_argument("--asr-max-seq", type=int, default=16384,
                       help="Konteks engine ASR (±13 token per detik audio; 16384 ≈ 20 menit)")
    p_srv.add_argument("--queue-max", type=int, default=16,
                       help="Request chat yang boleh menunggu giliran; lebih dari ini → 429 (0 = tanpa batas)")
    p_srv.add_argument("--queue-timeout", type=float, default=120.0,
                       help="Detik maksimum menunggu giliran engine chat; lewat → 503 (0 = tanpa batas)")
    p_srv.add_argument("--queue-per-client", type=int, default=4,
                       help="Request chat bersamaan per klien (field 'user' atau IP); lebih → 429 (0 = tanpa batas)")
    p_srv.add_argument("--queue-slice", type=float, default=2.0,
                       help="Detik: chat panjang disela (lalu dilanjutkan) bila klien lain menunggu; 0 = mati. "
                            "Diukur M1 Max (Bihaba MoE): chat singkat pengguna kedua 2.95 → 1.12 s, chat panjang +108 ms. "
                            "Giliran asisten suara selalu boleh menyela chat (engine qwen35)")
    p_srv.add_argument("--top-k", type=int, default=0,
                       help="MoE active experts; 0 = the model's own (recommended). Fewer is faster but answers worse")
    p_srv.add_argument("--spec", type=int, default=7, help="Max speculative draft tokens (0..7)")
    p_srv.add_argument("--draft", default=os.environ.get("BIHABA_DRAFT"),
                       help="Draft model DBagah untuk Qwen3.8-27B (folder, atau org/nama di cache Hugging Face, mis. "
                            "incoai/Qwen3.8-27B-DFlash2): decode lebih cepat, jawaban tetap ditentukan model utama. "
                            "Model lain di server yang sama berjalan tanpa draft")
    p_srv.add_argument("--max-seq", type=int, default=16384)
    p_srv.add_argument("--temp", type=float, default=None,
                       help="Temperature bawaan bila request tidak menyebut (bawaan 0.6; paket Bihaba Modular: default modelnya)")
    p_srv.add_argument("--rep-penalty", type=float, default=1.0,
                       help="1.0 = mati (default). >1 merusak kode/JSON & menurunkan penerimaan spekulasi")
    p_srv.add_argument("--prefill-chunk", type=int, default=None, help="Token per langkah prefill (qwen35 dan transformer 1..512; 8 = perilaku lama)")
    p_srv.add_argument("--thinking", action="store_true")
    p_srv.add_argument("--system-file", default=None, help="Pre-bake system prompt into GPU RAM on startup")
    p_srv.add_argument("--load-state", default=None, help="Preload baked .tstate snapshot on startup (0ms TTFT)")
    p_srv.add_argument("--host", default="127.0.0.1",
                       help="Default hanya lokal. Pakai 0.0.0.0 untuk membuka ke jaringan (wajib --api-key)")
    p_srv.add_argument("--port", type=int, default=8090)
    p_srv.add_argument("--api-key", default=os.environ.get("BIHABA_API_KEY"),
                       help="Wajibkan 'Authorization: Bearer <key>' (atau env BIHABA_API_KEY)")
    p_srv.add_argument("--cors", default=None, help="Aktifkan CORS untuk origin ini, mis. '*' atau 'http://localhost:3000'")
    p_srv.add_argument("--state-dir", default=None, help="Folder tempat POST /v1/state/bake boleh menyimpan .tstate")
    p_srv.add_argument("--ckpt-dir", default=None,
                       help="Checkpoint percakapan di SSD (engine qwen35): dokumen/percakapan panjang tidak di-prefill ulang "
                            "setelah restart / ganti model. Folder dibuat 0700; berisi token percakapan. Sama dengan env "
                            "BIHABA_CKPT_DIR; batas ukuran: BIHABA_CKPT_DISK_MB (bawaan 20480)"),
    p_srv.add_argument("--cards-dir", default=None,
                       help="Bank kartu Bihaba Modular (meta.json + <kartu>.safetensors). Satu-satunya folder tempat "
                            "POST /v1/cards/load boleh memuat kartu. Bawaan: <model>/cards bila ada")
    p_srv.add_argument("--session-cache", action="store_true",
                       help="Paksa cache sesi AKTIF untuk semua model (default: aktif untuk Qwen3.5/MoE, mati untuk model transformer)")
    p_srv.add_argument("--no-session-cache", action="store_true",
                       help="Paksa cache sesi MATI untuk semua model (riwayat selalu dirender sesuai template kanonik)")

    p_chat = sub.add_parser("chat", help="Interactive terminal chat")
    p_chat.add_argument("--model", required=True)
    p_chat.add_argument("--top-k", type=int, default=0, help="MoE active experts; 0 = the model's own (recommended)")
    p_chat.add_argument("--spec", type=int, default=7)
    p_chat.add_argument("--draft", default=os.environ.get("BIHABA_DRAFT"), help="Draft model DBagah (lihat `serve --draft`)")
    p_chat.add_argument("--max-seq", type=int, default=16384)
    p_chat.add_argument("--temp", type=float, default=0.6)
    p_chat.add_argument("--rep-penalty", type=float, default=1.0)
    p_chat.add_argument("--prefill-chunk", type=int, default=None)
    p_chat.add_argument("--thinking", action="store_true")
    p_chat.add_argument("--max-tokens", type=int, default=512)
    p_chat.add_argument("--system-file", default=None)
    p_chat.add_argument("--load-state", default=None)

    p_b = sub.add_parser("bench", help="Run native Metal GPU X-Ray & speculative benchmark")
    p_b.add_argument("--model", required=True)
    p_b.add_argument("--top-k", type=int, default=0)
    p_b.add_argument("--spec", type=int, default=7)
    p_b.add_argument("--tokens", type=int, default=128)
    p_b.add_argument("--profile", action="store_true")
    p_b.add_argument("--prefill-chunk", type=int, default=None)
    p_b.add_argument("--max-seq", type=int, default=None, help="konteks maksimum engine saat bench (default engine: 4096)")

    p_bk = sub.add_parser("bake", help="Bake a system prompt / RAG prefix into a persistent .tstate file")
    p_bk.add_argument("--model", required=True)
    p_bk.add_argument("--system-file", required=True)
    p_bk.add_argument("--out", required=True)
    p_bk.add_argument("--top-k", type=int, default=0)

    p_tr = sub.add_parser("transcribe", help="Speech-to-text satu file audio (Qwen3-ASR)")
    p_tr.add_argument("file", help="audio: wav, mp3, m4a/aac, flac, caf, aiff")
    p_tr.add_argument("--model", required=True, help="folder Qwen3-ASR")
    p_tr.add_argument("--language", default=None, help="mis. id, en, Indonesian (kosong = deteksi otomatis)")
    p_tr.add_argument("--prompt", default=None, help="konteks/istilah untuk membantu transkripsi")
    p_tr.add_argument("--max-seq", type=int, default=16384)
    p_tr.add_argument("--json", action="store_true", help="keluaran JSON (teks, bahasa, durasi, statistik)")

    p_sp = sub.add_parser("speak", help="Text-to-speech ke file audio")
    p_sp.add_argument("text", nargs="?", default=None, help="teks (atau @file.txt)")
    p_sp.add_argument("--tts-model", default="system", help="'system' (suara macOS) atau folder model")
    p_sp.add_argument("--voice", default=None)
    p_sp.add_argument("--tts-python", default=None, help="Python pekerja adapter ONNX (default ~/tts-env/bin/python)")
    p_sp.add_argument("--language", default=None, help="mis. id, en")
    p_sp.add_argument("--speed", type=float, default=1.0)
    p_sp.add_argument("-o", "--out", default="speech.wav", help="wav, flac, aac, atau pcm (dari ekstensi)")
    p_sp.add_argument("--voices", action="store_true", help="tampilkan daftar suara lalu keluar")

    p_al = sub.add_parser("align", help="64-byte align .safetensors data (copy + fsync + atomic rename) for zero-copy load")
    p_al.add_argument("dirs", nargs="+")
    p_al.add_argument("--verify", action="store_true", help="SHA-256 blok data sebelum/sesudah, dibandingkan sebelum mengganti file")
    p_al.add_argument("--check", action="store_true", help="hanya laporkan shard yang belum selaras; tidak mengubah apa pun")

    p_ls = sub.add_parser("list", help="List compatible models in a directory")
    p_ls.add_argument("dir", nargs="?", default=str(Path.home() / "models"))

    args = ap.parse_args()
    repo = _repo_root()

    if getattr(args, "draft", None):   # engine qwen35 membaca env saat start; model yang tidak cocok jalan tanpa draft
        try:
            os.environ["BIHABA_DRAFT"] = str(resolve_draft(args.draft))
        except ValueError as exc:
            sys.exit(f"✗ {exc}")

    if args.cmd == "align":
        rc = 0
        for d in args.dirs:
            rc |= align_model_dir(d, verify=args.verify, check=args.check)
        sys.exit(rc)

    if args.cmd == "transcribe":
        import json as _json
        import time as _time
        from .asr import AsrError, AsrService
        info = detect_model(args.model)
        if not getattr(info, "asr", False):
            sys.exit(f"✗ {info.name} bukan model speech-to-text (Qwen3-ASR)")
        try:
            svc = AsrService(info, repo, max_seq=args.max_seq)
        except AsrError as exc:
            sys.exit(f"✗ {exc}")
        try:
            t0 = _time.perf_counter()
            r = svc.transcribe_file(Path(args.file).expanduser(), language=args.language, context=args.prompt)
            wall = _time.perf_counter() - t0
        except AsrError as exc:
            sys.exit(f"✗ {exc}")
        finally:
            svc.close()
        if args.json:
            r["wall_s"] = round(wall, 3)
            print(_json.dumps(r, ensure_ascii=False))
        else:
            print(r["text"])
            st = r["stats"]
            print(f"\n▸ {r['duration']:.1f} s audio, bahasa {r['language'] or '?'} | {wall:.2f} s "
                  f"({r['duration'] / max(wall, 1e-6):.1f}× real-time) | encoder {st.get('audio_ms', 0):.0f} ms, "
                  f"{st.get('audio_tok', 0)} token audio, prefill {st.get('prefill_ms', 0):.0f} ms, "
                  f"decode {st.get('tps', 0):.0f} tok/s", file=sys.stderr)
        return

    if args.cmd == "speak":
        from .tts import TtsError, TtsService
        try:
            svc = TtsService(args.tts_model, args.tts_python)
            if args.voices:
                for v in svc.backend.voices():
                    print(f"  {v['id']:<32} {v['locale']}")
                svc.close()
                return
            if not args.text:
                svc.close()
                sys.exit("✗ teks wajib (atau pakai --voices)")
            text = Path(args.text[1:]).expanduser().read_text() if args.text.startswith("@") else args.text
            fmt = Path(args.out).suffix.lstrip(".").lower() or "wav"
            body, info = svc.speech(text, args.voice, args.language, args.speed, fmt)
        except TtsError as exc:
            sys.exit(f"✗ {exc}")
        svc.close()
        Path(args.out).write_bytes(body)
        print(f"✓ {args.out}: {info['duration']:.1f} s audio dalam {info['synth_ms'] / 1000:.2f} s "
              f"({info['rtf']}× real-time, {info['sample_rate']} Hz)")
        return

    if args.cmd == "list":
        models = scan_models_dir(args.dir)
        if not models:
            print(f"No compatible models found in {args.dir}")
            return
        print(f"Compatible models in {Path(args.dir).expanduser().resolve()}:")
        for m in models.values():
            moe_tag = "STT" if getattr(m, "asr", False) else ("MoE" if m.is_moe else "Dense")
            print(f"  • {m.name:<42} [{m.engine:<11} | {m.model_type} | {m.num_layers}L dim={m.hidden_size} {moe_tag}]")
        return

    if args.cmd == "bench":
        info = detect_model(args.model)
        bin_path = find_engine_binary(info.engine, repo)
        cmd = [str(bin_path), str(info.path), "--bench", str(args.tokens), "--spec", str(args.spec),
               "--prefill-chunk", str(args.prefill_chunk if args.prefill_chunk is not None else default_prefill_chunk(info))]
        if args.profile:
            cmd.append("--profile")
        if args.top_k > 0:
            cmd += ["--top-k", str(args.top_k)]
        if args.max_seq:
            cmd += ["--max-seq", str(args.max_seq)]
        sys.exit(subprocess.call(cmd, env=engine_env(bin_path)))

    if args.cmd == "bake":
        info = detect_model(args.model)
        sys_text = Path(args.system_file).expanduser().read_text()
        daemon = EngineDaemon(info, repo, top_k_moe=args.top_k)
        try:
            res = daemon.bake_system_prompt(sys_text, args.out)
            if not res.get("baked"):
                sys.exit(f"✗ Bake gagal: {res.get('error', res)}")
            print(f"✓ Baked state saved to {args.out}: {res}")
        finally:
            daemon.close()
        return

    if args.cmd == "chat":
        info = detect_model(args.model)
        sys_text = Path(args.system_file).expanduser().read_text() if args.system_file else None
        daemon = EngineDaemon(
            info, repo, rep_penalty=args.rep_penalty, enable_thinking=args.thinking,
            top_k_moe=args.top_k, max_spec=args.spec, max_seq=args.max_seq,
            load_state=args.load_state, default_temp=args.temp, prefill_chunk=args.prefill_chunk,
        )
        try:
            _run_chat(daemon, args.max_tokens, sys_text)
        finally:
            daemon.close()
        return

    if args.cmd == "serve":
        bad_port = port_problem(args.host, args.port)
        if bad_port:
            sys.exit(f"✗ {bad_port}")
        sys_text = Path(args.system_file).expanduser().read_text() if args.system_file else None
        if args.ckpt_dir:   # engine membaca env saat start; proses engine mewarisi lingkungan server
            os.environ["BIHABA_CKPT_DIR"] = str(Path(args.ckpt_dir).expanduser().resolve())
        pool = ModelPool(
            repo, default_model=args.model, models_dir=args.models_dir, asr_model=args.asr_model,
            tts_model=args.tts_model, cards_dir=args.cards_dir,
            rep_penalty=args.rep_penalty, enable_thinking=args.thinking,
            top_k_moe=args.top_k, max_spec=args.spec, max_seq=args.max_seq,
            load_state=args.load_state, default_temp=args.temp, prefill_chunk=args.prefill_chunk,
            session_cache=(False if args.no_session_cache else (True if args.session_cache else None)),
        )
        pool.asr_max_seq = args.asr_max_seq
        pool.tts_python = args.tts_python
        pool.image_spec = args.image_model
        pool.idle_unload_s = max(0.0, args.idle_unload_min) * 60
        pool.gate.max_queue = max(0, args.queue_max)
        pool.gate.timeout_s = max(0.0, args.queue_timeout)
        pool.gate.per_client = max(0, args.queue_per_client)
        pool.gate.slice_s = max(0.0, args.queue_slice)
        if args.mem_budget_gb > 0:
            pool.mem_budget = int(args.mem_budget_gb * 2**30)
        pool.start_idle_monitor()
        if sys_text and not args.load_state and pool.active:
            res = pool.active.bake_system_prompt(sys_text, None)
            print(f"✓ Pre-baked --system-file into GPU RAM snapshot: {res}")
        try:
            run_server(pool, args.host, args.port, api_key=args.api_key, cors_origin=args.cors, state_dir=args.state_dir)
        except KeyboardInterrupt:
            print("\nShutting down bihaba-serve...")
        finally:
            if pool.active:
                pool.active.close()


if __name__ == "__main__":
    main()
