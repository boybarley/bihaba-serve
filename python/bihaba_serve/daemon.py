"""
Subprocess NDJSON Engine Daemon + Multi-Model Hot-Swap Pool (~270ms swap on M1 Max).
"""
from __future__ import annotations

import base64
from collections import OrderedDict
import hashlib
import json
import os
import re
import signal
import subprocess
import shutil
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from .detector import ModelInfo, detect_model, scan_models_dir
from .templates import IMAGE_PART_TYPES, _flatten_content, format_messages
from .tokenizer import ResilientTokenizer

_THINK_RE = re.compile(r"^.*?</think>", re.S)


def _norm_assistant(text: str) -> str:
    """Bentuk pembanding jawaban: klien biasanya membuang blok <think> dan spasi tepi."""
    return _THINK_RE.sub("", text, count=1).strip()


IMAGE_CACHE_DIR = Path(os.environ.get("BIHABA_IMAGE_CACHE", str(Path.home() / ".cache" / "bihaba-serve" / "images")))


def collect_image_refs(messages: list[dict]) -> list[str]:
    """URL gambar dari semua pesan, urut kemunculan (OpenAI: {"type":"image_url","image_url":{"url":...}})."""
    refs: list[str] = []
    for m in messages:
        c = m.get("content")
        if not isinstance(c, list):
            continue
        for p in c:
            if not isinstance(p, dict) or p.get("type") not in IMAGE_PART_TYPES:
                continue
            v = p.get("image_url", p.get("image", p.get("url")))
            if isinstance(v, dict):
                v = v.get("url")
            if not isinstance(v, str) or not v:
                raise ValueError("bagian gambar tanpa url")
            refs.append(v)
    return refs


def materialize_image(ref: str, allow_local: bool = False) -> str:
    """data URL base64 → file di cache (nama = sha1 isi, jadi gambar sama → path sama → engine memakai cache ViT).
    Path lokal / file:// hanya bila allow_local (CLI). URL http(s) ditolak (server tidak mengunduh dari luar)."""
    if ref.startswith("data:"):
        try:
            head, b64 = ref.split(",", 1)
            if ";base64" not in head:
                raise ValueError
            data = base64.b64decode(b64, validate=False)
        except (ValueError, base64.binascii.Error):
            raise ValueError("data URL gambar tidak valid (harus base64)")
        if not data:
            raise ValueError("gambar kosong")
        IMAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = IMAGE_CACHE_DIR / (hashlib.sha1(data).hexdigest() + ".img")
        if not path.exists():
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, path)
        return str(path)
    if allow_local:
        p = Path(ref[7:] if ref.startswith("file://") else ref).expanduser()
        if p.is_file():
            return str(p.resolve())
        raise ValueError(f"file gambar tidak ditemukan: {p}")
    raise ValueError("gambar harus berupa data URL base64 (data:image/...;base64,...); URL http(s) tidak diunduh")


def _msg_key(messages: list[dict]) -> list[tuple[str, str]]:
    out = []
    for m in messages:
        role = m.get("role", "user")
        text = _flatten_content(m.get("content", ""))
        try:   # identitas gambar ikut kunci sesi: teks sama + gambar beda ≠ giliran yang sama
            imgs = collect_image_refs([m])
        except ValueError:
            imgs = []
        if imgs:
            text += "".join(f"\x00img:{hashlib.sha1(u.encode()).hexdigest()}" for u in imgs)
        out.append((role, _norm_assistant(text) if role == "assistant" else text))
    return out


# Kebijakan per kelas model (bukan satu setelan untuk semua):
#   qwen35 (Qwen3.5 dense & MoE): AKTIF — DeltaNet tidak bisa mundur, tanpa cache sesi seluruh riwayat diproses ulang
#       tiap giliran (Qwythos riwayat 6k: ±20 s vs 0.3 s). Perilaku v1.5.0 yang sudah dipakai & dinilai baik.
#   transformer (Qwen3/Llama dense, model kecil): MATI — terbukti mengubah jawaban Bihaba-AI-1.7B (CATATAN_TEKNIS §8).
# Paksa per server dengan --session-cache / --no-session-cache.
# qwen35: sesi token-persis (TTFT ~0.3 s). Diuji 1.7.0.dev3: kanonik + checkpoint tetap harus mem-prefill ulang
# jawaban lama (±1000 token → ±4.6 s di 9B), jadi checkpoint hanya cadangan jalur kanonik (sesi meleset,
# riwayat diedit, klien API, uji acuan). --no-session-cache memaksa jalur kanonik.
SESSION_CACHE_BY_ENGINE = {"qwen35": True, "transformer": False, "kisi": True, "inkling": False}
QWEN35_FAMILY = ("qwen35", "kisi")   # engine Bihaba (KISI) = fork qwen35: protokol, sesi dan checkpoint sama


class StreamDecoder:
    """Detokenizer inkremental: O(panjang token baru), bukan decode ulang seluruh jawaban tiap token.
    Menahan potongan UTF-8 yang belum lengkap (karakter pengganti di ujung)."""

    def __init__(self, tok):
        self.tok, self.ids, self.prefix, self.read = tok, [], 0, 0

    def push(self, tid: int) -> str:
        self.ids.append(tid)
        prev = self.tok.decode(self.ids[self.prefix:self.read])
        cur = self.tok.decode(self.ids[self.prefix:])
        if len(cur) > len(prev) and not cur.endswith("\ufffd"):
            self.prefix, self.read = self.read, len(self.ids)
            return cur[len(prev):]
        return ""


class InklingChannels:
    """Inkling 2 menjawab dalam kanal: <|message_model|>[nama]<|content_thinking|>…<|end_message|>
    <|message_model|><|content_text|>…<|end_message|><|content_model_end_sampling|>. Diterjemahkan ke konvensi server
    (seperti qwen35): pemikiran → "<think>\n…\n</think>\n\n" bila thinking aktif, selain itu dibuang; nama setelah
    <|message_model|> dibuang; teks kanal content_text / tool_error / invoke_tool_text diteruskan apa adanya.
    Tool call: <|message_model|>nama<|content_invoke_tool_json|>{"name":…,"args":{…}}<|end_message|> →
    "<tool_call>\n{…}\n</tool_call>" (JSON apa adanya; parse_tool_calls menerima "args"), jadi ToolStream dan
    parse_tool_calls server dipakai tanpa jalur khusus."""

    def __init__(self, tok, show_thinking: bool):
        tid = tok.token_id
        self.model, self.think, self.end = tid("<|message_model|>"), tid("<|content_thinking|>"), tid("<|end_message|>")
        self.text = {tid(t) for t in ("<|content_text|>", "<|content_tool_error|>", "<|content_invoke_tool_text|>")} - {None}
        self.tool = tid("<|content_invoke_tool_json|>")
        specials = ("<|message_user|>", "<|message_system|>", "<|message_tool|>", "<|content_image|>", "<|content_xml|>",
                    "<|begin_of_text|>", "<|content_model_end_sampling|>", "<|endoftext|>")
        self.skip = {tid(t) for t in specials} - {None}
        self.show = show_thinking
        self.mode = "idle"

    def feed(self, t: int) -> tuple[str, bool]:
        """→ (teks penanda yang dikirim lebih dulu, token ini diteruskan ke detokenizer?)"""
        if t == self.model:
            self.mode = "header"
            return "", False
        if t == self.think:
            self.mode = "think"
            return ("<think>\n" if self.show else ""), False
        if t in self.text:
            self.mode = "text"
            return "", False
        if self.tool is not None and t == self.tool:
            self.mode = "tool"
            return "<tool_call>\n", False
        if t == self.end:
            pre = ("\n</think>\n\n" if self.mode == "think" and self.show
                   else "\n</tool_call>" if self.mode == "tool" else "")
            self.mode = "idle"
            return pre, False
        if t in self.skip:
            return "", False
        if self.mode == "header":
            return "", False
        if self.mode == "think":
            return "", self.show
        return "", True


class StopFilter:
    """Menahan ekor teks yang bisa menjadi awal stop sequence, agar potongan stop tidak terlanjur terkirim."""

    def __init__(self, stops: list[str]):
        self.stops = [s for s in stops if s]
        self.pending = ""
        self.hit: str | None = None          # stop sequence yang terpicu (tools auto: '<tool_call>' vs stop pengguna)

    def feed(self, delta: str) -> tuple[str, bool]:
        """→ (teks aman untuk dikirim, berhenti?)"""
        if not self.stops:
            return delta, False
        self.pending += delta
        hits = [i for i in (self.pending.find(s) for s in self.stops) if i != -1]
        if hits:
            i = min(hits)
            self.hit = next(s for s in self.stops if self.pending.find(s) == i)
            out, self.pending = self.pending[:i], ""
            return out, True
        hold = 0
        for s in self.stops:
            for k in range(min(len(s) - 1, len(self.pending)), 0, -1):
                if self.pending.endswith(s[:k]):
                    hold = max(hold, k)
                    break
        out = self.pending[:len(self.pending) - hold]
        self.pending = self.pending[len(self.pending) - hold:]
        return out, False

    def flush(self) -> str:
        out, self.pending = self.pending, ""
        return out


def default_prefill_chunk(info) -> int:
    """Chunk prefill default per kelas. qwen35 (dense & MoE) 512: MoE 350 → 401 tok/s (1.7.0.dev15),
    dense 9B 275 → 285, 27B 78 → 81 (1.7.0.dev19). Transformer 512 sejak 1.7.3.dev4: 1.7B 1142 → 1266 tok/s
    (chunk 128 → 512, prefill check 32/32 identik). Tetap per kelas agar tiap kelas bisa disetel sendiri."""
    if getattr(info, "engine", "") in QWEN35_FAMILY:
        # 1.8.2.dev8: MoE 2048 (expert per chunk lebih penuh; 8k: 128/256/512 = 340/413/471 tok/s, belum jenuh).
        # 1.8.4.dev26: dense hidden ≤ 4096 (9B) juga 2048 — 8k: 512/1024/2048 = 300/306/308 tok/s (vs MLX 296);
        # satu chunk 2048 ±6.6 s. Dense lebih besar (27B) tetap 512: satu chunk 2048 ≈ 22 s di satu command buffer.
        if getattr(info, "is_moe", False):
            return 2048
        return 2048 if 0 < getattr(info, "hidden_size", 0) <= 4096 else 512
    # 1.8.2.dev19: transformer 2048 (1.7B @8k: 128/256/512 = 940/982/1065 tok/s, belum jenuh)
    return 2048

def ckpt_point(ids: list[int], header: list[int]) -> int | None:
    """Posisi tepat SETELAH header asisten terakhir (<|im_start|>assistant\n): di titik ini riwayat kanonik
    giliran berikutnya mulai berbeda (blok <think> kosong / tokenisasi ulang jawaban)."""
    n = len(header)
    if n == 0 or len(ids) <= n:
        return None
    for i in range(len(ids) - n, -1, -1):
        if ids[i:i + n] == header:
            return i + n
    return None


def find_engine_binary(engine_name: str, repo_root: Path) -> Path:
    candidates = [
        repo_root / "build" / f"bihaba-{engine_name}",
        Path.home() / ".local" / "share" / "bihaba-serve" / f"bihaba-{engine_name}",
        Path("/usr/local/share/bihaba-serve") / f"bihaba-{engine_name}",
    ]
    for c in candidates:
        if c.exists() and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError(
        f"Engine binary `bihaba-{engine_name}` not found. Run `./install.sh` or `make {engine_name}` first."
    )


def engine_env(bin_path: Path) -> dict:
    """Shader SELALU dari folder binary yang dipakai. Wrapper install.sh lama menyetel BIHABA_SHADER_DIR ke salinan di
    ~/.local/share (dibuat saat instal), sedangkan binary dipilih dari build/ repo (selalu baru setelah make) →
    setelah ada kernel baru, binary & shader tidak cocok ("Function … was not found in the library")."""
    env = dict(os.environ)
    env["BIHABA_SHADER_DIR"] = str(Path(bin_path).resolve().parent)
    return env


class _EngineLock:
    """Kunci engine chat yang bisa beristirahat: selama rest, proses engine dihentikan sementara (SIGSTOP) setiap kali kunci
    bebas, dan dilanjutkan (SIGCONT) begitu ada yang memakainya. Engine yang berhenti tidak memperpanjang residency GPU-nya,
    jadi bobotnya boleh dilepas macOS untuk model gambar; prosesnya, KV, dan sesi tetap utuh."""

    def __init__(self, send):
        self._l, self._g = threading.Lock(), threading.Lock()
        self._send, self.resting = send, False

    def acquire(self, *a, **k) -> bool:
        ok = self._l.acquire(*a, **k)
        if ok:
            with self._g:
                if self.resting:
                    self._send(signal.SIGCONT)
        return ok

    def release(self) -> None:
        with self._g:
            if self.resting:
                self._send(signal.SIGSTOP)
        self._l.release()

    def locked(self) -> bool:
        return self._l.locked()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()

    def rest(self, on: bool) -> None:
        with self._g:
            was, self.resting = self.resting, on
            if was and not on:
                self._send(signal.SIGCONT)
        if on and self._l.acquire(False):          # sedang dipakai → berhenti saat pemakainya selesai
            self.release()


class EngineDaemon:
    def __init__(
        self,
        model_info: ModelInfo,
        repo_root: Path,
        rep_penalty: float = 1.0,
        enable_thinking: bool = False,
        top_k_moe: int = 0,
        max_spec: int = 7,
        max_seq: int = 16384,
        load_state: str | None = None,
        default_temp: float | None = 0.0,      # None = default model (gen_defaults) lalu 0.6
        prefill_chunk: int | None = None,
        session_cache: bool | None = None,   # None = ikut kebijakan kelas model (SESSION_CACHE_BY_ENGINE)
        cards: list | None = None,            # 1.8.6.dev2: [(nama, path, skala|None)] kartu Bihaba Modular (sudah divalidasi)
        merge: dict | None = None,            #             {nama: alpha} → varian lebur (W' = W + skala·α·(A·B)ᵀ)
        gen_defaults: dict | None = None,     # P7: default sampling model {temperature, top_p, top_k} bila request tidak menyebut
        loop_guard: tuple | None = None,      # P7: (jendela, maks id unik) → hentikan generasi yang berputar
    ):
        self.info = model_info
        self.session_cache = SESSION_CACHE_BY_ENGINE.get(model_info.engine, False) if session_cache is None else session_cache
        self._sess: dict | None = None      # (lama, dipertahankan untuk kompatibilitas tes) — lihat _sessions
        self._sessions: "OrderedDict[tuple, dict]" = OrderedDict()   # 1.8.1.dev7: LRU sesi token-persis
        self.enable_thinking = enable_thinking
        self.gen_defaults = dict(gen_defaults or {})
        self.loop_guard = tuple(loop_guard) if loop_guard else None
        # urutan temperature: request → --temp (bila disetel) → default model → 0.6 (perilaku lama `serve`)
        self.default_temp = float(default_temp) if default_temp is not None else float(self.gen_defaults.get("temperature", 0.6))
        self.default_rep_pen = rep_penalty
        self.lock = _EngineLock(self._signal)

        bin_path = find_engine_binary(model_info.engine, repo_root)
        cmd = [
            str(bin_path),
            str(model_info.path),
            "--daemon",
            "--rep-penalty", str(rep_penalty),
            "--spec", str(max_spec),
            "--max-seq", str(max_seq),
            "--prefill-chunk", str(prefill_chunk if prefill_chunk is not None else default_prefill_chunk(model_info)),
        ]
        if top_k_moe > 0:
            cmd += ["--top-k", str(top_k_moe)]
        if load_state:
            cmd += ["--state", str(Path(load_state).expanduser().resolve())]
        for name, cpath, cscale in (cards or []):
            cmd += ["--card", f"{name}={Path(cpath).expanduser().resolve()}" + (f",{cscale}" if cscale else "")]
        for name, alpha in (merge or {}).items():
            cmd += ["--merge", f"{name}:{float(alpha)}"]
        self.cards = [c[0] for c in (cards or [])]
        self.merged = dict(merge or {})
        self.variant = (model_info.name, tuple(sorted(self.merged.items())))   # ModelPool menimpa (nama, set lebur)

        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
                                     env=engine_env(bin_path))
        ready_line = self.proc.stdout.readline()
        if not ready_line or '"ready":true' not in ready_line:
            self.close()
            raise RuntimeError(f"Engine `{bin_path.name}` failed to start: {ready_line!r}")

        meta = json.loads(ready_line)
        if meta.get("vision") and model_info.engine == "kisi":   # .kisi4 with its vision tower: the engine says so
            model_info.vision = True
        tdir = meta.get("model_dir") or str(model_info.path)
        self.tok = ResilientTokenizer(tdir, template=model_info.template)
        self.model_name = model_info.name
        self.arch = meta.get("arch", model_info.model_type)
        self.active_top_k = meta.get("top_k", top_k_moe)
        self.max_spec = meta.get("max_spec", max_spec)
        self.baked_toks = meta.get("baked_toks", 0)
        self.max_seq = int(meta.get("max_seq", max_seq))
        self.can_cancel = bool(meta.get("cancel", False))   # engine lama tanpa handler SIGUSR1 → jangan kirim sinyal
        self.can_yield = bool(meta.get("yield", False))     # SIGUSR2: berhenti + simpan state (preemption antar giliran)
        self.can_fork = bool(meta.get("fork", False))       # P6: best-of-k memakai ulang KV prompt
        self.max_branches = int(meta.get("branches", 0) or 0)   # P6b: best-of-k paralel (0 = tidak didukung)
        self.can_lockstep = bool(meta.get("lockstep", False))     # constrained decoding (response_format JSON)
        self.draft = bool(meta.get("draft", False))         # draft model DBagah aktif di engine ini
        self.step_ms = list(meta.get("step_ms") or [])      # biaya langkah decode M = 1, 2, 4, 8 (dasar keputusan batch)
        self.preempt = None                                 # kait dari ModelPool.session: .should() / .pause() → bool
        self._im_end = self.tok.token_id("<|im_end|>")
        self._sess_file = self._sess_disk_path()
        self._sess_disk_load()

    def _signal(self, sig) -> None:
        p = getattr(self, "proc", None)
        if p is not None and p.poll() is None:
            try:
                os.kill(p.pid, sig)
            except OSError:
                pass

    def rest(self, on: bool) -> None:
        """Istirahatkan engine selama model gambar bekerja; permintaan chat yang datang tetap membangunkannya."""
        self.lock.rest(on)

    def _cancel(self) -> None:
        """Hentikan generasi engine sekarang (stop sequence cocok / klien putus), bukan menunggu max_tokens."""
        if self.can_cancel and self.proc.poll() is None:
            try:
                os.kill(self.proc.pid, signal.SIGUSR1)
            except OSError:
                pass

    def _yield_engine(self) -> None:
        if self.proc.poll() is None:
            try:
                os.kill(self.proc.pid, signal.SIGUSR2)
            except OSError:
                pass

    def close(self) -> None:
        self._sess = None
        self._sess_lru().clear()
        if self.proc and self.proc.poll() is None:
            if isinstance(getattr(self, "lock", None), _EngineLock):
                self.rest(False)                   # proses yang berhenti tidak menerima SIGTERM
            try:
                self.proc.stdin.close()
                self.proc.terminate()
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()

    def bake_system_prompt(self, system_text: str, out_path: str | None = None) -> dict:
        prompt_ids = self.tok.encode_raw(f"<|im_start|>system\n{system_text}<|im_end|>\n")
        payload: dict = {"cmd": "bake", "prompt_ids": prompt_ids}
        if out_path:
            payload["path"] = str(Path(out_path).expanduser().resolve())
        with self.lock:
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            if not line:
                return {"baked": False, "error": "engine berhenti"}
            res = json.loads(line)
            if res.get("baked"):
                self.baked_toks = int(res.get("tokens", 0))
            return res

    def clear_state(self) -> dict:
        """Hapus snapshot system prompt di RAM GPU (hasil bake/auto-bake) + cache percakapan."""
        with self.lock:
            self.proc.stdin.write(json.dumps({"cmd": "clear_state"}) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            if not line:
                return {"cleared": False, "error": "engine berhenti"}
            res = json.loads(line)
            if res.get("cleared"):
                self.baked_toks = 0
                self._sess = None
                self._sess_lru().clear()
            return res

    def _payload(self, prompt_ids, prefix_len=0, max_tokens=512, temperature=None, top_p=None, top_k=None, min_p=None,
                 rep_penalty=None, seed=None, ckpt_at=None, images=None, snap_end=False, audio=None, audio_pad_id=None,
                 cards=None, fork=False):
        """Payload engine untuk satu generasi (dipakai stream_prompt_ids dan best-of-k paralel). Kembali (payload, None)
        atau (None, pesan galat)."""
        # Sesuaikan max_tokens dengan sisa konteks (seperti API OpenAI): percakapan panjang tidak gagal hanya
        # karena max_tokens default terlalu besar. Gagal hanya bila prompt sendiri tidak muat.
        room = int(getattr(self, "max_seq", 1 << 30)) - len(prompt_ids) - 9
        if room < 1:
            return None, (f"Percakapan ({len(prompt_ids)} token) melebihi konteks maksimal engine ({self.max_seq} token). "
                          "Mulai percakapan baru, atau jalankan server dengan --max-seq lebih besar (mis. 32768).")
        max_tokens = max(1, min(int(max_tokens), room))
        temp = self.default_temp if temperature is None else float(temperature)
        gd = getattr(self, "gen_defaults", None) or {}
        top_p = float(gd.get("top_p", 0.95)) if top_p is None else float(top_p)
        top_k = int(gd.get("top_k", 40)) if top_k is None else int(top_k)
        min_p = float(gd.get("min_p", 0.05)) if min_p is None else float(min_p)
        rp = self.default_rep_pen if rep_penalty is None else float(rep_penalty)
        payload: dict = {
            "prompt_ids": prompt_ids,
            "prefix_len": prefix_len,
            "max_tokens": max_tokens,
            "temperature": temp,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "rep_penalty": rp,
        }
        if seed is not None:
            payload["seed"] = int(seed)
        if ckpt_at is not None:
            payload["ckpt_at"] = int(ckpt_at)
        if images:
            payload["images"] = list(images)
        if audio:   # 1.8.5.dev7: STT — engine transformer memperluas satu <|audio_pad|> menjadi N token encoder
            payload["audio"] = str(audio)
            if audio_pad_id is not None:
                payload["audio_pad_id"] = int(audio_pad_id)
        if snap_end:
            payload["snap_end"] = True   # engine qwen35: simpan state akhir giliran ke LRU checkpoint (engine lain mengabaikan)
        if cards:
            payload["cards"] = {str(k): float(v) for k, v in cards.items()}   # kartu aktif + alpha (engine transformer)
        if fork and getattr(self, "can_fork", False):
            payload["fork"] = True   # P6: kandidat best-of-k ke-2.. — engine memakai ulang KV prompt (proses ulang 1 token)

        return payload, None

    def stream_prompt_ids(
        self,
        prompt_ids: list[int],
        prefix_len: int = 0,
        max_tokens: int = 512,
        temperature: float | None = None,
        top_p: float | None = None,       # None → default model (gen_defaults) → 0.95 / 40 / 0.05 seperti sebelumnya
        top_k: int | None = None,
        min_p: float | None = None,
        rep_penalty: float | None = None,
        seed: int | None = None,
        stop: list[str] | None = None,
        ckpt_at: int | None = None,
        images: list[str] | None = None,
        snap_end: bool = False,
        audio: str | None = None,
        audio_pad_id: int | None = None,
        cards: dict | None = None,
        fork: bool = False,
    ):
        payload, err = self._payload(prompt_ids, prefix_len, max_tokens, temperature, top_p, top_k, min_p, rep_penalty,
                                     seed, ckpt_at, images, snap_end, audio, audio_pad_id, cards, fork)
        if err:
            yield {"error": err}
            return
        max_tokens, rp = payload["max_tokens"], payload["rep_penalty"]
        guard = getattr(self, "loop_guard", None)   # (jendela, maks unik): greedy maupun sampling
        loop_hit = False

        stop_seqs = [s for s in (stop or []) if s]
        # Preemption: hanya bila hasilnya tidak bergantung pada titik sela — tanpa seed (determinisme), tanpa gambar/audio
        # (tanpa snapshot), tanpa repetition penalty (riwayat penalti engine per request).
        hook = getattr(self, "preempt", None)
        can_preempt = bool(hook and getattr(self, "can_yield", False) and seed is None and not images and not audio
                           and abs(rp - 1.0) < 1e-4)
        max_total, prompt0, pauses, paused_ms = max_tokens, list(prompt_ids), 0, 0.0

        self.lock.acquire()
        locked = [True]          # dilepas selama jeda preemption: giliran lain memakai pipa engine yang sama
        try:
            if self.proc.poll() is not None:
                yield {"error": "engine tidak berjalan"}
                return
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()
            raw_ids: list[int] = []
            dec = StreamDecoder(self.tok)
            stopper = StopFilter(stop_seqs)
            chan = InklingChannels(self.tok, bool(getattr(self, "enable_thinking", False))) \
                if getattr(getattr(self, "info", None), "engine", None) == "inkling" else None
            stopped_early = False
            finished = False
            yielding = False
            try:
                while True:
                    if can_preempt and not yielding and not stopped_early and raw_ids and hook.should():
                        yielding = True
                        self._yield_engine()
                    line = self.proc.stdout.readline()
                    if not line:
                        finished = True
                        yield {"error": "engine berhenti di tengah generasi"}
                        break
                    obj = json.loads(line)
                    if "tok" in obj:
                        tid = int(obj["tok"])
                        raw_ids.append(tid)
                        if stopped_early or tid in self.tok.eos_ids:
                            continue
                        if chan is not None:
                            pre, keep = chan.feed(tid)
                            if pre:
                                out, hit = stopper.feed(pre)
                                if out:
                                    yield {"delta": out}
                                if hit:
                                    stopped_early = True
                                    self._cancel()
                                    continue
                            if not keep:
                                continue
                        out, hit = stopper.feed(dec.push(tid))
                        if out:
                            yield {"delta": out}
                        if hit:
                            stopped_early = True
                            self._cancel()
                        elif guard and len(raw_ids) >= guard[0] and len(set(raw_ids[-guard[0]:])) <= guard[1]:
                            # P7 pengaman loop: jendela terakhir hanya berisi ≤ guard[1] id berbeda → jawaban berputar
                            stopped_early = loop_hit = True
                            self._cancel()
                    elif obj.get("done"):
                        finished = True
                        if obj.get("error"):
                            yield {"error": obj["error"]}
                            break
                        if yielding and obj.get("cancelled") and not stopped_early and raw_ids \
                                and raw_ids[-1] not in self.tok.eos_ids and len(raw_ids) < max_total:
                            # Disela: engine sudah menyimpan state (prompt + raw[:-1]). Lepas engine, tunggu giliran,
                            # lalu lanjutkan dengan prompt + semua token yang sudah keluar → restore + prefill 1 token.
                            t_p = time.monotonic()
                            self.lock.release()
                            locked[0] = False
                            same = hook.pause()          # bisa melempar gate.Cancelled (klien putus selama jeda)
                            self.lock.acquire()
                            locked[0] = True
                            paused_ms += (time.monotonic() - t_p) * 1000.0
                            pauses += 1
                            yielding = False
                            if not same or self.proc.poll() is not None:
                                yield {"error": "generasi terputus: model diganti selama jeda"}
                                break
                            payload["prompt_ids"] = prompt0 + raw_ids
                            payload["max_tokens"] = max_total - len(raw_ids)
                            payload.pop("ckpt_at", None)
                            self.proc.stdin.write(json.dumps(payload) + "\n")
                            self.proc.stdin.flush()
                            finished = False
                            continue
                        yielding = False
                        if not stopped_early:
                            tail = stopper.flush()
                            if tail:
                                yield {"delta": tail}
                        self.baked_toks = int(obj.get("baked_toks", self.baked_toks))
                        if pauses:   # statistik untuk seluruh jawaban, bukan hanya potongan terakhir
                            obj["prompt_toks"] = len(prompt0)
                            obj["tokens"] = max(0, len(raw_ids) - 1)
                            obj["preempted"], obj["paused_ms"] = pauses, round(paused_ms, 1)
                        obj["prompt_tokens"] = int(obj.get("prompt_toks", len(prompt_ids)))   # termasuk ekspansi token gambar
                        if loop_hit:
                            obj["loop_guard"] = True
                        obj["finish_reason"] = "stop" if stopped_early or (raw_ids and raw_ids[-1] in self.tok.eos_ids) \
                            else ("length" if len(raw_ids) >= max_total or obj.get("tokens", 0) + 1 >= max_tokens
                                  else "stop")
                        yield {"done": True, "stats": obj, "raw_ids": raw_ids, "stopped_early": stopped_early,
                               "stop_hit": stopper.hit}
                        break
            finally:
                # Klien putus / generator ditutup sebelum engine selesai: buang sisa output sampai baris "done".
                # Tanpa ini, token sisa terbaca oleh request BERIKUTNYA (respons tercampur).
                if not finished:
                    self._cancel()
                while not finished:
                    line = self.proc.stdout.readline()
                    if not line:
                        break
                    try:
                        if json.loads(line).get("done"):
                            break
                    except ValueError:
                        break
        finally:
            if locked[0]:
                self.lock.release()

    SESSION_LRU = 8   # percakapan yang diingat (id token persis); state GPU-nya di LRU checkpoint engine (snap_end)

    # ── Sesi token-persis di SSD (bersama BIHABA_CKPT_DIR / --ckpt-dir) ──────────────────────────────────────────
    # Snapshot akhir giliran sudah ditulis engine ke disk, tetapi setelah restart / ganti model peta teks → id token
    # persis (_sessions) hilang: riwayat di-render ulang dari teks (tanpa blok <think> kosong) → tidak cocok dengan
    # snapshot itu → lanjutan jatuh ke checkpoint grid (terukur 9B: 5.9 s untuk ±7.8k token). Dengan peta ini disimpan,
    # lanjutan setelah restart memakai id yang SAMA seperti di dalam satu proses → snapshot akhir giliran cocok.
    # Aman: engine tetap mencocokkan id token sendiri (snapshot hilang → prefill biasa dengan id yang sama). File hanya
    # dipakai bila sidik jari tokenizer + template + enable_thinking sama (model lain di path yang sama → id lain).
    # Isinya id token percakapan → file 0600 di folder 0700, sama seperti checkpoint engine. Sesi yang BERISI gambar tidak
    # disimpan (engine juga tidak menulis checkpoint disk untuk state bergambar); model ber-visi tanpa gambar tetap disimpan.
    SESS_DISK_V = 1

    def _sess_disk_fp(self) -> str:
        h = hashlib.sha256()
        tdir = Path(getattr(self.tok, "path", None) or self.info.path)
        for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "tokenizer.model"):
            f = tdir / name
            if f.exists():
                h.update(name.encode()); h.update(f.read_bytes())
        h.update(f"|{self.tok.template}|{bool(self.enable_thinking)}".encode())
        return h.hexdigest()

    def _sess_disk_path(self) -> Path | None:
        d = os.environ.get("BIHABA_CKPT_DIR")
        if not d or not self.session_cache or getattr(self.info, "engine", None) not in QWEN35_FAMILY:
            return None
        try:
            self._sess_fp = self._sess_disk_fp()
        except OSError:
            return None
        root = Path(d).expanduser() / "sessions"
        try:
            root.mkdir(parents=True, exist_ok=True, mode=0o700)
        except OSError:
            return None
        return root / (hashlib.sha256(str(Path(self.info.path).resolve()).encode()).hexdigest()[:16] + ".json")

    def _sess_disk_load(self) -> None:
        f = getattr(self, "_sess_file", None)
        if not f or not f.exists():
            return
        try:
            j = json.loads(f.read_text())
        except (OSError, ValueError):
            return
        if j.get("v") != self.SESS_DISK_V or j.get("fp") != getattr(self, "_sess_fp", None):
            return                                  # tokenizer/template lain → id tidak berlaku untuk model ini
        lru = self._sess_lru()
        for e in j.get("sessions", [])[-self.SESSION_LRU:]:
            try:
                key = [(str(r), str(t)) for r, t in e["key"]]
                csig = tuple((str(n), float(a)) for n, a in e.get("cards", []))
                lru[(csig, tuple(key))] = {"key": key, "cards": csig, "ids": [int(x) for x in e["ids"]],
                                           "prefix_len": int(e.get("prefix_len", 0)), "vision": bool(e.get("vision", False)),
                                           "has_img": False}
            except (KeyError, TypeError, ValueError):
                continue

    def _sess_disk_save(self) -> None:
        f = getattr(self, "_sess_file", None)
        if not f:
            return
        data = {"v": self.SESS_DISK_V, "fp": getattr(self, "_sess_fp", None),
                "sessions": [{"key": s["key"], "cards": list(s.get("cards", ())), "ids": s["ids"],
                              "prefix_len": s.get("prefix_len", 0), "vision": bool(s.get("vision"))}
                             for s in self._sess_lru().values() if not s.get("has_img")]}
        tmp = f.with_suffix(".tmp")
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as fh:
                json.dump(data, fh, separators=(",", ":"))
            os.replace(tmp, f)
        except OSError:
            pass

    def _sess_lru(self) -> "OrderedDict[tuple, dict]":
        lru = getattr(self, "_sessions", None)
        if lru is None:
            lru = self._sessions = OrderedDict()
        return lru

    def _session_prompt(self, messages: list[dict], key: list[tuple[str, str]], csig: tuple = ()):
        """Giliran lanjutan dari percakapan yang sama → id token PERSIS giliran lalu + ekor baru.

        1.8.1.dev7: bukan hanya percakapan terakhir — LRU beberapa percakapan (tab lain, pengguna lain). Kebenaran
        tidak bergantung pada cache: engine mencocokkan id token (state live / checkpoint akhir giliran); bila
        snapshot-nya sudah tergusur, engine mem-prefill biasa dengan id yang sama.

        Kenapa: state engine berisi token yang benar-benar diproses (termasuk blok <think></think> kosong
        dari template qwen35 dan tokenisasi jawaban apa adanya). Merender ulang riwayat sebagai teks
        menghasilkan token berbeda di titik itu → cache live engine selalu gagal → seluruh riwayat
        di-prefill ulang tiap giliran. Dengan id persis, engine hanya memproses pesan baru."""
        lru = self._sess_lru()
        best = None
        for k, s in lru.items():
            n = len(s["key"])
            if s.get("cards", ()) != csig:       # set kartu + α beda → state engine beda (kunci sesi P5)
                continue
            if len(key) > n and key[:n] == s["key"] and (best is None or n > len(best[1]["key"])):
                best = (k, s)
        if best is None:
            return None
        k, s = best
        lru.move_to_end(k)
        # Jinja (paket modular): giliran user/assistant biasa dirender identik dengan ChatML (sesi tanpa tools saja)
        tpl = "chatml" if self.tok.template == "jinja" else self.tok.template
        _, tail = format_messages(messages[len(s["key"]):], template=tpl,
                                  enable_thinking=self.enable_thinking, vision=s.get("vision", False))
        return s["ids"] + self.tok.encode_raw("\n" + tail), s["prefix_len"], k

    def complete_n(self, messages: list[dict], n: int, **kwargs) -> list[dict]:
        """P6 best-of-k: n kandidat untuk satu prompt — berurutan, kandidat ke-2.. memakai ulang KV prompt ('fork').
        Seed: request ber-seed s → s, s+1, … (bisa diulang); tanpa seed → acak per kandidat. Kembali: list
        {"text", "stats"} atau {"error"} (berhenti di kandidat pertama yang gagal). Server TIDAK menjalankan kode
        kandidat (kesepakatan best_of_check): pemilihan/pengecekan di klien atau proses ber-sandbox di luar server."""
        if n > 1 and n <= int(getattr(self, "max_branches", 0) or 0) and BRANCH_PARALLEL:
            res = self._complete_branches(messages, n, **kwargs)
            if res is not None:
                return res
        out = []
        seed = kwargs.pop("seed", None)
        for i in range(n):
            kw = dict(kwargs, seed=(int(seed) + i) if seed is not None else None, fork=i > 0)
            parts, st = [], {}
            for ev in self.stream_tokens(messages, **kw):
                if "delta" in ev:
                    parts.append(ev["delta"])
                elif "error" in ev:
                    out.append({"error": ev["error"]})
                    return out
                elif "stats" in ev:
                    st = ev["stats"]
            out.append({"text": "".join(parts), "stats": st})
        return out

    def _complete_branches(self, messages: list[dict], n: int, **kwargs):
        """P6b: n kandidat dalam SATU generasi engine (cabang paralel; langkah decode M = cabang hidup). None → pemanggil
        memakai jalur berurutan (gambar, repetition penalty, memori cabang tidak cukup). Stop sequence / pengaman loop /
        EOS per cabang ditangani di sini; engine tetap melangkah untuk cabang itu sampai EOS/max (tanpa sinyal per
        cabang), keluarannya diabaikan."""
        if collect_image_refs(messages) or kwargs.get("json_mode"):
            return None                    # gambar / response_format JSON → jalur berurutan
        rep = kwargs.get("rep_penalty")
        if (self.default_rep_pen if rep is None else float(rep)) > 1.0001:
            return None
        prompt_ids, prefix_len = self.tok.format_chat_with_prefix(messages, enable_thinking=self.enable_thinking)
        stop_seqs = [x for x in (kwargs.get("stop") or []) if x]
        payload, err = self._payload(prompt_ids, prefix_len, kwargs.get("max_tokens", 512), kwargs.get("temperature"),
                                     kwargs.get("top_p"), kwargs.get("top_k"), kwargs.get("min_p"), rep,
                                     kwargs.get("seed"), cards=kwargs.get("cards"))
        if err:
            return [{"error": err}]
        payload["branches"] = int(n)
        guard = getattr(self, "loop_guard", None)
        decs = [StreamDecoder(self.tok) for _ in range(n)]
        stops = [StopFilter(stop_seqs) for _ in range(n)]
        raw: list[list[int]] = [[] for _ in range(n)]
        text: list[list[str]] = [[] for _ in range(n)]
        ended = [None] * n                 # None = masih jalan; "eos" | "stop" | "loop"
        with self.lock:
            if self.proc.poll() is not None:
                return [{"error": "engine tidak berjalan"}]
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()
            done = None
            while done is None:
                line = self.proc.stdout.readline()
                if not line:
                    return [{"error": "engine berhenti di tengah generasi"}]
                obj = json.loads(line)
                if "tok" in obj:
                    b, tid = int(obj.get("b", 0)), int(obj["tok"])
                    if not 0 <= b < n or ended[b]:
                        continue
                    raw[b].append(tid)
                    if tid in self.tok.eos_ids:
                        ended[b] = "eos"
                        continue
                    out, hit = stops[b].feed(decs[b].push(tid))
                    if out:
                        text[b].append(out)
                    if hit:
                        ended[b] = "stop"
                    elif guard and len(raw[b]) >= guard[0] and len(set(raw[b][-guard[0]:])) <= guard[1]:
                        ended[b] = "loop"
                elif obj.get("done"):
                    done = obj
        if done.get("error") == "branches_unavailable":
            return None                    # prompt sudah di KV engine → jalur berurutan memakai ulang lewat 'fork'
        if done.get("error"):
            return [{"error": done["error"]}]
        res = []
        mt = int(payload["max_tokens"])
        for b in range(n):
            if not ended[b]:
                tail = stops[b].flush()
                if tail:
                    text[b].append(tail)
            fin = "length" if not ended[b] and len(raw[b]) >= mt else "stop"
            st = {"tokens": max(0, len(raw[b]) - 1), "tps": done.get("tps"), "prefill_ms": done.get("prefill_ms") if b == 0 else 0.0,
                  "reused": done.get("reused"), "prompt_tokens": int(done.get("prompt_toks", len(prompt_ids))),
                  "finish_reason": fin, "branches": n, "steps": done.get("steps"), "ms": done.get("ms")}
            if ended[b] == "loop":
                st["loop_guard"] = True
            res.append({"text": "".join(text[b]), "stats": st})
        return res

    def _stream_json(self, messages: list[dict], matcher=None, prompt=None, **kwargs):
        """response_format json_object: engine mengirim top-64 kandidat per langkah, automaton JSON (jsonmode) memilih
        yang sah ({"allow"}), memaksa karakter struktural bila tak ada ({"force"}), dan berhenti saat objek tingkat atas
        tertutup. Sisa anggaran token ≤ panjang penutup → penutup dipaksa, jadi hasilnya JSON valid selama max_tokens
        cukup untuk menutupnya. Tanpa spekulasi/pipa/sesi; preemption tidak dipakai (generasi biasanya pendek)."""
        from .jsonmode import JsonPrefix
        if not getattr(self, "can_lockstep", False):
            yield {"error": "response_format JSON belum didukung engine model ini"}
            return
        if collect_image_refs(messages):
            yield {"error": "response_format JSON belum didukung untuk pesan bergambar"}
            return
        if prompt is None:
            prompt_ids, prefix_len = self.tok.format_chat_with_prefix(messages, enable_thinking=self.enable_thinking)
        else:                                          # tools: prompt (+ awalan <tool_call> paksa) dari stream_tokens
            prompt_ids, prefix_len = prompt
        payload, err = self._payload(prompt_ids, prefix_len, kwargs.get("max_tokens", 512), kwargs.get("temperature"),
                                     kwargs.get("top_p"), kwargs.get("top_k"), kwargs.get("min_p"), 1.0,
                                     kwargs.get("seed"), cards=kwargs.get("cards"))
        if err:
            yield {"error": err}
            return
        payload["lockstep"] = True
        mt = int(payload["max_tokens"])
        js, dec, n_tok = (matcher or JsonPrefix()), StreamDecoder(self.tok), 0
        whole = getattr(js, "whole", False)            # tools: paksa token pertama dari SELURUH penutup (tag spesial)
        piece_cache: dict[int, str] = getattr(self, "_piece_cache", None) or {}
        self._piece_cache = piece_cache
        eos = set(self.tok.eos_ids)
        greedy = (self.default_temp if kwargs.get("temperature") is None else float(kwargs["temperature"])) <= 1e-4

        def piece(t: int) -> str:
            p = piece_cache.get(t)
            if p is None:
                p = piece_cache[t] = self.tok.decode([t])
            return p

        def tok_id(ch: str) -> int:
            ids = self.tok.encode_raw(ch)
            return int(ids[0])

        with self.lock:
            if self.proc.poll() is not None:
                yield {"error": "engine tidak berjalan"}
                return
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    yield {"error": "engine berhenti di tengah generasi"}
                    return
                obj = json.loads(line)
                if "cand" in obj:
                    if js.done:
                        reply = {"stop": True}
                    else:
                        close = js.closing()
                        if mt - n_tok <= len(close) + 1:          # anggaran hampir habis → tutup dokumen
                            reply = {"force": tok_id(close if whole else close[0])}
                        else:
                            allow = []
                            for i, t in enumerate(obj["cand"]):
                                if t in eos:
                                    continue
                                p = piece(int(t))
                                if p and js.clone().feed(p):
                                    allow.append(i)
                                    if greedy:
                                        break                      # engine memilih yang sah tertinggi
                            reply = {"allow": allow} if allow else {"force": tok_id(js.force_char())}
                    self.proc.stdin.write(json.dumps(reply) + "\n")
                    self.proc.stdin.flush()
                elif "tok" in obj:
                    t = int(obj["tok"])
                    n_tok += 1
                    js.feed(piece(t))
                    out = dec.push(t)
                    if out:
                        yield {"delta": out}
                elif obj.get("done"):
                    tail = dec.flush() if hasattr(dec, "flush") else ""
                    if tail:
                        yield {"delta": tail}
                    obj["finish_reason"] = "stop" if js.done else "length"
                    obj["tool_call_valid" if matcher is not None else "json_valid"] = js.done
                    obj["prompt_tokens"] = int(obj.get("prompt_toks", len(prompt_ids)))
                    yield {"done": True, "stats": obj}
                    return

    MAX_TOOL_SEGMENTS = 8

    def _stream_tools_auto(self, prompt_ids: list[int], prefix_len: int, tools: list, kwargs: dict):
        """tool_choice auto: teks memakai decode biasa (spekulasi); begitu model menulis <tool_call>, generasi berhenti di
        tag itu dan isinya dilanjutkan lewat lockstep (ToolCallPrefix: nama ∈ tools, argumen objek JSON, penutup persis
        template) → tiap tool call yang dimulai model selalu valid. Setelah tag tertutup, decode biasa lanjut (panggilan
        paralel / teks sesudahnya). Tiap segmen = request engine baru dengan prompt + semua yang sudah keluar (engine
        memakai ulang KV awalan yang sama). Statistik akhir: token dijumlah, prompt_tokens = prompt asli."""
        from .tools import CALL_LEAD, ToolCallPrefix
        names = [t["function"]["name"] for t in tools]
        user_stop = [x for x in (kwargs.get("stop") or []) if x]
        budget = int(kwargs.get("max_tokens", 512) or 512)
        kw = {k: v for k, v in kwargs.items() if k not in ("stop", "max_tokens", "fork")}
        ids, used, calls, last = list(prompt_ids), 0, 0, {}
        while used < budget:
            text, done = [], {}
            for ev in self.stream_prompt_ids(ids, prefix_len=prefix_len, max_tokens=budget - used,
                                             stop=user_stop + ["<tool_call>"], **kw):
                if "delta" in ev:
                    text.append(ev["delta"])
                    yield ev
                elif "error" in ev:
                    yield ev
                    return
                elif ev.get("done"):
                    done = ev
            st = done.get("stats") or {}
            used += int(st.get("tokens", 0) or 0) + 1
            last = st
            if done.get("stop_hit") != "<tool_call>" or calls >= self.MAX_TOOL_SEGMENTS or used >= budget:
                break
            yield {"delta": "<tool_call>"}
            ids = ids + self.tok.encode_raw("".join(text) + "<tool_call>")
            body, cst = [], {}
            for ev in self._stream_json([], matcher=ToolCallPrefix(names, lead=CALL_LEAD), prompt=(ids, prefix_len),
                                        max_tokens=budget - used, **{k: v for k, v in kw.items() if k != "images"}):
                if "delta" in ev:
                    body.append(ev["delta"])
                    yield ev
                elif "error" in ev:
                    yield ev
                    return
                elif ev.get("done"):
                    cst = ev.get("stats") or {}
            used += int(cst.get("tokens", 0) or 0)
            calls += 1
            last = cst
            ids = ids + self.tok.encode_raw("".join(body))
            if not cst.get("tool_call_valid"):
                break
        out = dict(last)
        out["tokens"], out["prompt_tokens"], out["tool_segments"] = max(0, used - 1), len(prompt_ids), calls
        out["finish_reason"] = "length" if used >= budget else "stop"
        yield {"done": True, "stats": out}

    def stream_tokens(self, messages: list[dict], **kwargs):
        if kwargs.pop("json_mode", False):              # response_format json_object → jalur constrained
            kwargs.pop("fork", None); kwargs.pop("stop", None)
            yield from self._stream_json(messages, **kwargs)
            return
        tools = kwargs.pop("tools", None)
        force = kwargs.pop("tool_force", None) or ""
        if force and getattr(getattr(self, "info", None), "engine", None) == "inkling":
            yield {"error": "tool_choice 'required' / fungsi tertentu belum didukung untuk Inkling 2 (pakai 'auto')"}
            return
        chatml = self.tok.template != "llama3" and self._im_end is not None
        # vision: gambar → tanpa cache sesi & checkpoint (token pad sama untuk gambar berbeda); engine mengekspansi pad.
        try:
            refs = collect_image_refs(messages)
            if refs and not getattr(getattr(self, "info", None), "vision", False):
                raise ValueError(f"model {getattr(self.info, 'name', '?')} tidak mendukung gambar")
            images = [materialize_image(r, allow_local=getattr(self, "allow_local_images", False)) for r in refs]
        except ValueError as exc:
            yield {"error": str(exc)}
            return
        if images:
            kwargs["images"] = images
        use_sess = (self.session_cache and chatml and not self.enable_thinking and not tools and not force
                    and not any(m.get("role") == "tool" or m.get("tool_calls") for m in messages))
        key = _msg_key(messages) if use_sess else []
        csig = tuple(sorted((str(k), float(v)) for k, v in (kwargs.get("cards") or {}).items()))
        hit = self._session_prompt(messages, key, csig) if use_sess else None
        if hit:
            prompt_ids, prefix_len, hit_key = hit
        else:
            fmt_kw = {"vision": True} if images else {}
            if tools:
                fmt_kw["tools"] = tools
            try:
                prompt_ids, prefix_len = self.tok.format_chat_with_prefix(messages, enable_thinking=self.enable_thinking,
                                                                          **fmt_kw)
            except Exception as exc:                       # template Jinja: raise_exception / input tidak cocok
                yield {"error": f"chat template: {exc}"}
                return
            if force:                                      # tool_choice wajib/bernama: awal <tool_call> dipaksakan
                prompt_ids = prompt_ids + self.tok.encode_raw(force)
                yield {"delta": force}
                if getattr(self, "can_lockstep", False) and not images and tools:
                    # sisa tool call di-constrain (nama ∈ tools, argumen objek JSON, penutup persis template)
                    from .tools import ToolCallPrefix
                    names = None if force.endswith('"arguments": ') else [t["function"]["name"] for t in tools]
                    kwargs.pop("fork", None); kwargs.pop("stop", None)
                    yield from self._stream_json(messages, matcher=ToolCallPrefix(names),
                                                 prompt=(prompt_ids, prefix_len), **kwargs)
                    return
            elif tools and getattr(self, "can_lockstep", False) and not images:
                yield from self._stream_tools_auto(prompt_ids, prefix_len, tools, kwargs)
                return
        ck = None
        if not hit and not images and chatml and getattr(getattr(self, "info", None), "engine", None) in QWEN35_FAMILY:
            if getattr(self, "_asst_hdr", None) is None:
                self._asst_hdr = self.tok.encode_raw("<|im_start|>assistant\n")
            ck = ckpt_point(prompt_ids, self._asst_hdr)
        if ck is not None:
            kwargs["ckpt_at"] = ck
        if use_sess and not images and getattr(getattr(self, "info", None), "engine", None) in QWEN35_FAMILY:
            kwargs["snap_end"] = True
        self._sess = None
        text: list[str] = []
        for ev in self.stream_prompt_ids(prompt_ids, prefix_len=prefix_len, **kwargs):
            if "delta" in ev:
                text.append(ev["delta"])
            elif ev.get("done") and use_sess and not ev.get("stopped_early"):
                raw = list(ev.get("raw_ids") or [])
                if raw and raw[-1] in self.tok.eos_ids:
                    raw = raw[:-1]
                # Engine menyimpan prompt + raw[:-1] (token terakhir belum jadi input). Giliran berikut diawali
                # <|im_end|> → id sesi = prompt + raw + <|im_end|>, selalu memuat state engine sebagai prefix.
                new = {"key": key + [("assistant", _norm_assistant("".join(text)))], "cards": csig,
                       "ids": prompt_ids + raw + [self._im_end], "prefix_len": prefix_len,
                       "vision": bool(images) or bool(getattr(self, "info", None) and self.info.vision),
                       "has_img": bool(images)}
                lru = self._sess_lru()
                if hit:
                    lru.pop(hit_key, None)          # giliran lama percakapan ini sudah tergantikan
                lk = (csig, tuple(new["key"]))
                lru[lk] = new
                lru.move_to_end(lk)
                while len(lru) > self.SESSION_LRU:
                    lru.popitem(last=False)
                self._sess = new
                if not new["has_img"]:
                    self._sess_disk_save()      # setelah "done" (tidak menambah TTFT); selamat dari restart / ganti model
            if "stats" in ev:
                ev["stats"]["session_hit"] = bool(hit)
            yield ev


def model_bytes(info: ModelInfo | None) -> int:
    """Perkiraan memori model = ukuran *.safetensors di folder model (mmap zero-copy: bobot = ukuran file)."""
    if info is None:
        return 0
    try:
        p = Path(info.path)
        if p.is_file():                                   # KISI: one file (shards are not supported by the engine yet)
            return p.stat().st_size
        return sum(f.stat().st_size for f in p.glob("*.safetensors"))
    except OSError:
        return 0


def system_ram_bytes() -> int:
    try:
        return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip())
    except (OSError, ValueError):
        return 0


# P7 (disepakati dengan percakapan modular): default sampling paket Bihaba Modular bila generation_config.json tidak
# menyebutnya, dan pengaman loop. Model lain TIDAK diubah (default lama tetap: 0.6 / 0.95 / 40 / 0.05, tanpa pengaman).
MODULAR_SAMPLING = {"temperature": 0.8, "top_p": 0.8, "top_k": 20}
BRANCH_PARALLEL = os.environ.get("BIHABA_BRANCHES", "1") != "0"   # P6b: 0 → best-of-k selalu berurutan (pembanding)
LOOP_GUARD_MODULAR = (48, 4)


def model_gen_defaults(info) -> dict:
    """Default sampling per model: hanya untuk paket Bihaba Modular — generation_config.json, dilengkapi MODULAR_SAMPLING."""
    if not getattr(info, "modular", False):
        return {}
    out = {}
    try:
        gc = json.loads((Path(info.path) / "generation_config.json").read_text())
    except (OSError, ValueError):
        gc = {}
    for k, cast in (("temperature", float), ("top_p", float), ("top_k", int), ("min_p", float)):
        v = gc.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = cast(v)
    for k, v in MODULAR_SAMPLING.items():
        out.setdefault(k, v)
    return out


class _Preempt:
    """Kait preemption untuk satu sesi: should() per token; pause() melepas engine (gen_lock + gerbang), menunggu
    giliran lagi, lalu mengambilnya kembali. Kembali False bila model aktif berganti selama jeda."""

    def __init__(self, pool, tk, d, cancelled, held):
        self.pool, self.tk, self.d, self.cancelled, self.held = pool, tk, d, cancelled, held

    def should(self) -> bool:
        return self.pool.gate.should_yield(self.tk)

    def pause(self) -> bool:
        self.pool.gen_lock.release()
        self.held[0] = False
        self.pool.gate.resume_wait(self.tk, self.cancelled)      # Cancelled → slot & gen_lock tidak dipegang
        self.pool.gen_lock.acquire()
        self.held[0] = True
        return self.pool.active is self.d


def image_class(spec: str):
    """Kelas pipeline untuk folder --image-model."""
    from .krea import KreaPipeline, is_krea
    from .mage import MagePipeline
    return KreaPipeline if is_krea(spec) else MagePipeline


class ModelPool:
    """Manages active EngineDaemon + supports instant hot-swap when --models-dir is enabled.

    1.8.5 (registri layanan): slot per kemampuan — "chat" (LLM + vision, selalu dimuat) dan "stt" (dimuat saat
    dipakai, dilepas setelah idle_unload_s tanpa permintaan). Sebelum memuat slot opsional, total ukuran model
    dicek terhadap mem_budget (default 75% RAM): lebih baik menolak dengan pesan jelas daripada macOS swap."""

    def __init__(
        self,
        repo_root: Path,
        default_model: str | None = None,
        models_dir: str | None = None,
        asr_model: str | None = None,
        tts_model: str | None = None,
        cards_dir: str | None = None,
        **daemon_kwargs,
    ):
        self.repo_root = repo_root
        # 1.8.6.dev2 (P5): kartu Bihaba Modular per model: {"root", "loaded": {nama: (path, skala|None)},
        # "merge": {nama: α}, "warnings": [...]}. Folder kartu yang diizinkan: --cards-dir, selain itu <model>/cards.
        self.cards_dir = Path(cards_dir).expanduser().resolve() if cards_dir else None
        self.card_state: dict[str, dict] = {}
        self.daemon_kwargs = daemon_kwargs
        self.pool_lock = threading.Lock()
        # Satu engine = satu GPU stream. Lock ini dipegang selama swap DAN selama satu request penuh, sehingga
        # hot-swap tidak bisa menutup daemon yang sedang dipakai request lain (race di versi lama).
        self.gen_lock = threading.RLock()
        from .gate import EngineGate
        self.gate = EngineGate()          # antrean adil berprioritas di depan gen_lock (batas, timeout, 429/503)
        self.catalog: dict[str, ModelInfo] = {}
        self.active: EngineDaemon | None = None
        self.total_requests = 0
        self.started_at = time.time()

        # 1.8.5.dev7: model speech-to-text tidak ikut katalog chat; dilayani AsrService terpisah (/v1/audio/transcriptions)
        self.asr_catalog: dict[str, ModelInfo] = {}
        self.asr = None
        self.asr_lock = threading.Lock()
        self.asr_max_seq = 16384
        self.asr_last_used = 0.0
        self.tts_spec = tts_model           # "system" atau folder model TTS (adapter dari tts.make_backend)
        self.tts_catalog: dict[str, str] = {}   # nama → spec: folder TTS di --models-dir, --tts-model, "system" (macOS)
        self.tts = None
        self.tts_lock = threading.Lock()
        self.idle_unload_s = 15 * 60          # 0 = tidak pernah dilepas otomatis
        self.mem_budget = int(system_ram_bytes() * 0.75)   # 0 = tanpa batas (RAM tidak terbaca)
        self._stop = threading.Event()
        if models_dir:
            for name, info in scan_models_dir(models_dir).items():
                (self.asr_catalog if getattr(info, "asr", False) else self.catalog)[name] = info
        self._init_tts_catalog(models_dir, tts_model)
        if asr_model:
            ai = detect_model(asr_model)
            if not getattr(ai, "asr", False):
                raise ValueError(f"--asr-model {ai.name} bukan model speech-to-text (Qwen3-ASR)")
            self.asr_catalog = {ai.name: ai, **{k: v for k, v in self.asr_catalog.items() if k != ai.name}}
        if default_model:
            info = detect_model(default_model)
            if getattr(info, "asr", False):
                raise ValueError(f"{info.name} adalah model speech-to-text; pakai --asr-model, bukan --model")
            self.catalog[info.name] = info
            self.active = self._spawn(info, merged=False)
        elif self.catalog:
            first_info = next(iter(self.catalog.values()))
            self.active = self._spawn(first_info, merged=False)
        else:
            raise ValueError("Provide either --model <path> or --models-dir <dir> with compatible models.")

    def _init_tts_catalog(self, models_dir: str | None, tts_model: str | None) -> None:
        """Katalog TTS: --tts-model lebih dulu, lalu folder TTS yang dikenali di --models-dir, lalu "system" (suara
        macOS). Tanpa --tts-model, folder TTS pertama di --models-dir menjadi pilihan awal (seperti STT)."""
        from .tts import detect_tts_family
        cat: dict[str, str] = {}
        if tts_model and tts_model not in ("system", "say", "macos"):
            p = Path(tts_model).expanduser()
            cat[p.name] = str(p)
        if models_dir:
            try:
                subs = sorted(Path(models_dir).expanduser().iterdir())
            except OSError:
                subs = []
            for sub in subs:
                if sub.is_dir() and sub.name not in cat and detect_tts_family(sub):
                    cat[sub.name] = str(sub)
        if shutil.which("say") or tts_model in ("system", "say", "macos"):
            cat["system"] = "system"
        self.tts_catalog = cat
        if not self.tts_spec:
            self.tts_spec = next((v for v in cat.values() if v != "system"), None)

    def tts_name(self) -> str | None:
        spec = getattr(self, "tts_spec", None)
        if not spec:
            return None
        for k, v in (getattr(self, "tts_catalog", None) or {}).items():
            if v == spec:
                return k
        return "system" if spec in ("system", "say", "macos") else Path(spec).name

    def select_tts(self, name: str) -> None:
        """Pilih model TTS dari katalog. Model lain yang sedang dimuat dilepas dulu (tidak saat sedang dipakai)."""
        from .tts import TtsError
        cat = getattr(self, "tts_catalog", None) or {}
        if name not in cat:
            raise TtsError(f"model text-to-speech {name!r} tidak ada (tersedia: {', '.join(cat) or '-'})")
        with self.tts_lock:
            if cat[name] == self.tts_spec:
                return
            svc = self.tts
            if svc is not None and (getattr(svc, "users", 0) or svc.lock.locked()):
                raise TtsError("text-to-speech sedang dipakai (asisten suara / sintesis berjalan); coba lagi nanti")
            self.tts, self.tts_spec = None, cat[name]
        if svc is not None:
            with svc.lock:
                svc.close()
            print(f"▸ Text-to-speech {svc.name} dilepas (ganti ke {name})", flush=True)

    def select_asr(self, name: str) -> None:
        """Pilih model STT dari katalog; yang sedang dimuat dilepas dulu (tidak selama ada sesi live)."""
        from .asr import AsrError
        if name not in self.asr_catalog:
            raise AsrError(f"model speech-to-text {name!r} tidak ada (tersedia: {', '.join(self.asr_catalog) or '-'})")
        with self.asr_lock:
            svc = self.asr
            if svc is not None and svc.info.name != name and (getattr(svc, "users", 0) or svc.lock.locked()):
                raise AsrError("speech-to-text sedang dipakai (sesi live / transkripsi berjalan); coba lagi nanti")
            if svc is not None and svc.info.name != name:
                self.asr = None
            else:
                svc = None
            self.asr_catalog = {name: self.asr_catalog[name], **{k: v for k, v in self.asr_catalog.items() if k != name}}
        if svc is not None:
            with svc.lock:
                svc.close()
            print(f"▸ Model speech-to-text {svc.info.name} dilepas (ganti ke {name})", flush=True)

    def get_asr(self):
        """AsrService untuk model ASR pertama di katalog; dibuat saat dipakai pertama kali. None bila tidak ada."""
        from .asr import AsrError, AsrService
        with self.asr_lock:
            if self.asr is None and self.asr_catalog:
                info = next(iter(self.asr_catalog.values()))
                need, used = model_bytes(info), model_bytes(self.active.info if self.active else None)
                if self.mem_budget and used + need > self.mem_budget:
                    raise AsrError(f"memori tidak cukup untuk {info.name}: chat {used / 2**30:.1f} GB + STT "
                                   f"{need / 2**30:.1f} GB > anggaran {self.mem_budget / 2**30:.1f} GB "
                                   "(--mem-budget-gb, atau pakai model chat yang lebih kecil)")
                print(f"▸ Memuat model speech-to-text {info.name} ...", flush=True)
                self.asr = AsrService(info, self.repo_root, max_seq=self.asr_max_seq)
            self.asr_last_used = time.time()
            return self.asr

    def get_tts(self):
        """TtsService untuk --tts-model; dibuat saat dipakai pertama kali. None bila tidak dikonfigurasi."""
        from .tts import TtsService
        with self.tts_lock:
            if self.tts is None and self.tts_spec:
                print(f"▸ Memuat text-to-speech {self.tts_spec} ...", flush=True)
                self.tts = TtsService(self.tts_spec, getattr(self, "tts_python", None))
            if self.tts is not None:
                self.tts.last_used = time.time()
            return self.tts

    def get_image(self):
        """Pipeline untuk --image-model (Mage-Flow-Turbo atau Krea 2 Turbo); dibuat saat dipakai pertama. None bila tidak
        dikonfigurasi. MemoryError bila model gambar tidak muat di samping model chat (Krea 2: ±26 GB)."""
        spec = getattr(self, "image_spec", None)
        if not spec:
            return None
        if not hasattr(self, "image_lock"):
            self.image_lock = threading.Lock()
        with self.image_lock:
            if getattr(self, "image", None) is None:
                cls = image_class(spec)
                need, used = getattr(cls, "MEM_BYTES", 0), model_bytes(self.active.info if self.active else None)
                if need and self.mem_budget and used + need > self.mem_budget:
                    raise MemoryError(f"memori tidak cukup untuk model gambar: chat {used / 2**30:.1f} GB + gambar "
                                      f"{need / 2**30:.1f} GB > anggaran {self.mem_budget / 2**30:.1f} GB "
                                      "(--mem-budget-gb, atau pakai model chat yang lebih kecil)")
                print(f"▸ Memuat image generation {spec} ...", flush=True)
                self.image = cls(spec)
                print(f"▸ Image generation siap dalam {self.image.load_s:.1f} s", flush=True)
            self.image.last_used = time.time()
            if getattr(self.image, "MEM_BYTES", 0):                  # Krea 2: sisa anggaran di samping model chat yang aktif
                self.image.mem_room = (self.mem_budget - model_bytes(self.active.info if self.active else None)
                                       if self.mem_budget else None)
                self.image.hush = self._chat_rests
            return self.image

    @contextmanager
    def _chat_rests(self):
        """Engine chat beristirahat selama blok ini (BIHABA_IMAGE_REST=0 → tidak, sebagai pembanding)."""
        d = self.active if os.environ.get("BIHABA_IMAGE_REST", "1") != "0" else None
        if not hasattr(d, "rest"):
            d = None
        if d is not None:
            d.rest(True)
        try:
            yield
        finally:
            if d is not None:
                d.rest(False)

    def unload_image(self) -> bool:
        lock = getattr(self, "image_lock", None)
        if lock is None:
            return False
        with lock:
            svc, self.image = getattr(self, "image", None), None
        if svc is None:
            return False
        with svc.lock:
            svc.close()
        print(f"▸ Image generation {svc.name} dilepas", flush=True)
        return True

    def unload_tts(self) -> bool:
        with self.tts_lock:
            if self.tts is None:
                return False
            svc, self.tts = self.tts, None
        with svc.lock:
            svc.close()
        print(f"▸ Text-to-speech {svc.name} dilepas", flush=True)
        return True

    def unload_asr(self) -> bool:
        """Lepas engine STT (memori kembali). Menunggu transkripsi yang sedang berjalan selesai; tidak melepas
        selama ada sesi live terbuka."""
        with self.asr_lock:
            if self.asr is None or getattr(self.asr, "users", 0):
                return False
            svc, self.asr = self.asr, None
        with svc.lock:
            svc.close()
        print(f"▸ Model speech-to-text {svc.info.name} dilepas", flush=True)
        return True

    def services(self) -> list[dict]:
        """Status tiap slot untuk /v1/services."""
        act = self.active
        out = [{"slot": "chat", "loaded": act is not None, "model": act.model_name if act else None,
                "bytes": model_bytes(act.info) if act else 0, "optional": False}]
        if self.asr_catalog:
            info = self.asr.info if self.asr is not None else next(iter(self.asr_catalog.values()))
            loaded = self.asr is not None
            out.append({"slot": "stt", "loaded": loaded, "model": info.name, "bytes": model_bytes(info),
                        "choices": list(self.asr_catalog),
                        "optional": True, "live_sessions": getattr(self.asr, "users", 0) if loaded else 0,
                "idle_s": round(time.time() - max(self.asr_last_used, getattr(self.asr, "last_used", 0.0)), 1)
                if loaded else None,
                        "idle_unload_s": self.idle_unload_s or None})
        if getattr(self, "tts_spec", None):
            t = self.tts
            out.append({"slot": "tts", "loaded": t is not None, "model": self.tts_name() or (t.name if t else str(self.tts_spec)),
                        "choices": list(getattr(self, "tts_catalog", None) or {}) or [self.tts_name()],
                        "family": t.backend.family if t else None, "optional": True,
                        "idle_s": round(time.time() - t.last_used, 1) if t else None,
                        "idle_unload_s": self.idle_unload_s or None})
        if getattr(self, "image_spec", None):
            im = getattr(self, "image", None)
            out.append({"slot": "image", "loaded": im is not None, "model": Path(self.image_spec).expanduser().name,
                        "optional": True, "idle_s": round(time.time() - im.last_used, 1) if im else None,
                        "progress": getattr(im, "progress", None) if im else None,
                        "idle_unload_s": self.idle_unload_s or None})
        return out

    def start_idle_monitor(self, interval: float = 30.0) -> None:
        """Lepas slot opsional yang menganggur lebih dari idle_unload_s (benang latar)."""
        def loop():
            while not self._stop.wait(interval):
                t = getattr(self, "tts", None)
                if (t is not None and self.idle_unload_s and time.time() - t.last_used > self.idle_unload_s
                        and not t.lock.locked()):
                    self.unload_tts()
                im = getattr(self, "image", None)
                if (im is not None and self.idle_unload_s and time.time() - im.last_used > self.idle_unload_s
                        and not im.lock.locked()):
                    self.unload_image()
                svc = self.asr
                if svc is None or not self.idle_unload_s:
                    continue
                idle = time.time() - max(self.asr_last_used, getattr(svc, "last_used", 0.0))
                if idle > self.idle_unload_s and not getattr(svc, "users", 0) and not svc.lock.locked():
                    self.unload_asr()
        threading.Thread(target=loop, daemon=True).start()

    @contextmanager
    def session(self, requested_model: str | None = None, prio: str = "chat", client: str | None = None,
                cancelled=None, on_queued=None):
        """Pakai: `with pool.session(model) as daemon: ...` — aman terhadap hot-swap bersamaan. Masuk lewat gerbang
        (gate.EngineGate): bisa melempar gate.Busy (antrean penuh / timeout) atau gate.Cancelled (cancelled() benar
        selama menunggu). Atribut daemon.queue_ms = lama menunggu giliran."""
        with self.gate.slot(prio, client, cancelled, on_queued) as tk:
            self.gen_lock.acquire()
            held = [True]
            d = None
            try:
                d = self.get_daemon(requested_model)
                d.queue_ms = getattr(tk, "wait_ms", 0.0)
                d.preempt = _Preempt(self, tk, d, cancelled, held)
                yield d
            finally:
                if d is not None:
                    d.preempt = None
                if held[0]:
                    self.gen_lock.release()

    def get_daemon(self, requested_model: str | None = None) -> EngineDaemon:
        with self.gen_lock, self.pool_lock:
            self.total_requests += 1
            if not requested_model:
                return self.active
            # (Tanpa jalan pintas 'nama sama → engine aktif': nama base saat varian lebur aktif harus kembali ke base.)
            name, _cards, merged = self.parse_model(requested_model)
            if name is None:
                return self.active
            if merged and not self.card_state.get(name, {}).get("merge"):
                merged = False                    # varian lebur sudah dilepas → layani base (request divalidasi di server)
            want = (name, self._merge_sig(name) if merged else ())
            if self.active and getattr(self.active, "variant", None) == want:
                return self.active
            print(f"▸ Hot-swapping model -> {name}{' (varian lebur)' if merged else ''} ...")
            if self.active:
                self.active.close()
            self.active = self._spawn(self.catalog[name], merged=merged, load_state=None)
            return self.active

    # ── kartu Bihaba Modular (P5) ────────────────────────────────────────────────────────────────────────────────
    MERGED_SUFFIX = "@merged"

    def _cards_root(self, info: ModelInfo) -> Path | None:
        if info.engine != "transformer":      # engine lain belum punya jalur kartu
            return None
        return self.cards_dir or getattr(info, "cards_dir", None)

    def _card_st(self, info: ModelInfo) -> dict:
        """Status kartu model (dibuat saat pertama dipakai): semua kartu bank yang lolos cek base_hash dimuat."""
        st = self.card_state.get(info.name)
        if st is not None:
            return st
        st = {"root": self._cards_root(info), "loaded": {}, "merge": {}, "warnings": []}
        self.card_state[info.name] = st
        if st["root"] is None:
            return st
        from . import cards as C
        try:
            bank = C.load_bank(st["root"])
        except (C.CardError, OSError, ValueError) as exc:
            st["warnings"].append(f"bank kartu tidak terbaca: {exc}")
            return st
        for c in bank.cards.values():
            try:
                c = C.bank_card(st["root"], c.name)
                st["warnings"] += C.check_card_for_base(c, info.path)
                st["loaded"][c.name] = (str(c.path), None)
            except C.CardError as exc:
                st["warnings"].append(str(exc))
        for w in st["warnings"]:
            print(f"  ⚠ kartu: {w}")
        return st

    def _merge_sig(self, name: str) -> tuple:
        return tuple(sorted(self.card_state.get(name, {}).get("merge", {}).items()))

    def _spawn(self, info: ModelInfo, merged: bool, **override) -> EngineDaemon:
        st = self._card_st(info)
        kw = dict(self.daemon_kwargs)
        kw.update(override)
        if st["loaded"]:
            kw["cards"] = [(n, p, sc) for n, (p, sc) in st["loaded"].items()]
        if merged and st["merge"]:
            kw["merge"] = dict(st["merge"])
        gd = model_gen_defaults(info)
        if gd:
            kw.setdefault("gen_defaults", gd)
        if getattr(info, "modular", False):
            kw.setdefault("loop_guard", LOOP_GUARD_MODULAR)
        d = EngineDaemon(info, self.repo_root, **kw)
        d.variant = (info.name, tuple(sorted(st["merge"].items())) if merged and st["merge"] else ())
        return d

    def parse_model(self, requested: str | None) -> tuple[str | None, list[str], bool]:
        """'X' | 'X+kartu[+kartu]' | 'X+kartu@merged' → (nama katalog, kartu alias, varian lebur?). Nama tidak dikenal →
        (None, [], False). Huruf besar/kecil diabaikan (alias 'bihaba-modular-...+coding')."""
        if not requested:
            return None, [], False
        r = str(requested)
        if r in self.catalog:
            return r, [], False
        merged = r.lower().endswith(self.MERGED_SUFFIX)
        if merged:
            r = r[: -len(self.MERGED_SUFFIX)]
        base, *cards = r.split("+")
        name = next((k for k in self.catalog if k.lower() == base.lower()), None)
        return (name, cards, merged) if name else (None, [], False)

    def request_cards(self, requested: str | None, field) -> dict:
        """Kartu untuk satu request: alias model ('X+coding' → coding α 1) digabung field 'cards'
        ({"coding": 0.7} | ["coding"]). {} = tanpa kartu. ValueError → 400 (sebelum masuk antrean)."""
        name, alias, merged = self.parse_model(requested)
        if name is None:
            act = self.active
            name = act.model_name if act else None
            merged = bool(act and getattr(act, "variant", (None, ()))[1])
        if merged:
            # '<X>+kartu@merged': kartu di alias SUDAH dilebur ke bobot varian ini → tidak ada kartu runtime.
            if field not in (None, {}, []):
                raise ValueError("varian lebur tidak menerima kartu per request (kartunya sudah dilebur ke bobot); "
                                 "pakai model tanpa '@merged' untuk bongkar-pasang")
            return {}
        if field in (None, {}, []) and not alias:
            return {}
        if field == "auto":
            raise ValueError("cards: 'auto' (router domain) belum didukung — sebutkan kartunya, mis. {\"coding\": 1}")
        info = self.catalog.get(name) if name else None
        st = self._card_st(info) if info else {"loaded": {}, "merge": {}}
        out: dict[str, float] = {c: 1.0 for c in alias}
        if isinstance(field, list):
            out.update({str(c): 1.0 for c in field})
        elif isinstance(field, dict):
            for k, v in field.items():
                try:
                    a = float(v)
                except (TypeError, ValueError):
                    raise ValueError(f"cards[{k!r}]: alpha harus angka") from None
                if not (0.0 <= a <= 4.0):
                    raise ValueError(f"cards[{k!r}]: alpha harus di 0–4")
                out[str(k)] = a
        elif field is not None:
            raise ValueError("cards harus objek {nama: alpha} atau list nama")
        unknown = [c for c in out if c not in st["loaded"]]
        if unknown:
            avail = ", ".join(st["loaded"]) or "tidak ada"
            raise ValueError(f"kartu tidak termuat: {', '.join(unknown)} (termuat: {avail})")
        return {k: v for k, v in out.items() if v != 0.0}

    @contextmanager
    def _admin(self):
        """Operasi kartu memasang ulang engine: lewat gerbang (antre seperti chat) + gen_lock, sehingga tidak pernah
        menutup engine yang sedang menjawab; generasi yang sedang dijeda preemption melihat engine berganti dan
        berhenti dengan pesan jelas (lihat _Preempt.pause)."""
        with self.gate.slot("chat", "admin:cards", None, None):
            with self.gen_lock, self.pool_lock:
                yield

    def _model_for_cards(self, model: str | None) -> ModelInfo:
        name = self.parse_model(model)[0] if model else (self.active.model_name if self.active else None)
        info = self.catalog.get(name) if name else None
        if info is None:
            raise ValueError(f"model tidak dikenal: {model}")
        if self._cards_root(info) is None:
            raise ValueError(f"model {info.name} tidak mendukung kartu (butuh engine transformer + folder kartu; "
                             "jalankan dengan --cards-dir atau pakai paket Bihaba Modular)")
        return info

    def _respawn_if_active(self, info: ModelInfo) -> None:
        """Pasang engine baru DULU, baru tutup yang lama: kalau engine baru gagal (mis. kartu rusak), yang lama tetap."""
        act = self.active
        if act is None or act.model_name != info.name:
            return
        merged = bool(getattr(act, "variant", (None, ()))[1]) and bool(self.card_state[info.name]["merge"])
        new = self._spawn(info, merged=merged, load_state=None)
        act.close()
        self.active = new

    def cards_list(self, model: str | None = None) -> dict:
        from . import cards as C
        info = self._model_for_cards(model)
        st = self._card_st(info)
        data = []
        try:
            bank = C.load_bank(st["root"])
            bank_cards = bank.cards
        except (C.CardError, OSError, ValueError) as exc:
            bank_cards = {}
            st["warnings"].append(f"bank kartu tidak terbaca: {exc}")
        for name, c in bank_cards.items():
            ent = {"id": name, "rank": c.rank, "scale": c.scale, "layers": [c.layers[0], c.layers[-1]] if c.layers else [],
                   "modules": len(c.modules), "keys": c.keys, "bytes": c.nbytes, "version": c.version,
                   "loaded": name in st["loaded"], "merged_alpha": st["merge"].get(name),
                   "alias": f"{info.name}+{name}"}
            try:
                ent["warnings"] = C.check_card_for_base(c, info.path)
                ent["base_ok"] = True
            except C.CardError as exc:
                ent["base_ok"], ent["warnings"] = False, [str(exc)]
            data.append(ent)
        act = self.active
        return {"object": "list", "model": info.name, "data": data,
                "merged": dict(st["merge"]),
                "active_variant": "merged" if act and act.model_name == info.name and act.variant[1] else "runtime",
                "limits": {"alpha": [0.0, 4.0], "decode_fused": "base bf16, M ≤ 8"}}

    def cards_load(self, name: str, scale=None, model: str | None = None) -> dict:
        from . import cards as C
        info = self._model_for_cards(model)
        if scale is not None:
            scale = float(scale)
            if not (0.0 < scale <= 64.0):
                raise ValueError("scale harus di (0, 64]")
        with self._admin():
            st = self._card_st(info)
            c = C.bank_card(st["root"], name)               # CardError → 400
            warns = C.check_card_for_base(c, info.path)
            old = dict(st["loaded"])
            st["loaded"][c.name] = (str(c.path), scale)
            try:
                self._respawn_if_active(info)
            except Exception:
                st["loaded"] = old
                raise
        return {"loaded": c.name, "rank": c.rank, "scale": scale or c.scale, "warnings": warns}

    def cards_unload(self, name: str, model: str | None = None) -> dict:
        info = self._model_for_cards(model)
        with self._admin():
            st = self._card_st(info)
            if name not in st["loaded"]:
                raise ValueError(f"kartu {name!r} tidak termuat")
            old_l, old_m = dict(st["loaded"]), dict(st["merge"])
            st["loaded"].pop(name)
            st["merge"].pop(name, None)
            try:
                self._respawn_if_active(info)
            except Exception:
                st["loaded"], st["merge"] = old_l, old_m
                raise
        return {"unloaded": name}

    def cards_merge(self, name: str, alpha=1.0, model: str | None = None) -> dict:
        """Varian lebur TERPISAH (W' = W + skala·α·(A·B)ᵀ) — base bersama tidak pernah diubah; varian ini menjadi model
        '<base>+<kartu>@merged' dan langsung aktif. Satu varian lebur per model."""
        info = self._model_for_cards(model)
        a = float(alpha)
        if not (0.0 < a <= 4.0):
            raise ValueError("alpha harus di (0, 4]")
        with self._admin():
            st = self._card_st(info)
            if name not in st["loaded"]:
                raise ValueError(f"kartu {name!r} tidak termuat")
            old = dict(st["merge"])
            st["merge"] = {name: a}
            try:
                new = self._spawn(info, merged=True, load_state=None)
            except Exception:
                st["merge"] = old
                raise
            if self.active:
                self.active.close()
            self.active = new
        return {"merged": name, "alpha": a, "model": f"{info.name}+{name}{self.MERGED_SUFFIX}"}

    def cards_unmerge(self, model: str | None = None) -> dict:
        info = self._model_for_cards(model)
        with self._admin():
            st = self._card_st(info)
            old = dict(st["merge"])
            st["merge"] = {}
            act = self.active
            if act and act.model_name == info.name and act.variant[1]:
                try:
                    new = self._spawn(info, merged=False, load_state=None)
                except Exception:
                    st["merge"] = old
                    raise
                act.close()
                self.active = new
        return {"unmerged": list(old)}

    def model_aliases(self) -> list[dict]:
        """Alias kartu untuk /v1/models: 'X+kartu' (runtime) dan 'X+kartu@merged' (varian lebur)."""
        out = []
        for name, st in self.card_state.items():
            for c in st["loaded"]:
                out.append({"id": f"{name}+{c}", "parent": name, "cards": {c: 1.0}, "mode": "runtime"})
            for c, a in st["merge"].items():
                out.append({"id": f"{name}+{c}{self.MERGED_SUFFIX}", "parent": name, "cards": {c: a}, "mode": "merged"})
        return out
