"""Asisten suara lewat WebSocket `/v1/audio/assistant`: mikrofon → STT live → LLM (streaming) → TTS per kalimat.

Satu koneksi = satu percakapan (riwayat disimpan selama koneksi hidup). Segmentasi ucapan & transkripsi sama dengan
/v1/audio/live (live.LiveSession). Balasan LLM dipotong per kalimat begitu kalimat itu selesai ditulis; tiap kalimat
langsung disintesis dan dikirim, sementara LLM terus menulis kalimat berikutnya → suara pertama keluar setelah kalimat
pertama, bukan setelah seluruh jawaban.

Protokol:
  klien → {"type":"start","language":"id","voice":"F1","system":"…","model":…,"max_tokens":400,"temperature":…,
            "speed":1.0,"silence_ms":600,"barge_in":true,"history":[{"role":…,"content":…}]}   (semua opsional)
  klien → frame biner: PCM 16-bit LE mono 16 kHz (seperti /v1/audio/live)
  klien → {"type":"text","text":"…"}   (giliran lewat teks, tanpa mikrofon)
  klien → {"type":"stop"}
  server → {"type":"ready","stt":…,"tts":…,"sample_rate":<TTS>}
  server → {"type":"final",…} / {"type":"partial",…}                          (transkrip, sama dengan /v1/audio/live)
  server → {"type":"reply.start","turn":n,"user":…}
  server → {"type":"reply.delta","turn":n,"text":…}                            (token LLM)
  server → {"type":"audio","turn":n,"seq":k,"text":kalimat,"sample_rate":sr,"bytes":N} lalu frame biner PCM16 N byte
  server → {"type":"reply.done","turn":n,"text":…,"stats":{first_audio_ms,…}} | {"type":"reply.cancelled","turn":n}
  server → {"type":"end"} | {"type":"error","message":…}
Barge-in: bila pengguna mulai bicara (≥ 300 ms) saat balasan berjalan, balasan dihentikan (LLM & TTS) dan klien
diminta berhenti memutar audio ("reply.cancelled"). Nonaktifkan dengan "barge_in": false bila tanpa peredam gema.
"""
from __future__ import annotations

import json
import queue
import re
import threading
import time

from .gate import Busy, Cancelled
from .live import LiveSession, WsClosed, WsConn

DEFAULT_SYSTEM = ("Kamu asisten suara. Jawab singkat dan alami seperti berbicara, dalam bahasa pengguna. "
                  "Jangan memakai markdown, daftar berpoin, tabel, atau emoji. "
                  "Jawaban yang didengar lebih mudah dipercaya daripada yang dibaca, jadi jangan mengarang: bila tidak tahu "
                  "pasti, katakan terus terang. Jangan menyebut angka, jadwal, harga, alamat, nama lembaga, atau nomor "
                  "telepon yang tidak kamu ketahui dengan pasti; sarankan pengguna memeriksa sumber resmi.")
MAX_HISTORY = 24            # pesan (user + assistant) yang dibawa ke giliran berikutnya
MIN_SENTENCE = 12           # karakter; kalimat lebih pendek digabung ke kalimat berikutnya ("Ya." → "Ya. Tentu…")
MAX_PENDING = 160           # karakter tanpa akhir kalimat: potong di koma/spasi agar suara tidak menunggu lama
FIRST_COMMA = 32            # potongan PERTAMA boleh berakhir di ", " setelah ≥ 32 karakter: suara pertama lebih cepat
                            # (kalimat pertama sering panjang); potongan berikutnya tetap per kalimat

_THINK = re.compile(r"<think>.*?</think>", re.S)
_CODE = re.compile(r"```.*?```", re.S)
# Kode tidak untuk didengar: blok ``` … ``` diganti satu kalimat penanda (per bahasa TTS), bukan dibacakan simbol demi simbol.
CODE_CUE = {"id": "Kodenya ada di layar.", "en": "The code is on the screen."}
# Pembersih yang "stabil awalan": teks bersih dari teks mentah yang lebih panjang selalu diawali teks bersih sebelumnya,
# sehingga posisi kalimat yang sudah dikeluarkan tetap sah (tidak memakai pola berpasangan seperti **…** atau [..](..)).
_LINE_MD = re.compile(r"(^|\n)[ \t]*(?:#{1,6}[ \t]*|[-*•][ \t]+|\d+[.)][ \t]+(?=\D))")
_END = re.compile(r"[.!?…]+[\"')\]»”’]*\s|[。！？]+")


def speakable(text: str, code_cue: str = "") -> str:
    """Teks LLM → teks untuk diucapkan: buang blok <think>, blok kode (→ code_cue), tanda markdown, spasi berlebih."""
    text = _THINK.sub(" ", text)
    if "<think>" in text:                     # blok berpikir belum ditutup: belum ada yang diucapkan
        text = text[:text.index("<think>")]
    text = _CODE.sub(f" {code_cue} " if code_cue else " ", text)
    if "```" in text:                         # blok kode belum ditutup: isinya tidak diucapkan (stabil awalan)
        text = text[:text.index("```")]
    text = _LINE_MD.sub(r"\1", text)
    text = text.replace("**", "").replace("*", "").replace("`", "").replace("|", " ")
    return re.sub(r"\s+", " ", text).lstrip()


class SentenceSplitter:
    """Kumpulkan delta LLM; keluarkan kalimat utuh begitu selesai (tanda akhir kalimat + spasi).
    feed() → kalimat siap; flush() → sisa di akhir balasan."""

    def __init__(self, fast_first: bool = True, code_cue: str = ""):
        self.raw = ""
        self.done = 0        # panjang teks bersih yang sudah dikeluarkan
        self.fast_first = fast_first
        self.code_cue = code_cue

    def feed(self, delta: str) -> list[str]:
        self.raw += delta
        text = speakable(self.raw, self.code_cue)
        self.done = min(self.done, len(text))
        out = []
        while True:
            rest = text[self.done:]
            cut = None
            for m in _END.finditer(rest):
                if len(rest[:m.end()].strip()) >= MIN_SENTENCE:
                    cut = m.end()
                    break
            if cut is None and self.done == 0 and self.fast_first:
                k = rest.find(", ", FIRST_COMMA - 1)
                if k >= 0:
                    cut = k + 2
            if cut is None and len(rest) > MAX_PENDING:   # kalimat sangat panjang: potong di koma / spasi
                k = rest.rfind(", ", 0, MAX_PENDING)
                k = k + 1 if k > MIN_SENTENCE else rest.rfind(" ", 0, MAX_PENDING)
                cut = k + 1 if k > MIN_SENTENCE else MAX_PENDING
            if cut is None:
                return out
            sent = rest[:cut].strip()
            self.done += cut
            if sent:
                out.append(sent)

    def flush(self) -> list[str]:
        text = speakable(self.raw, self.code_cue).rstrip()
        rest = text[self.done:].strip()
        self.done = len(text)
        return [rest] if rest else []


class Assistant:
    def __init__(self, ws: WsConn, asr, tts, pool, opts: dict):
        from .asr import iso_language
        self.ws, self.asr, self.tts, self.pool = ws, asr, tts, pool
        self.opts = opts
        lang = (opts.get("language") or "").strip() or None
        self.language = lang
        self.iso = iso_language
        self.voice = opts.get("voice") or None
        self.speed = float(opts.get("speed") or 1.0)
        self.model = opts.get("model") or None
        self.barge_in = opts.get("barge_in", True) is not False
        self.gen_kw = {"max_tokens": max(16, min(2048, int(opts.get("max_tokens") or 400)))}
        if opts.get("temperature") is not None:
            self.gen_kw["temperature"] = float(opts["temperature"])
        self.history = [{"role": "system", "content": str(opts.get("system") or DEFAULT_SYSTEM)}]
        for m in (opts.get("history") or [])[-MAX_HISTORY:]:   # lanjutkan percakapan teks yang sudah ada
            if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str):
                self.history.append({"role": m["role"], "content": m["content"]})
        self.turns: "queue.Queue[tuple[str, str | None] | None]" = queue.Queue()
        self.cancel = threading.Event()
        self.active = threading.Event()
        self.turn_id = 0
        self.client = f"voice:{id(self):x}"   # kunci keadilan antrean engine: satu per koneksi
        self.worker = threading.Thread(target=self._loop, daemon=True)
        self.worker.start()

    # ── kait dari LiveSession ──
    def on_final(self, text: str, language: str | None) -> None:
        self.turns.put((text, language))

    def on_speech(self) -> None:
        if self.barge_in and self.active.is_set() and not self.cancel.is_set():
            self.cancel.set()

    def say_text(self, text: str) -> None:
        if text.strip():
            self.on_speech()                  # giliran teks juga memotong balasan yang sedang berjalan
            self.turns.put((text.strip(), None))

    def close(self) -> None:
        self.cancel.set()
        self.turns.put(None)
        self.worker.join(timeout=30)

    # ── giliran ──
    def _tts_lang(self, asr_lang: str | None) -> str | None:
        if self.language and len(self.language) <= 3:
            return self.language.lower()
        return self.iso(asr_lang or self.language) or None

    def _warm(self) -> None:
        """Prefill prompt sistem suara ke snapshot engine (perintah bake) saat sesi dimulai — selagi pengguna masih
        bicara — agar giliran pertama tidak mem-prefill ±100 token sistem. Kebenaran tidak bergantung padanya: engine
        hanya memakai snapshot bila id-nya persis awalan prompt, dan pembagian prefill-nya sama dengan jalur dingin
        (0..prefix, prefix..akhir). Prioritas background; dibatalkan bila giliran pertama datang lebih dulu."""
        sys_msg = self.history[0]
        try:
            with self.pool.session(self.model, prio="background", client=self.client,
                                   cancelled=lambda: not self.turns.empty()) as d:
                tok, bake = getattr(d, "tok", None), getattr(d, "bake_system_prompt", None)
                if tok is None or bake is None or getattr(tok, "template", "") == "llama3":
                    return
                ids, pre = tok.format_chat_with_prefix([sys_msg, {"role": "user", "content": "."}],
                                                       enable_thinking=bool(getattr(d, "enable_thinking", False)))
                want = tok.encode_raw(f"<|im_start|>system\n{sys_msg['content']}<|im_end|>\n")
                if pre < 16 or ids[:pre] != want:     # engine tidak memotret prefix pendek / render beda → lewati
                    return
                if getattr(d, "_voice_warm", None) == (sys_msg["content"], getattr(d, "baked_toks", 0)):
                    return                            # snapshot ini masih ada (sesi suara sebelumnya)
                res = bake(sys_msg["content"])
                if res.get("baked") and int(res.get("tokens", 0)) == pre:
                    d._voice_warm = (sys_msg["content"], pre)
                    self.warm_ms = res.get("ms")
        except (Busy, Cancelled):
            pass
        except Exception:                             # noqa: BLE001 — pemanasan opsional, tidak pernah menggagalkan sesi
            pass

    def _loop(self) -> None:
        if self.opts.get("warm", True) is not False:
            self._warm()
        while True:
            job = self.turns.get()
            if job is None:
                return
            # ucapan yang menumpuk saat balasan berjalan digabung menjadi satu giliran
            texts, lang = [job[0]], job[1]
            while True:
                try:
                    nxt = self.turns.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    self.turns.put(None)
                    break
                texts.append(nxt[0]); lang = nxt[1] or lang
            try:
                self._turn(" ".join(texts), lang)
            except WsClosed:
                return
            except Exception as exc:          # satu giliran gagal tidak menutup percakapan
                self.ws.send_json({"type": "error", "message": f"{type(exc).__name__}: {exc}"})

    def _llm(self, n, t0, msgs, split, parts, sentences, stats) -> str | None:
        """Satu balasan LLM lewat gerbang engine berprioritas "voice": delta ke klien, kalimat ke antrean TTS.
        Melempar gate.Busy / gate.Cancelled bila tidak mendapat giliran. Kembali: pesan galat engine atau None."""
        err = None

        def queued(pos):
            self.ws.send_json({"type": "reply.queued", "turn": n, "position": pos})

        with self.pool.session(self.model, prio="voice", client=self.client, cancelled=self.cancel.is_set,
                               on_queued=queued) as d:
            stats["queue_ms"] = round(getattr(d, "queue_ms", 0.0) or 0.0)
            gen = d.stream_tokens(msgs, **self.gen_kw)
            try:
                for ev in gen:
                    if self.cancel.is_set():
                        break
                    if "delta" in ev:
                        if stats["first_token_ms"] is None:
                            stats["first_token_ms"] = round((time.monotonic() - t0) * 1000)
                        parts.append(ev["delta"])
                        self.ws.send_json({"type": "reply.delta", "turn": n, "text": ev["delta"]})
                        for s in split.feed(ev["delta"]):
                            sentences.put(s)
                    elif "error" in ev:
                        err = ev["error"]
                    elif "stats" in ev:
                        stats["llm"] = {k: ev["stats"].get(k) for k in ("tokens", "decode_tps", "prefill_tps",
                                                                        "prefill_ms", "reused", "prompt_tokens")
                                        if k in ev["stats"]}
            finally:
                gen.close()
        return err

    def _turn(self, user: str, asr_lang: str | None) -> None:
        self.turn_id += 1
        n = self.turn_id
        self.cancel.clear()
        self.active.set()
        t0 = time.monotonic()
        stats = {"first_token_ms": None, "first_audio_ms": None, "sentences": 0}
        self.history.append({"role": "user", "content": user})
        self.ws.send_json({"type": "reply.start", "turn": n, "user": user})
        sentences: "queue.Queue[str | None]" = queue.Queue()
        tts_lang = self._tts_lang(asr_lang)
        tts_err: list[str] = []

        def speak():
            seq = 0
            while True:
                s = sentences.get()
                if s is None or self.cancel.is_set():
                    return
                try:
                    for pcm in self.tts.stream(s, self.voice, tts_lang, self.speed):
                        if self.cancel.is_set():
                            return
                        if stats["first_audio_ms"] is None:
                            stats["first_audio_ms"] = round((time.monotonic() - t0) * 1000)
                        self.ws.send_json_bytes({"type": "audio", "turn": n, "seq": seq, "text": s,
                                                 "sample_rate": self.tts.backend.sample_rate, "bytes": len(pcm)}, pcm)
                        seq += 1
                    stats["sentences"] += 1
                except Exception as exc:
                    tts_err.append(f"{type(exc).__name__}: {exc}")
                    self.ws.send_json({"type": "error", "turn": n, "message": f"text-to-speech: {exc}"})

        th = threading.Thread(target=speak, daemon=True)
        th.start()
        split, parts, llm_err = SentenceSplitter(code_cue=CODE_CUE.get(tts_lang or "", "")), [], None
        try:
            msgs = self.history[:1] + self.history[1:][-MAX_HISTORY:]
            try:
                llm_err = self._llm(n, t0, msgs, split, parts, sentences, stats)
            except Cancelled:                 # barge-in selagi menunggu giliran engine
                pass
            except Busy as exc:
                llm_err = exc.message
            if not self.cancel.is_set():
                for s in split.flush():
                    sentences.put(s)
        finally:
            sentences.put(None)
            th.join()
            self.active.clear()
        reply = speakable("".join(parts))
        stats["total_ms"] = round((time.monotonic() - t0) * 1000)
        if reply:
            self.history.append({"role": "assistant", "content": reply})
        else:
            self.history.pop()                # giliran tanpa balasan tidak masuk riwayat
        if self.cancel.is_set():
            self.ws.send_json({"type": "reply.cancelled", "turn": n, "text": reply})
        elif llm_err:
            self.ws.send_json({"type": "error", "turn": n, "message": llm_err})
        else:
            self.ws.send_json({"type": "reply.done", "turn": n, "text": reply, "stats": stats})


def serve_assistant(ws: WsConn, asr, tts, pool) -> None:
    """Loop satu koneksi. asr boleh None (giliran hanya lewat {"type":"text"})."""
    from .asr import SAMPLE_RATE
    live, asst = None, None
    if asr is not None:
        asr.users = getattr(asr, "users", 0) + 1
    tts.users = getattr(tts, "users", 0) + 1     # slot tidak dilepas pemantau idle selama percakapan terbuka

    def begin(opts: dict):
        nonlocal live, asst
        asst = Assistant(ws, asr, tts, pool, opts)
        if asr is not None:
            o = dict(opts)
            o.setdefault("silence_ms", 600)
            gate = getattr(pool, "gate", None)
            live = LiveSession(ws, asr, o, (lambda: gate.busy) if gate is not None else None)
            live.on_final, live.on_speech = asst.on_final, asst.on_speech
        ws.send_json({"type": "ready", "stt": asr.info.name if asr is not None else None, "tts": tts.name,
                      "sample_rate": tts.backend.sample_rate, "stt_sample_rate": SAMPLE_RATE,
                      "barge_in": asst.barge_in})

    try:
        while True:
            op, data = ws.recv()
            if op == 1:
                try:
                    msg = json.loads(data.decode("utf-8", "replace"))
                except ValueError:
                    ws.send_json({"type": "error", "message": "pesan kontrol harus JSON"})
                    continue
                t = msg.get("type")
                if t == "start" and asst is None:
                    begin(msg)
                elif t == "text":
                    if asst is None:
                        begin({})
                    asst.say_text(str(msg.get("text") or ""))
                elif t == "stop":
                    if live is not None:
                        live.finish(send_end=False)   # sisa audio → final → giliran terakhir
                        live = None
                    if asst is not None:
                        asst.turns.put(None)
                        asst.worker.join()
                    ws.send_json({"type": "end"})
                    ws.close(1000)
                    return
            elif op == 2:
                if asst is None:
                    begin({})
                if live is None:
                    ws.send_json({"type": "error", "message": "tidak ada model speech-to-text; kirim {\"type\":\"text\"}"})
                    continue
                live.feed(data)
    except WsClosed:
        if live is not None:
            live.jobs.put(None)
        if asst is not None:
            asst.close()
    finally:
        if asr is not None:
            asr.users = max(0, getattr(asr, "users", 1) - 1)
        tts.users = max(0, getattr(tts, "users", 1) - 1)
