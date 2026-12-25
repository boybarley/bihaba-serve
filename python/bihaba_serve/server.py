"""
Zero-Dependency OpenAI-Compatible HTTP Server (Python Stdlib Only).
Endpoints: /v1/chat/completions | /v1/images/generations | /v1/audio/transcriptions | /v1/audio/live (WebSocket) | /v1/audio/assistant (WebSocket)
           | /v1/audio/speech (stream) | /v1/audio/voices
           | /v1/services | /v1/models | /v1/cards | /v1/state/bake | /health

Keamanan (default aman untuk laptop di jaringan publik):
  • bind 127.0.0.1 kecuali --host diubah; --api-key wajib bila dibuka ke jaringan;
  • CORS mati kecuali --cors '<origin>' (mis. '*' untuk web app lokal);
  • /v1/state/bake hanya menulis file di dalam --state-dir, dengan nama file yang disanitasi.
"""
from __future__ import annotations

import hmac
import os
import urllib.parse
import json
import re
import select
import socket
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import __version__
from .daemon import ModelPool, model_gen_defaults, system_ram_bytes
from .tools import ToolStream, parse_tool_calls, validate_tools

MAX_BODY_BYTES = 16 * 1024 * 1024
MAX_AUDIO_BYTES = 200 * 1024 * 1024   # /v1/audio/transcriptions (multipart)


def _parse_multipart(ctype: str, body: bytes) -> dict[str, tuple[str | None, bytes]]:
    """multipart/form-data → {nama: (filename, isi)} dengan email.parser (stdlib; modul cgi sudah dihapus)."""
    from email.parser import BytesParser
    from email.policy import HTTP
    msg = BytesParser(policy=HTTP).parsebytes(b"Content-Type: " + ctype.encode("latin-1") + b"\r\n\r\n" + body)
    out: dict[str, tuple[str | None, bytes]] = {}
    if not msg.is_multipart():
        return out
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        data = part.get_payload(decode=True) or b""
        out[str(name)] = (part.get_filename(), data)
    return out
WEB_UI = Path(__file__).resolve().parent / "web" / "index.html"
_SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def _state_file(state_dir: str | None, name: str | None) -> tuple[str | None, str | None]:
    """→ (path, error). Tanpa nama: bake ke RAM saja. Dengan nama: hanya di dalam state_dir."""
    if not name:
        return None, None
    if not state_dir:
        return None, "menyimpan .tstate lewat HTTP dinonaktifkan (jalankan server dengan --state-dir <folder>)"
    base = Path(str(name)).name
    if not base.endswith(".tstate"):
        base += ".tstate"
    if not _SAFE_NAME.match(base) or base.startswith("."):
        return None, "nama file hanya boleh huruf, angka, '.', '_' dan '-'"
    root = Path(state_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    return str(root / base), None


def image_info(spec: str | None) -> dict | None:
    """Untuk studio: keluarga model gambar, jumlah langkah, ukuran yang ditawarkan, dan catatan lisensinya."""
    if not spec:
        return None
    from .daemon import image_class
    c = image_class(spec)
    return {"family": c.FAMILY, "steps": c.STEPS, "sizes": c.SIZES, "license": getattr(c, "LICENSE", None)}


def port_problem(host: str, port: int) -> str | None:
    """Alasan server tidak bisa membuka host:port, atau None. Diperiksa SEBELUM model dimuat (27B: belasan detik)."""
    import errno
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)   # sama dengan HTTPServer
        try:
            s.bind((host, port))
        except (OSError, OverflowError) as exc:
            if getattr(exc, "errno", None) == errno.EADDRINUSE:
                return (f"port {port} sudah dipakai program lain. Lihat pemakainya: lsof -nP -iTCP:{port} -sTCP:LISTEN "
                        f"— atau pakai port lain: --port {port + 1}")
            return f"tidak bisa membuka {host}:{port}: {exc}"
    return None


def run_server(pool: ModelPool, host: str, port: int, api_key: str | None = None,
               cors_origin: str | None = None, state_dir: str | None = None) -> None:
    from .metrics import Metrics, engine_processes
    metrics = Metrics()
    pool.metrics = metrics
    MX_SKIP = {"/v1/metrics", "/v1/services", "/v1/models", "/v1/audio/voices"}   # polling UI: tidak dihitung

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True   # SSE berisi tulisan kecil: tanpa ini token tertahan & stream tersendat

        def log_message(self, fmt, *args):
            pass

        def send_response(self, code, message=None):
            self._mx_status = code
            super().send_response(code, message)

        def _mx_run(self, fn):
            """Catat request /v1/* (kecuali polling UI) ke metrik: status, durasi, + info model dari handler."""
            path = self.path.split("?", 1)[0]
            if not path.startswith("/v1/") or path in MX_SKIP:
                return fn()
            tok = metrics.begin(self.command, path)
            self._mx_status, self._mx = 0, {}
            try:
                return fn()
            except Exception:
                self._mx_status = self._mx_status or 500
                raise
            finally:
                metrics.end(tok, self._mx_status, **self._mx)

        def do_GET(self):
            self._mx_run(self._do_GET)

        def do_POST(self):
            self._mx_run(self._post_gated)

        def do_DELETE(self):
            self._mx_run(lambda: self._post_gated(self._do_DELETE))

        def _cards_admin_ok(self) -> bool:
            """Ubah kartu (muat/lepas/lebur) memasang ulang engine: wajib API key bila server terbuka ke jaringan."""
            if not self._authorized():
                return False
            if not api_key and host not in ("127.0.0.1", "localhost", "::1"):
                self._send_json(403, {"error": {"message": "mengubah kartu dari jaringan butuh --api-key", "type": "forbidden"}})
                return False
            return True

        def _cards_call(self, fn, *a, **kw):
            from .cards import CardError
            try:
                self._send_json(200, fn(*a, **kw))
            except (CardError, ValueError, TypeError) as exc:
                self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            except RuntimeError as exc:          # engine gagal start dengan konfigurasi kartu baru (yang lama tetap)
                self._send_json(500, {"error": {"message": str(exc), "type": "engine_error"}})

        def _do_DELETE(self):
            path = self.path.split("?", 1)[0]
            if path.startswith("/v1/cards/") and hasattr(pool, "cards_unload"):
                if not self._cards_admin_ok():
                    return
                q = urllib.parse.parse_qs(self.path.split("?", 1)[1]) if "?" in self.path else {}
                name = urllib.parse.unquote(path[len("/v1/cards/"):])
                self._cards_call(pool.cards_unload, name, model=(q.get("model") or [None])[0])
                return
            self._send_json(404, {"error": {"message": "not found"}})

        def _post_gated(self, fn=None):
            """Penolakan gerbang engine (gate.Busy) dilempar sebelum header apa pun terkirim → jawab 429/503 + Retry-After.
            Klien yang putus selama antre (gate.Cancelled) tidak dijawab; dicatat 499 seperti nginx."""
            from .gate import Busy, Cancelled
            try:
                (fn or self._do_POST)()
            except Busy as exc:
                self._send_json(exc.status, {"error": {"message": exc.message, "type": "server_busy", "code": exc.code}},
                                headers={"Retry-After": str(exc.retry_after)})
            except Cancelled:
                self._mx_status = 499
                self.close_connection = True

        def _client_id(self, req: dict) -> str:
            """Kunci keadilan antrean: field OpenAI 'user' bila ada, selain itu IP klien."""
            u = req.get("user") if isinstance(req, dict) else None
            return f"user:{str(u)[:64]}" if u else f"ip:{self.client_address[0]}"

        def _peer_gone(self) -> bool:
            """Klien menutup koneksi selama request menunggu giliran? (EOF terbaca tanpa mengonsumsi data)."""
            try:
                r, _, _ = select.select([self.connection], [], [], 0)
                return bool(r) and self.connection.recv(1, socket.MSG_PEEK) == b""
            except (OSError, ValueError):
                return True

        def _session(self, req: dict):
            return pool.session(req.get("model"), prio="chat", client=self._client_id(req), cancelled=self._peer_gone)

        def _send_cors(self):
            if cors_origin:
                self.send_header("Access-Control-Allow-Origin", cors_origin)
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-API-Key")
                self.send_header("Access-Control-Expose-Headers", "Retry-After")

        def _send_json(self, code: int, obj: dict, headers: dict | None = None):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self._send_cors()
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            if not api_key:
                return True
            auth = self.headers.get("Authorization", "")
            token = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("X-API-Key", "")
            if token and hmac.compare_digest(token.encode(), api_key.encode()):
                return True
            self._send_json(401, {"error": {"message": "API key tidak valid", "type": "invalid_request_error"}})
            return False

        def do_OPTIONS(self):
            self.send_response(204)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _live(self, assistant: bool = False):
            """WebSocket STT live (/v1/audio/live) atau asisten suara (/v1/audio/assistant). Browser tidak bisa
            memasang header Authorization pada WebSocket → API key boleh lewat query ?key=… (atau header)."""
            from urllib.parse import parse_qs, urlsplit
            from .asr import AsrError
            from .live import WsConn, serve_live, ws_accept
            from .tts import TtsError
            if api_key:
                q = parse_qs(urlsplit(self.path).query)
                token = (q.get("key") or q.get("api_key") or [""])[0]
                if not (token and hmac.compare_digest(token.encode(), api_key.encode())) and not self._authorized():
                    return
            key = self.headers.get("Sec-WebSocket-Key", "")
            if "websocket" not in self.headers.get("Upgrade", "").lower() or not key:
                self._send_json(426, {"error": {"message": "endpoint ini WebSocket (Upgrade: websocket)"}})
                return
            try:
                asr = pool.get_asr() if hasattr(pool, "get_asr") else None
            except AsrError as exc:
                if not assistant:
                    self._send_json(500, {"error": {"message": str(exc)}})
                    return
                asr = None                      # asisten tetap bisa dipakai lewat giliran teks
            tts = None
            if assistant:
                try:
                    tts = pool.get_tts() if hasattr(pool, "get_tts") else None
                except (TtsError, OSError) as exc:
                    self._send_json(500, {"error": {"message": f"text-to-speech gagal dimuat: {exc}"}})
                    return
                if tts is None:
                    self._send_json(400, {"error": {"message": "asisten suara butuh text-to-speech: jalankan server "
                                                               "dengan --tts-model (mis. ~/models/supertonic-3 atau system)"}})
                    return
            if asr is None and not assistant:
                self._send_json(400, {"error": {"message": "tidak ada model speech-to-text; jalankan server dengan "
                                                           "--asr-model <folder Qwen3-ASR> atau taruh di --models-dir"}})
                return
            self.send_response(101, "Switching Protocols")
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.send_header("Sec-WebSocket-Accept", ws_accept(key))
            self.end_headers()
            self.wfile.flush()
            self.close_connection = True
            pool.total_requests += 1
            if assistant:
                from .voice import serve_assistant
                serve_assistant(WsConn(self.rfile, self.wfile), asr, tts, pool)
            else:
                gate = getattr(pool, "gate", None)
                serve_live(WsConn(self.rfile, self.wfile), asr, (lambda: gate.busy) if gate is not None else None)

        def _do_GET(self):
            if self.path.split("?", 1)[0] == "/v1/audio/live":
                self._live()
                return
            if self.path.split("?", 1)[0] == "/v1/audio/assistant":
                self._live(assistant=True)
                return
            if self.path in ("/", "/index.html", "/ui"):
                # UI dilayani dari origin yang sama → tidak butuh CORS. Halaman statis, tanpa data rahasia.
                try:
                    body = WEB_UI.read_bytes()
                except OSError:
                    self._send_json(404, {"error": {"message": "web UI tidak ditemukan"}})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/health":
                act = pool.active
                self._send_json(200, {
                    "status": "ok",
                    "engine": "bihaba-serve (Bihaba-Metal)",
                    "version": __version__,
                    "author": "Boy Barley — Bihaba (Team Pasai Aceh)",
                    "active_model": act.model_name if act else None,
                    # varian lebur aktif → id modelnya ('X+kartu@merged'); None = base/runtime (UI menyinkronkan pilihan)
                    "active_variant": (f"{act.model_name}+{'+'.join(n for n, _ in act.variant[1])}@merged"
                                       if act and getattr(act, "variant", (None, ()))[1] else None),
                    "arch": act.arch if act else None,
                    "top_k": act.active_top_k if act else 0,
                    "max_seq": act.max_seq if act else 0,
                    "baked_prefix_tokens": act.baked_toks if act else 0,
                    "asr_model": next(iter(getattr(pool, 'asr_catalog', {})), None),
                    "tts_model": pool.tts_name() if hasattr(pool, "tts_name") else getattr(pool, "tts_spec", None),
                    "image_model": Path(pool.image_spec).expanduser().name if getattr(pool, "image_spec", None) else None,
                    "image": image_info(getattr(pool, "image_spec", None)),
                    "total_requests": pool.total_requests,
                    "queued": pool.gate.queued if getattr(pool, "gate", None) else 0,
                    "uptime_sec": round(time.time() - pool.started_at, 1),
                })
                return
            if not self._authorized():
                return
            if self.path == "/v1/audio/voices":
                from .tts import TtsError
                try:
                    tts = pool.get_tts() if hasattr(pool, "get_tts") else None
                except TtsError as exc:
                    self._send_json(500, {"error": {"message": str(exc)}})
                    return
                if tts is None:
                    self._send_json(400, {"error": {"message": "text-to-speech tidak aktif (jalankan server dengan --tts-model system)"}})
                    return
                self._send_json(200, {"object": "list", "model": tts.name, "family": tts.backend.family,
                                      "sample_rate": tts.backend.sample_rate, "data": tts.backend.voices()})
                return
            if self.path == "/v1/metrics":
                out = metrics.summary()
                out["version"] = __version__
                out["system"] = {"ram_total_bytes": system_ram_bytes(), "mem_budget_bytes": getattr(pool, "mem_budget", 0),
                                 "processes": engine_processes(pool)}
                out["access"] = {"host": host, "port": port, "api_key": bool(api_key), "cors": cors_origin or None,
                                 "exposed": host not in ("127.0.0.1", "localhost", "::1")}
                gate = getattr(pool, "gate", None)
                out["queue"] = gate.snapshot() if gate is not None else None
                out["models"] = {"chat": pool.active.model_name if getattr(pool, "active", None) else None,
                                 "catalog": list(getattr(pool, "catalog", {}) or {})}
                self._send_json(200, out)
                return
            if self.path.split("?", 1)[0] == "/v1/cards" and hasattr(pool, "cards_list"):
                q = urllib.parse.parse_qs(self.path.split("?", 1)[1]) if "?" in self.path else {}
                self._cards_call(pool.cards_list, (q.get("model") or [None])[0])
                return
            if self.path == "/v1/services":
                svc = pool.services() if hasattr(pool, "services") else []
                self._send_json(200, {"object": "list", "data": svc,
                                      "mem_budget_bytes": getattr(pool, "mem_budget", 0)})
                return
            if self.path == "/v1/models":
                data = [
                    {"id": name, "object": "model", "owned_by": "bihaba-serve",
                     "engine": info.engine, "arch": info.model_type, "vision": bool(getattr(info, "vision", False)),
                     **({"defaults": model_gen_defaults(info)} if model_gen_defaults(info) else {})}
                    for name, info in pool.catalog.items()
                ] + [
                    {"id": name, "object": "model", "owned_by": "bihaba-serve", "engine": info.engine,
                     "arch": info.model_type, "task": "transcription"}
                    for name, info in getattr(pool, 'asr_catalog', {}).items()
                ] + [
                    {"object": "model", "owned_by": "bihaba-serve", **a}
                    for a in (pool.model_aliases() if hasattr(pool, "model_aliases") else [])
                ]
                self._send_json(200, {"object": "list", "data": data})
            else:
                self._send_json(404, {"error": {"message": "not found"}})

        def _read_json(self) -> dict | None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY_BYTES:
                self._send_json(413 if length > 0 else 400, {"error": {"message": "ukuran body tidak valid"}})
                return None
            try:
                req = json.loads(self.rfile.read(length)) if length > 0 else {}
            except ValueError:
                self._send_json(400, {"error": {"message": "body bukan JSON yang valid"}})
                return None
            if not isinstance(req, dict):
                self._send_json(400, {"error": {"message": "body harus objek JSON"}})
                return None
            return req

        def _transcribe(self):
            from .asr import AsrError, iso_language
            ctype = self.headers.get("Content-Type", "")
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length <= 0 or length > MAX_AUDIO_BYTES:
                self._send_json(413 if length > 0 else 400, {"error": {"message": "ukuran body tidak valid (maks 200 MB)"}})
                return
            if not ctype.lower().startswith("multipart/form-data"):
                self._send_json(400, {"error": {"message": "kirim multipart/form-data dengan field 'file'"}})
                return
            form = _parse_multipart(ctype, self.rfile.read(length))
            if "file" not in form or not form["file"][1]:
                self._send_json(400, {"error": {"message": "field 'file' (audio) wajib"}})
                return
            txt = lambda k: form[k][1].decode("utf-8", "replace").strip() if k in form else None   # noqa: E731
            fmt = (txt("response_format") or "json").lower()
            if fmt not in ("json", "text", "verbose_json"):
                self._send_json(400, {"error": {"message": "response_format: json, text, atau verbose_json"}})
                return
            try:
                asr = pool.get_asr() if hasattr(pool, "get_asr") else None
            except AsrError as exc:
                self._send_json(500, {"error": {"message": str(exc)}})
                return
            if asr is None:
                self._send_json(400, {"error": {"message": "tidak ada model speech-to-text; jalankan server dengan "
                                                           "--asr-model <folder Qwen3-ASR> atau taruh di --models-dir"}})
                return
            try:
                r = asr.transcribe_bytes(form["file"][1], filename=form["file"][0] or "audio",
                                         language=txt("language") or None, context=txt("prompt") or None)
            except AsrError as exc:
                self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                return
            except Exception as exc:
                self._send_json(500, {"error": {"message": f"transkripsi gagal: {type(exc).__name__}: {exc}"}})
                return
            pool.total_requests += 1
            if fmt == "text":
                body = (r["text"] + "\n").encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self._send_cors()
                self.end_headers()
                self.wfile.write(body)
                return
            if fmt == "verbose_json":
                self._send_json(200, {"task": "transcribe", "language": (r["language"] or "").lower() or None,
                                      "language_code": iso_language(r["language"]), "duration": r["duration"],
                                      "text": r["text"], "model": asr.info.name, "bihaba_stats": r["stats"]})
                return
            self._send_json(200, {"text": r["text"]})

        def _speech_stream(self, req: dict):
            """TTS bertahap: potongan PCM dikirim begitu tiap kalimat selesai disintesis.
            stream_format "sse" (gaya OpenAI): data: {"type":"speech.audio.delta","audio":<base64 PCM16>} …
            {"type":"speech.audio.done"}; selain itu ("audio" / stream:true): badan mentah audio/pcm atau audio/wav
            (header WAV dengan panjang tak diketahui) sampai koneksi ditutup."""
            import base64
            from .tts import TtsError
            fmt = str(req.get("response_format") or "pcm").lower()
            sse = req.get("stream_format") == "sse"
            if not sse and fmt not in ("pcm", "wav"):
                self._send_json(400, {"error": {"message": "streaming audio: response_format pcm atau wav", "type": "invalid_request_error"}})
                return
            t0 = time.perf_counter()
            try:
                tts = pool.get_tts() if hasattr(pool, "get_tts") else None
                if tts is None:
                    self._send_json(400, {"error": {"message": "text-to-speech tidak aktif (jalankan server dengan --tts-model system)"}})
                    return
                gen = tts.stream(str(req.get("input") or ""), req.get("voice"), req.get("language"), float(req.get("speed") or 1.0))
                first = next(gen, b"")             # kesalahan masukan muncul di sini → masih bisa dijawab JSON
            except (TtsError, ValueError) as exc:
                self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                return
            except Exception as exc:
                self._send_json(500, {"error": {"message": f"text-to-speech gagal: {type(exc).__name__}: {exc}"}})
                return
            sr = tts.backend.sample_rate
            first_ms = round((time.perf_counter() - t0) * 1000, 1)
            self._mx = {"model": tts.name, "ttft_ms": first_ms}
            pool.total_requests += 1
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if sse else ("audio/wav" if fmt == "wav" else "audio/pcm"))
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Bihaba-Sample-Rate", str(sr))
            self.send_header("X-Bihaba-First-Audio-Ms", str(first_ms))
            self._send_cors()
            self.end_headers()
            self.close_connection = True
            total = 0
            try:
                if not sse and fmt == "wav":
                    import struct as _st
                    self.wfile.write(b"RIFF" + _st.pack("<I", 0xFFFFFFFF) + b"WAVEfmt " +
                                     _st.pack("<IHHIIHH", 16, 1, 1, sr, sr * 2, 2, 16) + b"data" + _st.pack("<I", 0xFFFFFFFF))
                chunk = first
                while chunk:
                    total += len(chunk)
                    if sse:
                        ev = {"type": "speech.audio.delta", "audio": base64.b64encode(chunk).decode()}
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                    else:
                        self.wfile.write(chunk)
                    self.wfile.flush()
                    chunk = next(gen, b"")
                if sse:
                    done = {"type": "speech.audio.done", "sample_rate": sr, "duration": round(total / 2 / sr, 3),
                            "first_audio_ms": first_ms, "synth_ms": round((time.perf_counter() - t0) * 1000, 1)}
                    self.wfile.write(f"data: {json.dumps(done)}\n\n".encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:               # header sudah terkirim: laporkan sebisanya lalu tutup
                if sse:
                    try:
                        self.wfile.write(f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n".encode())
                    except OSError:
                        pass
            finally:
                gen.close()

        def _images(self, req: dict):
            """OpenAI /v1/images/generations di atas Mage-Flow-Turbo atau Krea 2 Turbo. Gerbang konten wajib (gagal-tertutup); prompt yang
            ditolak → 400 content_policy_violation tanpa alasan/kategori. Ekstensi: seed, steps. Hanya b64_json."""
            import base64
            import secrets
            try:
                img = pool.get_image() if hasattr(pool, "get_image") else None
            except (MemoryError, RuntimeError, OSError) as exc:
                self._send_json(503, {"error": {"message": f"model gambar tidak bisa dimuat: {exc}"}})
                return
            if img is None:
                self._send_json(400, {"error": {"message": "image generation tidak aktif (jalankan server dengan --image-model)"}})
                return

            def bad(msg):
                self._send_json(400, {"error": {"message": msg, "type": "invalid_request_error"}})
            prompt = req.get("prompt")
            if not isinstance(prompt, str):
                return bad("prompt wajib berupa teks")
            try:
                w, h = (int(v) for v in str(req.get("size") or "1024x1024").lower().split("x"))
                n = int(req.get("n") or 1)
                steps = int(req.get("steps") or getattr(img, "STEPS", 4))
                seed = int(req["seed"]) if req.get("seed") is not None else secrets.randbits(32)
            except (ValueError, TypeError):
                return bad("size harus WxH; n, steps, seed bilangan bulat")
            from .mage import MagePipeline
            size_err = getattr(img, "size_problem", MagePipeline.size_problem)(w, h)
            if size_err:
                return bad(size_err)
            if not 1 <= n <= 4 or not 1 <= steps <= 50:
                return bad("n 1..4, steps 1..50")
            if str(req.get("response_format") or "b64_json") != "b64_json":
                return bad("response_format: hanya b64_json")
            outs = [os.path.join(img.work, "out_%d.png" % i) for i in range(n)]
            seeds = [(seed + i) & 0xFFFFFFFF for i in range(n)]
            try:
                r = img.generate_n(prompt, outs, seeds, w, h, steps)
            except Exception as exc:
                self._send_json(500, {"error": {"message": f"image generation gagal: {type(exc).__name__}: {exc}"}})
                return
            self._mx = {"model": img.name}
            if r["blocked"]:
                for o in outs:
                    try:
                        os.unlink(o)
                    except OSError:
                        pass
                self._send_json(400, {"error": {"message": "Permintaan ditolak oleh filter konten.",
                                                "type": "invalid_request_error", "code": "content_policy_violation"}})
                return
            data = []
            for o, sd in zip(outs, seeds):
                with open(o, "rb") as f:
                    data.append({"b64_json": base64.b64encode(f.read()).decode(), "seed": sd})
                os.unlink(o)
            pool.total_requests += 1
            self._send_json(200, {"created": int(time.time()), "data": data,
                                  "timing": {k: round(r[k], 3) for k in ("load_s", "gate_s", "te_s", "dit_s", "vae_s", "total_s") if k in r}})

        def _do_POST(self):
            if not self._authorized():
                return
            if self.path == "/v1/audio/transcriptions":
                self._transcribe()
                return
            req = self._read_json()
            if req is None:
                return

            if self.path == "/v1/audio/speech" and (req.get("stream") or req.get("stream_format") in ("sse", "audio")):
                self._speech_stream(req)
                return

            if self.path == "/v1/audio/speech":
                from .tts import FORMATS, TtsError
                fmt = str(req.get("response_format") or "wav").lower()
                try:
                    tts = pool.get_tts() if hasattr(pool, "get_tts") else None
                    if tts is None:
                        self._send_json(400, {"error": {"message": "text-to-speech tidak aktif (jalankan server dengan --tts-model system)"}})
                        return
                    body, info = tts.speech(str(req.get("input") or ""), req.get("voice"), req.get("language"),
                                            float(req.get("speed") or 1.0), fmt)
                except (TtsError, ValueError) as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                    return
                except Exception as exc:   # adapter/konverter: jawab JSON, jangan putuskan koneksi tanpa respons
                    self._send_json(500, {"error": {"message": f"text-to-speech gagal: {type(exc).__name__}: {exc}"}})
                    return
                pool.total_requests += 1
                self.send_response(200)
                self.send_header("Content-Type", FORMATS[fmt])
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Bihaba-Duration", str(info["duration"]))
                self.send_header("X-Bihaba-Synth-Ms", str(info["synth_ms"]))
                self.send_header("X-Bihaba-Sample-Rate", str(info["sample_rate"]))
                self._send_cors()
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/v1/images/generations":
                self._images(req)
                return

            if self.path == "/v1/services":
                slot, action, want = req.get("slot"), req.get("action"), req.get("model")
                if slot == "tts" and action in ("load", "unload") and hasattr(pool, "get_tts"):
                    from .tts import TtsError
                    try:
                        if want and action == "load":
                            pool.select_tts(str(want))      # ganti model: yang lama dilepas, yang baru dimuat
                        ok = (pool.get_tts() is not None) if action == "load" else pool.unload_tts()
                        msg = None if ok else ("--tts-model tidak diatur" if action == "load" else "tidak dimuat")
                    except TtsError as exc:
                        ok, msg = False, str(exc)
                    self._send_json(200 if ok else 409, {"ok": ok, "error": msg, "data": pool.services()})
                    return
                if slot != "stt" or action not in ("load", "unload") or not hasattr(pool, "get_asr"):
                    self._send_json(400, {"error": {"message": "slot 'stt' dengan action 'load' atau 'unload' "
                                                               "(slot 'chat' selalu dimuat; ganti model lewat 'model')"}})
                    return
                from .asr import AsrError
                try:
                    if action == "load":
                        if want:
                            pool.select_asr(str(want))
                        ok = pool.get_asr() is not None
                        msg = None if ok else "tidak ada model speech-to-text (--asr-model / --models-dir)"
                    else:
                        ok = pool.unload_asr()
                        msg = None if ok else "tidak dimuat, atau ada sesi live yang masih terbuka"
                except AsrError as exc:
                    ok, msg = False, str(exc)
                self._send_json(200 if ok else 409, {"ok": ok, "error": msg, "data": pool.services()})
                return

            if self.path == "/v1/state/clear":
                with self._session(req) as daemon:
                    res = daemon.clear_state()
                self._send_json(200 if res.get("cleared") else 400, res)
                return

            if self.path == "/v1/state/bake":
                path, err = _state_file(state_dir, req.get("path") or req.get("name"))
                if err:
                    self._send_json(403, {"error": {"message": err}})
                    return
                with self._session(req) as daemon:
                    res = daemon.bake_system_prompt(str(req.get("system", "")), path)
                self._send_json(200 if res.get("baked") else 400, res)
                return

            if self.path in ("/v1/cards/load", "/v1/cards/merge", "/v1/cards/unmerge", "/v1/cards/unload") \
                    and hasattr(pool, "cards_load"):
                if not self._cards_admin_ok():
                    return
                m = req.get("model")
                if self.path == "/v1/cards/load":
                    self._cards_call(pool.cards_load, req.get("name"), req.get("scale"), model=m)
                elif self.path == "/v1/cards/unload":
                    self._cards_call(pool.cards_unload, req.get("name"), model=m)
                elif self.path == "/v1/cards/merge":
                    self._cards_call(pool.cards_merge, req.get("name"), req.get("alpha", 1.0), model=m)
                else:
                    self._cards_call(pool.cards_unmerge, model=m)
                return

            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": "not found"}})
                return

            messages = req.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": {"message": "'messages' wajib berupa list tidak kosong"}})
                return
            try:
                max_tokens = max(1, int(req.get("max_tokens") or req.get("max_completion_tokens") or 512))
                stop = req.get("stop")
                if isinstance(stop, str):
                    stop = [stop]
                gen_kw = dict(
                    max_tokens=max_tokens,
                    temperature=req.get("temperature"),
                    # None = default model (paket modular) → default lama 0.95 / 40 / 0.05 (lihat stream_prompt_ids)
                    top_p=None if req.get("top_p") is None else float(req["top_p"]),
                    top_k=None if req.get("top_k") is None else int(req["top_k"]),
                    min_p=None if req.get("min_p") is None else float(req["min_p"]),
                    rep_penalty=req.get("repetition_penalty"),
                    seed=req.get("seed"),
                    stop=stop,
                )
            except (TypeError, ValueError):
                self._send_json(400, {"error": {"message": "parameter sampling tidak valid"}})
                return
            # Kartu Bihaba Modular: alias model ('X+coding') + field 'cards' — divalidasi sebelum masuk antrean
            try:
                req_cards = pool.request_cards(req.get("model"), req.get("cards")) if hasattr(pool, "request_cards") else {}
            except ValueError as exc:
                self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                return
            if req_cards:
                gen_kw["cards"] = req_cards
            # response_format: {"type":"json_object"} → constrained decoding (hasil dijamin JSON objek valid).
            rf = req.get("response_format")
            rf_type = (rf or {}).get("type") if isinstance(rf, dict) else None
            if rf is not None and rf_type not in ("text", "json_object"):
                self._send_json(400, {"error": {"message": "response_format: hanya 'text' dan 'json_object' (json_schema belum didukung)",
                                                "type": "invalid_request_error"}})
                return
            if rf_type == "json_object":
                gen_kw["json_mode"] = True
            # Function calling: dirender oleh chat template Jinja model (identik dengan HF apply_chat_template)
            try:
                tools, tool_force = validate_tools(req.get("tools"), req.get("tool_choice"))
            except ValueError as exc:
                self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                return
            if tools or tool_force:
                bad = ("n > 1" if req.get("n") not in (None, 1, "1")
                       else "response_format json_object" if rf_type == "json_object" else None)
                if bad:
                    self._send_json(400, {"error": {"message": f"tools + {bad} belum didukung",
                                                    "type": "invalid_request_error"}})
                    return
                if tools:
                    gen_kw["tools"] = tools
                if tool_force:
                    gen_kw["tool_force"] = tool_force
            # P6 best-of-k: 'n' kandidat (1–8). best_of_check TIDAK dijalankan di server (kode model tidak pernah
            # dieksekusi di proses server): klien memilih/menguji kandidat sendiri, atau lewat proses ber-sandbox terpisah.
            if req.get("best_of_check") is not None:
                self._send_json(400, {"error": {"message": "best_of_check tidak dijalankan di server (kode dari model tidak "
                                                           "pernah dieksekusi di sini). Minta n kandidat lalu uji di klien / sandbox.",
                                                "type": "invalid_request_error"}})
                return
            try:
                n_cand = int(req.get("n") or 1)
            except (TypeError, ValueError):
                n_cand = 0
            if not 1 <= n_cand <= 8:
                self._send_json(400, {"error": {"message": "n harus 1–8", "type": "invalid_request_error"}})
                return
            if n_cand > 1 and req.get("stream"):
                self._send_json(400, {"error": {"message": "n > 1 belum didukung untuk stream; kirim tanpa stream",
                                                "type": "invalid_request_error"}})
                return

            def card_stats(st: dict, daemon) -> None:
                lebur = dict(getattr(daemon, "variant", (None, ()))[1] or ())
                if lebur:
                    st["cards"], st["card_mode"] = lebur, "merged"
                elif req_cards:
                    st["cards"], st["card_mode"] = dict(req_cards), "runtime"
                    if len(req_cards) > 1:            # komposisi beberapa kartu: lab masih mengukur manfaatnya
                        st["cards_experimental"] = True
            stream = bool(req.get("stream", False))
            cid = f"chatcmpl-bihaba-{int(time.time() * 1000)}"
            created = int(time.time())

            with self._session(req) as daemon:
                self._mx = {"model": daemon.model_name, "queue_ms": getattr(daemon, "queue_ms", None)}
                if n_cand > 1:
                    t_all = time.monotonic()
                    cands = daemon.complete_n(messages, n_cand, **gen_kw)
                    if cands and "error" in cands[-1]:
                        self._send_json(400, {"error": {"message": cands[-1]["error"], "type": "invalid_request_error"}})
                        return
                    st = dict(cands[0]["stats"])
                    st["queue_ms"] = round(getattr(daemon, "queue_ms", 0.0) or 0.0, 1)
                    st["n"], st["total_ms"] = n_cand, round((time.monotonic() - t_all) * 1000.0, 1)
                    st["candidates"] = [{k: c["stats"].get(k) for k in ("tokens", "tps", "prefill_ms", "reused", "finish_reason",
                                                                       "loop_guard")} for c in cands]
                    card_stats(st, daemon)
                    comp = sum(int(c["stats"].get("tokens", 0) or 0) for c in cands)
                    self._mx.update(tokens_in=st.get("prompt_tokens"), tokens_out=comp, tps=st.get("tps"))
                    self._send_json(200, {
                        "id": cid, "object": "chat.completion", "created": created, "model": daemon.model_name,
                        "choices": [{"index": i, "message": {"role": "assistant", "content": c["text"]},
                                     "finish_reason": c["stats"].get("finish_reason", "stop")} for i, c in enumerate(cands)],
                        "usage": {"prompt_tokens": st.get("prompt_tokens", 0), "completion_tokens": comp,
                                  "total_tokens": st.get("prompt_tokens", 0) + comp},
                        "bihaba_stats": st,
                    })
                    return
                if stream:
                    self.send_response(200)
                    self._send_cors()
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    gen = daemon.stream_tokens(messages, **gen_kw)
                    t_req = time.monotonic()
                    ts = ToolStream(tools) if tools else None

                    def tool_chunks(evs):
                        for x in evs:
                            d = ({"content": x["content"]} if "content" in x else
                                 {"tool_calls": [{"index": x["tool_call"]["index"], "id": x["tool_call"]["id"],
                                                  "type": "function", "function": x["tool_call"]["function"]}]})
                            c = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": daemon.model_name,
                                 "choices": [{"index": 0, "delta": d, "finish_reason": None}]}
                            self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
                        self.wfile.flush()
                    try:
                        for ev in gen:
                            if ts is not None and "delta" in ev:        # tools: teks mengalir, <tool_call> ditahan sampai tutup
                                if "ttft_ms" not in self._mx:
                                    self._mx["ttft_ms"] = (time.monotonic() - t_req) * 1000.0
                                tool_chunks(ts.feed(ev["delta"]))
                                continue
                            if ts is not None and "stats" in ev:
                                tool_chunks(ts.finish())
                            if "delta" in ev and "ttft_ms" not in self._mx:
                                self._mx["ttft_ms"] = (time.monotonic() - t_req) * 1000.0
                            if "stats" in ev:
                                st_ = ev["stats"]
                                self._mx.update(tokens_in=st_.get("prompt_tokens"), tokens_out=st_.get("tokens"), tps=st_.get("tps"))
                            if "delta" in ev:
                                chunk = {"id": cid, "object": "chat.completion.chunk", "created": created,
                                         "model": daemon.model_name,
                                         "choices": [{"index": 0, "delta": {"content": ev["delta"]}, "finish_reason": None}]}
                            elif "error" in ev:
                                chunk = {"error": {"message": ev["error"], "type": "invalid_request_error"}}
                            else:
                                st = ev["stats"]
                                st["queue_ms"] = round(getattr(daemon, "queue_ms", 0.0) or 0.0, 1)
                                card_stats(st, daemon)
                                fin = {"index": 0, "delta": {}, "finish_reason": st.get("finish_reason", "stop")}
                                if ts is not None and ts.n:
                                    fin["finish_reason"] = "tool_calls"
                                if ts is not None and ts.errors:
                                    fin["bihaba_tool_call_error"] = ts.errors
                                chunk = {"id": cid, "object": "chat.completion.chunk", "created": created,
                                         "model": daemon.model_name,
                                         "choices": [fin],
                                         "usage": {"prompt_tokens": st.get("prompt_tokens", 0),
                                                   "completion_tokens": st.get("tokens", 0),
                                                   "total_tokens": st.get("prompt_tokens", 0) + st.get("tokens", 0)},
                                         "bihaba_stats": st}
                            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                            self.wfile.flush()
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass          # klien putus: generator ditutup → daemon membuang sisa output engine
                    finally:
                        gen.close()
                else:
                    parts, st, err = [], {}, None
                    t_req = time.monotonic()
                    for ev in daemon.stream_tokens(messages, **gen_kw):
                        if "delta" in ev:
                            if "ttft_ms" not in self._mx:
                                self._mx["ttft_ms"] = (time.monotonic() - t_req) * 1000.0
                            parts.append(ev["delta"])
                        elif "error" in ev:
                            err = ev["error"]
                        else:
                            st = ev["stats"]
                    if err:
                        self._send_json(400, {"error": {"message": err, "type": "invalid_request_error"}})
                        return
                    st["queue_ms"] = round(getattr(daemon, "queue_ms", 0.0) or 0.0, 1)
                    card_stats(st, daemon)
                    self._mx.update(tokens_in=st.get("prompt_tokens"), tokens_out=st.get("tokens"), tps=st.get("tps"))
                    msg = {"role": "assistant", "content": "".join(parts)}
                    choice = {"index": 0, "message": msg, "finish_reason": st.get("finish_reason", "stop")}
                    if tools:
                        content, calls, errs = parse_tool_calls(msg["content"], tools)
                        msg["content"] = content
                        if calls:
                            msg["tool_calls"] = calls
                            choice["finish_reason"] = "tool_calls"
                        if errs:
                            choice["bihaba_tool_call_error"] = errs
                    self._send_json(200, {
                        "id": cid, "object": "chat.completion", "created": created, "model": daemon.model_name,
                        "choices": [choice],
                        "usage": {"prompt_tokens": st.get("prompt_tokens", 0),
                                  "completion_tokens": st.get("tokens", 0),
                                  "total_tokens": st.get("prompt_tokens", 0) + st.get("tokens", 0)},
                        "bihaba_stats": st,
                    })

    act = pool.active
    exposed = host not in ("127.0.0.1", "localhost", "::1")
    print(f"⚡ bihaba-serve v{__version__} live on http://{host}:{port} (Zero Web Dependencies)")
    print(f"   Active : {act.model_name} (arch={act.arch}, topK={act.active_top_k}, spec=k{act.max_spec}, baked={act.baked_toks} toks)")
    if len(pool.catalog) > 1:
        print(f"   Catalog: {', '.join(pool.catalog.keys())} (hot-swap enabled)")
    print(f"   UI     : http://{'127.0.0.1' if host in ('0.0.0.0', '::') else host}:{port}/  ← buka di browser")
    print(f"   Routes : /v1/chat/completions | /v1/images/generations | /v1/audio/transcriptions | /v1/audio/live (WS) | /v1/audio/assistant (WS) | /v1/audio/speech | /v1/audio/voices | /v1/services | /v1/models | /v1/cards | /v1/state/bake | /v1/state/clear | /health")
    if getattr(pool, "tts_spec", None):
        print(f"   TTS    : {pool.tts_spec} (dimuat saat sintesis pertama)")
    if getattr(pool, 'asr_catalog', {}):
        print(f"   STT    : {', '.join(getattr(pool, 'asr_catalog', {}))} (dimuat saat transkripsi pertama)")
    if os.environ.get("BIHABA_DRAFT"):
        print(f"   Draft  : {'DBagah aktif untuk ' + act.model_name if getattr(act, 'draft', False) else 'DBagah TIDAK aktif untuk ' + act.model_name + ' (alasannya di log engine di atas)'}")
    print(f"   Auth   : {'API key aktif' if api_key else 'TANPA API key'} | CORS: {cors_origin or 'mati'} | "
          f"state-dir: {state_dir or '(bake ke file via HTTP mati)'}")
    ck = os.environ.get("BIHABA_CKPT_DIR")
    print(f"   Ckpt   : {('SSD ' + ck + ' (qwen35; berisi token percakapan)') if ck else 'RAM saja (--ckpt-dir untuk menyimpan ke SSD)'}")
    if exposed and not api_key:
        print("   ⚠ Server terbuka ke jaringan TANPA API key. Siapa pun di jaringan ini bisa memakainya. "
              "Tambahkan --api-key atau pakai --host 127.0.0.1.")
    ThreadingHTTPServer((host, port), Handler).serve_forever()
