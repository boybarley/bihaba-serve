"""
Tes offline (tanpa Mac / Metal / model). Jalankan:  python3 -m unittest discover -s tests -v
Mencakup: emulasi algoritma kernel (top-64 eksak + flag, penalty per baris, estimator α),
keamanan server (path bake, API key, body limit) dan daemon (buang sisa output saat klien putus).
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

NEG = -1e30


# ─── Port 1:1 dari topk_logits_64 (kernels.metal) ──────────────────────────────────────────────
def topk64_emulated(row):
    V = len(row)
    th_v = [[NEG] * 8 for _ in range(256)]
    th_i = [[0] * 8 for _ in range(256)]
    th_ev = [NEG] * 256
    for t in range(256):
        bv, bi, ev = th_v[t], th_i[t], NEG
        for i in range(t, V, 256):
            v = float(row[i])
            if v > bv[7]:
                ev = max(ev, bv[7])
                j = 7
                while j > 0 and bv[j - 1] < v:
                    bv[j], bi[j] = bv[j - 1], bi[j - 1]
                    j -= 1
                bv[j], bi[j] = v, i
            else:
                ev = max(ev, v)
        th_ev[t] = ev

    def sg_select(cands):                      # cands: list of (v, i) per lane-register
        cands = list(cands)
        out = []
        for _ in range(64):
            k = max(range(len(cands)), key=lambda q: (cands[q][0], -q))
            out.append(cands[k])
            cands[k] = (NEG, cands[k][1])
        return out

    s = []
    for sg in range(8):
        lanes = range(sg * 32, sg * 32 + 32)
        s += sg_select([(th_v[t][j], th_i[t][j]) for t in lanes for j in range(8)])
    final = sg_select(s)
    ev_all = max(th_ev)
    flag = ev_all > final[63][0]
    return [v for v, _ in final], [i for _, i in final], flag


def topk64_with_fallback(row):
    vals, ids, flag = topk64_emulated(row)
    if flag:                                   # = cpu_top64 di main.mm
        ids = list(np.argsort(-row.astype(np.float32), kind="stable")[:64])
        vals = [float(row[i]) for i in ids]
    return vals, ids, flag


@unittest.skipIf(np is None, "numpy tidak tersedia")
class TestTop64(unittest.TestCase):
    def check(self, row):
        vals, ids, flag = topk64_with_fallback(row)
        ref = np.sort(row.astype(np.float32))[::-1][:64]
        np.testing.assert_array_equal(np.array(vals, dtype=np.float32), ref)
        self.assertEqual(len(set(ids)), 64)
        for v, i in zip(vals, ids):
            self.assertEqual(np.float32(row[i]), np.float32(v))
        return flag

    def test_random_rows_exact(self):
        rng = np.random.default_rng(0)
        flags = 0
        for _ in range(6):
            flags += self.check(rng.standard_normal(4096 * 3).astype(np.float16))
        self.assertLess(flags, 6)              # fallback jarang pada logit acak

    def test_clustered_forces_flag(self):
        # 64 nilai tertinggi semua jatuh di thread yang sama (stride 256) → hanya 8 per thread bisa lolos.
        row = np.full(256 * 70, -5.0, dtype=np.float16)
        row[np.arange(64) * 256 + 7] = np.linspace(10, 20, 64).astype(np.float16)
        self.assertTrue(self.check(row))

    def test_old_kernel_would_lose_tokens(self):
        # Kasus yang di versi lama (tanpa flag) membuang token benar: tetap eksak sekarang.
        row = np.zeros(256 * 16, dtype=np.float16)
        row[[3, 259, 515, 771, 1027, 1283, 1539, 1795, 2051, 2307]] = 9.0
        self.check(row)


# ─── Port dari build_rep_rows & OrderAlpha (main.mm) ───────────────────────────────────────────
REP_WIN = 64


def build_rep_rows(hist, batch, M, vocab, pen):
    if not (pen > 0 and (pen > 1.0001 or pen < 0.9999)):
        return None
    rows = []
    for m in range(M):
        total = len(hist) + m
        row = []
        for i in range(max(0, total - REP_WIN), total):
            t = hist[i] if i < len(hist) else batch[1 + i - len(hist)]
            if 0 <= t < vocab and t not in row:
                row.append(t)
        rows.append(row)
    return rows


class OrderAlpha:
    def __init__(self):
        self.A = [0.0] * 5
        self.R = [0.0] * 5

    @staticmethod
    def prior(o):
        return 0.4 if o <= 1 else (0.6 if o == 2 else 0.85)

    def alpha(self, o):
        a = (self.A[o] + 4 * self.prior(o)) / (self.A[o] + self.R[o] + 4)
        return min(0.995, max(0.05, a))

    def update(self, o, acc, rejected):
        self.A[o] = 0.9 * self.A[o] + acc
        self.R[o] = 0.9 * self.R[o] + (1.0 if rejected else 0.0)


class TestSpecHelpers(unittest.TestCase):
    def test_rep_rows_include_own_drafts(self):
        hist = [5, 6, 7]
        batch = [7, 100, 101, 102]              # batch[0] = token terakhir (sudah di hist), lalu draft
        rows = build_rep_rows(hist, batch, 4, 1000, 1.1)
        self.assertEqual(rows[0], [5, 6, 7])
        self.assertEqual(rows[1], [5, 6, 7, 100])          # baris 1 melihat draft 1
        self.assertEqual(rows[3], [5, 6, 7, 100, 101, 102])
        self.assertIsNone(build_rep_rows(hist, batch, 4, 1000, 1.0))
        self.assertIsNone(build_rep_rows(hist, batch, 4, 1000, 0.0))   # struct default {} = mati

    def test_rep_rows_window_and_vocab(self):
        hist = list(range(200))
        rows = build_rep_rows(hist + [999999], [0], 1, 1000, 1.2)
        self.assertEqual(len(rows[0]), 63)                 # 64 terakhir minus 1 token di luar vocab
        self.assertNotIn(999999, rows[0])

    def test_alpha_is_geometric(self):
        a = OrderAlpha()
        for _ in range(30):
            a.update(3, 5, True)                           # 5 diterima lalu 1 ditolak
        self.assertAlmostEqual(a.alpha(3), 5 / 6, delta=0.02)
        b = OrderAlpha()
        for _ in range(30):
            b.update(2, 7, False)                          # tak pernah ditolak → mendekati batas atas
        self.assertGreater(b.alpha(2), 0.97)
        self.assertEqual(OrderAlpha().alpha(1), 0.4)       # prior


# ─── Server: path bake, auth, body ─────────────────────────────────────────────────────────────
from bihaba_serve import server as srv  # noqa: E402


class TestStatePath(unittest.TestCase):
    def test_disabled_without_state_dir(self):
        self.assertEqual(srv._state_file(None, None), (None, None))
        p, err = srv._state_file(None, "/etc/passwd")
        self.assertIsNone(p)
        self.assertIn("--state-dir", err)

    def test_traversal_is_neutralized(self):
        with tempfile.TemporaryDirectory() as d:
            for bad in ["../../x", "/etc/cron.d/evil", "..\\..\\x", "a/b/c.tstate"]:
                p, err = srv._state_file(d, bad)
                if p:
                    self.assertEqual(Path(p).parent, Path(d).resolve())
                    self.assertTrue(p.endswith(".tstate"))
            self.assertIsNotNone(srv._state_file(d, "spa ce;rm")[1])
            self.assertIsNotNone(srv._state_file(d, ".hidden")[1])
            p, err = srv._state_file(d, "chat_sys")
            self.assertEqual(Path(p).name, "chat_sys.tstate")


class _FakeDaemon:
    model_name, arch, active_top_k, max_spec, baked_toks, max_seq = "fake", "qwen3_5", 8, 7, 0, 4096

    def __init__(self):
        self.baked_paths = []

    def bake_system_prompt(self, text, path):
        self.baked_paths.append(path)
        return {"baked": True, "tokens": 3}

    def clear_state(self):
        return {"cleared": True, "mb": 70.9}

    def stream_tokens(self, messages, **kw):
        if messages[-1].get("content") == "boom":
            yield {"error": "prompt terlalu panjang"}
            return
        yield {"delta": "halo"}
        yield {"done": True, "stats": {"tokens": 1, "prompt_tokens": 2, "finish_reason": "stop"}, "raw_ids": [1]}


class _FakePool:
    def __init__(self):
        import contextlib, time
        from bihaba_serve.gate import EngineGate
        self.active = _FakeDaemon()
        self.catalog = {}
        self.total_requests = 0
        self.started_at = time.time()
        self.gate = EngineGate()          # gerbang asli: semua tes HTTP ikut melewati antrean
        self._cm = contextlib.contextmanager

    def session(self, model=None, prio="chat", client=None, cancelled=None, on_queued=None):
        import contextlib

        @contextlib.contextmanager
        def cm():
            with self.gate.slot(prio, client, cancelled, on_queued) as tk:
                self.active.queue_ms = tk.wait_ms
                yield self.active
        return cm()


class TestHTTP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import socket
        s = socket.socket(); s.bind(("127.0.0.1", 0)); cls.port = s.getsockname()[1]; s.close()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.pool = _FakePool()
        cls._stdout = sys.stdout
        sys.stdout = io.StringIO()
        threading.Thread(target=srv.run_server, args=(cls.pool, "127.0.0.1", cls.port),
                         kwargs=dict(api_key="rahasia", state_dir=cls.tmp.name), daemon=True).start()
        import time
        for _ in range(50):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{cls.port}/health", timeout=1)
                break
            except Exception:
                time.sleep(0.05)
        sys.stdout = cls._stdout

    def req(self, path, body=None, key="rahasia", raw=None):
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data)
        if key:
            r.add_header("Authorization", f"Bearer {key}")
        try:
            with urllib.request.urlopen(r, timeout=5) as resp:
                return resp.status, json.loads(resp.read() or b"{}")
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def test_metrics_endpoint(self):
        code, _ = self.req("/v1/metrics", key=None)
        self.assertEqual(code, 401)
        code0, m0 = self.req("/v1/metrics")
        self.assertEqual(code0, 200)
        n0 = m0["endpoints"].get("/v1/chat/completions", {}).get("count", 0)
        code, _ = self.req("/v1/chat/completions", {"messages": [{"role": "user", "content": "hai"}]})
        self.assertEqual(code, 200)
        code, _ = self.req("/v1/chat/completions", {"messages": [{"role": "user", "content": "boom"}]})
        self.assertEqual(code, 400)
        for _ in range(100):                                       # dicatat sesudah respons terkirim: tunggu sebentar
            code, m = self.req("/v1/metrics")
            ep = m["endpoints"]["/v1/chat/completions"]
            if ep["count"] >= n0 + 2:
                break
            time.sleep(0.02)
        self.assertEqual(ep["count"], n0 + 2)
        self.assertGreaterEqual(ep["errors"], 1)
        ok = next(r for r in m["recent"] if r["path"] == "/v1/chat/completions" and r["status"] == 200)
        self.assertEqual((ok["model"], ok["tokens_in"], ok["tokens_out"]), ("fake", 2, 1))
        self.assertIsNotNone(ok["ttft_ms"])
        self.assertNotIn("/v1/metrics", m["endpoints"])            # polling UI tidak dihitung
        self.assertTrue(m["access"]["api_key"])
        self.assertIn("processes", m["system"])
        self.assertTrue(any(p["slot"] == "server" for p in m["system"]["processes"]))

    def test_web_ui_served_same_origin(self):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/", timeout=5) as r:
            body = r.read().decode()
            self.assertEqual(r.status, 200)
            self.assertIn("text/html", r.headers["Content-Type"])
        self.assertIn("/v1/chat/completions", body)

    def test_health_is_public(self):
        code, j = self.req("/health", key=None)
        self.assertEqual(code, 200)
        self.assertEqual(j["max_seq"], 4096)

    def test_auth_required(self):
        self.assertEqual(self.req("/v1/models", key=None)[0], 401)
        self.assertEqual(self.req("/v1/models", key="salah")[0], 401)
        self.assertEqual(self.req("/v1/models")[0], 200)

    def test_chat_ok_and_error_propagates(self):
        code, j = self.req("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(code, 200)
        self.assertEqual(j["choices"][0]["message"]["content"], "halo")
        code, j = self.req("/v1/chat/completions", {"messages": [{"role": "user", "content": "boom"}]})
        self.assertEqual(code, 400)
        self.assertIn("terlalu panjang", j["error"]["message"])

    def test_bad_bodies(self):
        self.assertEqual(self.req("/v1/chat/completions", raw=b"{nope")[0], 400)
        self.assertEqual(self.req("/v1/chat/completions", raw=b"[1,2]")[0], 400)
        self.assertEqual(self.req("/v1/chat/completions", {"messages": []})[0], 400)
        self.assertEqual(self.req("/v1/chat/completions", {"messages": [{"content": "x"}], "max_tokens": "abc"})[0], 400)

    def test_clear_state(self):
        self.assertEqual(self.req("/v1/state/clear", {}, key=None)[0], 401)
        code, j = self.req("/v1/state/clear", {})
        self.assertEqual(code, 200)
        self.assertTrue(j["cleared"])

    def test_bake_confined_to_state_dir(self):
        code, _ = self.req("/v1/state/bake", {"system": "x", "path": "../../../tmp/pwn"})
        self.assertEqual(code, 200)
        written = self.pool.active.baked_paths[-1]
        self.assertEqual(Path(written).parent, Path(self.tmp.name).resolve())
        self.assertEqual(Path(written).name, "pwn.tstate")

    def test_transcriptions_without_asr_model(self):
        boundary = "bnd123"
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
                f"Content-Type: audio/wav\r\n\r\nRIFFxxxx\r\n--{boundary}--\r\n").encode()
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/audio/transcriptions", data=body)
        r.add_header("Authorization", "Bearer rahasia")
        r.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(r, timeout=5)
        self.assertEqual(cm.exception.code, 400)
        self.assertIn("speech-to-text", json.loads(cm.exception.read())["error"]["message"])


class TestAsrHelpers(unittest.TestCase):
    def test_multipart(self):
        boundary = "xyz"
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nid\r\n"
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"r.m4a\"\r\n"
                f"Content-Type: audio/mp4\r\n\r\n").encode() + bytes(range(256)) + f"\r\n--{boundary}--\r\n".encode()
        form = srv._parse_multipart(f"multipart/form-data; boundary={boundary}", body)
        self.assertEqual(form["language"][1], b"id")
        self.assertEqual(form["file"][0], "r.m4a")
        self.assertEqual(form["file"][1], bytes(range(256)))

    def test_prompt_text(self):
        from bihaba_serve.asr import prompt_text
        p = prompt_text("Indonesian", None, n_pad=2)
        self.assertEqual(p, "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_pad|>"
                            "<|audio_end|><|im_end|>\n<|im_start|>assistant\nlanguage Indonesian<asr_text>")
        self.assertTrue(prompt_text(None, " istilah: Metal ").startswith("<|im_start|>system\nistilah: Metal\n<|im_end|>"))

    def test_split_points_in_silence(self):
        import array, math
        from bihaba_serve import asr
        sr = asr.SAMPLE_RATE
        pcm = array.array("h", [0]) * (100 * sr)
        for i in range(100 * sr):
            if (i / sr) % 7.0 > 0.4:
                pcm[i] = int(8000 * math.sin(2 * math.pi * 220 * i / sr))
        cuts = asr.split_points(pcm)
        self.assertEqual(cuts[0], 0)
        self.assertEqual(cuts[-1], len(pcm))
        self.assertTrue(all(b - a <= asr.SEG_MAX * sr for a, b in zip(cuts, cuts[1:])))
        self.assertTrue(all((c / sr) % 7.0 <= 0.4 for c in cuts[1:-1]))

    def test_detect_asr(self):
        from bihaba_serve.detector import detect_model
        with tempfile.TemporaryDirectory() as td:
            Path(td, "config.json").write_text(json.dumps({
                "model_type": "qwen3_asr",
                "thinker_config": {"audio_config": {"output_dim": 2048},
                                   "text_config": {"model_type": "qwen3", "hidden_size": 2048, "num_hidden_layers": 28}}}))
            info = detect_model(td)
        self.assertTrue(info.asr)
        self.assertEqual(info.engine, "transformer")
        self.assertEqual(info.hidden_size, 2048)


# ─── Daemon: sisa output engine dibuang saat generator ditutup lebih awal ─────────────────────
FAKE_ENGINE = r'''
import sys, json
for line in sys.stdin:
    req = json.loads(line)
    for t in req["prompt_ids"]:
        print(json.dumps({"tok": t}), flush=True)
    print(json.dumps({"done": True, "tokens": len(req["prompt_ids"])}), flush=True)
'''


class _Tok:
    eos_ids = {0}

    def decode(self, ids):
        return "".join(chr(96 + i) for i in ids)


@unittest.skipIf(os.name == "nt", "butuh pipe POSIX")
class TestDaemonDrain(unittest.TestCase):
    def test_disconnect_does_not_leak_into_next_request(self):
        import subprocess
        from bihaba_serve.daemon import EngineDaemon
        d = object.__new__(EngineDaemon)
        d.proc = subprocess.Popen([sys.executable, "-c", FAKE_ENGINE], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, bufsize=1)
        d.lock = threading.Lock()
        d.tok = _Tok()
        d.default_temp, d.default_rep_pen, d.baked_toks = 0.0, 1.0, 0
        d.can_cancel = False
        try:
            g = d.stream_prompt_ids([1, 2, 3, 4, 5], max_tokens=10)
            self.assertEqual(next(g), {"delta": "a"})
            g.close()                                      # klien putus setelah 1 token
            evs = list(d.stream_prompt_ids([3, 3], max_tokens=10))
            text = "".join(e.get("delta", "") for e in evs)
            self.assertEqual(text, "cc")                   # bukan "bcdecc" seperti di versi lama
            self.assertTrue(evs[-1]["done"])
        finally:
            d.proc.kill(); d.proc.wait(); d.proc.stdin.close(); d.proc.stdout.close()


# ─── Preemption: engine palsu dengan semantik yield qwen35 (SIGUSR2 → berhenti + snapshot, lanjut dari prefix) ───
FAKE_YIELD_ENGINE = r"""
import sys, json, signal, time
flag = {"y": False}
signal.signal(signal.SIGUSR2, lambda *a: flag.__setitem__("y", True))
signal.siginterrupt(signal.SIGUSR2, False)
snaps = []
nxt = lambda ctx: (sum(ctx) * 31 + len(ctx)) % 25 + 1        # "model" deterministik dari seluruh konteks; 0 = eos
for line in sys.stdin:
    req = json.loads(line)
    flag["y"] = False
    pids = req["prompt_ids"]
    reused = max([len(s) for s in snaps if len(s) < len(pids) and pids[:len(s)] == s] or [0])
    ctx = list(pids); toks = []
    for _ in range(req["max_tokens"]):
        if toks and flag["y"]:
            break
        t = nxt(ctx); toks.append(t); ctx.append(t)
        print(json.dumps({"tok": t}), flush=True)
        time.sleep(0.005)
    print(json.dumps({"done": True, "tokens": max(0, len(toks) - 1), "reused": reused,
                      "cancelled": flag["y"]}), flush=True)
    if flag["y"]:
        snaps.append(pids + toks[:-1])
"""


@unittest.skipIf(os.name == "nt", "butuh sinyal POSIX")
class TestPreemptDaemon(unittest.TestCase):
    def _daemon(self):
        import subprocess
        from bihaba_serve.daemon import EngineDaemon
        d = object.__new__(EngineDaemon)
        d.proc = subprocess.Popen([sys.executable, "-c", FAKE_YIELD_ENGINE], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, bufsize=1)
        d.lock = threading.Lock()
        d.tok = _Tok()
        d.default_temp, d.default_rep_pen, d.baked_toks = 0.0, 1.0, 0
        d.can_cancel, d.can_yield = True, True
        self.addCleanup(lambda: (d.proc.kill(), d.proc.wait(), d.proc.stdin.close(), d.proc.stdout.close()))
        return d

    class Hook:
        def __init__(self, after=5, times=1, same=True):
            self.n, self.after, self.times, self.same, self.asked, self.paused = 0, after, times, same, 0, 0

        def should(self):
            self.asked += 1
            self.n += 1
            return self.paused < self.times and self.n >= self.after

        def pause(self):
            import time as _t
            self.paused += 1
            self.n = 0
            _t.sleep(0.03)
            return self.same

    def _run(self, d, **kw):
        evs = list(d.stream_prompt_ids([1, 2, 3], max_tokens=40, **kw))
        return "".join(e.get("delta", "") for e in evs), evs

    def test_resume_is_seamless_and_reuses_snapshot(self):
        d = self._daemon()
        ref, ev_ref = self._run(d)
        d.preempt = h = self.Hook(after=5, times=2)
        txt, evs = self._run(d)
        self.assertEqual(h.paused, 2)
        self.assertEqual(txt, ref)                                  # teks identik dengan tanpa sela
        done = evs[-1]
        self.assertEqual(done["raw_ids"], ev_ref[-1]["raw_ids"])
        st = done["stats"]
        self.assertEqual((st["preempted"], st["tokens"], st["prompt_toks"], st["finish_reason"]), (2, 39, 3, "length"))
        self.assertGreater(st["paused_ms"], 40)
        self.assertGreater(st["reused"], 3)                         # lanjutan me-restore snapshot, bukan prefill penuh

    def test_not_preempted_with_seed_or_rep_penalty_and_model_swap_errors(self):
        d = self._daemon()
        d.preempt = h = self.Hook(after=1)
        self._run(d, seed=7)
        self._run(d, rep_penalty=1.1)
        self.assertEqual((h.asked, h.paused), (0, 0))               # tidak ditanya sama sekali
        d.preempt = self.Hook(after=3, same=False)
        txt, evs = self._run(d)
        self.assertIn("error", evs[-1])
        evs2 = list(d.stream_prompt_ids([2], max_tokens=3))         # tidak ada sisa output yang bocor
        self.assertTrue(evs2[-1]["done"])
        self.assertEqual(len(evs2[-1]["raw_ids"]), 3)


    def test_voice_through_real_session_on_same_daemon(self):
        """Ujung ke ujung dengan ModelPool.session asli: chat panjang disela giliran suara pada daemon yang SAMA
        (dulu macet: generator yang dijeda masih memegang kunci pipa engine)."""
        import time as _t
        from bihaba_serve.daemon import ModelPool
        from bihaba_serve.gate import EngineGate
        d = self._daemon()
        d.model_name = "palsu"
        ref, ev_ref = self._run(d)
        pool = object.__new__(ModelPool)
        pool.gate, pool.gen_lock, pool.pool_lock = EngineGate(), threading.RLock(), threading.Lock()
        pool.active, pool.catalog, pool.total_requests = d, {}, 0
        out = {}

        def chat():
            with pool.session(prio="chat", client="A") as dd:
                out["A"] = list(dd.stream_prompt_ids([1, 2, 3], max_tokens=40))

        def voice():
            with pool.session(prio="voice", client="V") as dd:
                out["V_t"] = _t.monotonic()
                out["V"] = list(dd.stream_prompt_ids([4], max_tokens=5))
        ta = threading.Thread(target=chat, daemon=True); ta.start()
        while pool.gate.snapshot()["running"] is None:
            _t.sleep(0.002)
        _t.sleep(0.03)
        t_in = _t.monotonic()
        tv = threading.Thread(target=voice, daemon=True); tv.start()
        tv.join(5); ta.join(5)
        self.assertFalse(tv.is_alive() or ta.is_alive(), "macet (deadlock)")
        # Suara masuk di batas token, tidak menunggu chat: dibuktikan oleh hitungan preempted di bawah. Batas waktu
        # hanya menangkap tunggu kasar; runner CI GitHub berisik (terukur 0.1035 s pada batas lama 0.1 s).
        self.assertLess(out["V_t"] - t_in, 0.5)
        self.assertTrue(out["V"][-1]["done"])
        self.assertEqual("".join(e.get("delta", "") for e in out["A"]), ref)
        self.assertEqual(out["A"][-1]["stats"]["preempted"], 1)
        self.assertEqual(pool.gate.snapshot()["preempted"], 1)


class TestPartialBudget(unittest.TestCase):
    """STT live: partial dijarangkan hanya selama engine chat sibuk (cek_beban: 1 pembicara = chat lain −20%)."""

    def test_interval_follows_engine_busy_and_cost(self):
        from bihaba_serve import live as L
        busy = [False]
        s = object.__new__(L.LiveSession)
        s.engine_busy, s.partial_cost = (lambda: busy[0]), 0.0
        self.assertEqual(s._partial_every(), L.PARTIAL_EVERY)          # belum ada biaya terukur
        s.partial_cost = 0.3
        self.assertEqual(s._partial_every(), L.PARTIAL_EVERY)          # engine kosong: tetap 0,8 s
        busy[0] = True
        self.assertAlmostEqual(s._partial_every(), 0.3 / L.PARTIAL_BUDGET)   # sibuk: ±10% waktu GPU → 3 s
        s.partial_cost = 0.05
        self.assertEqual(s._partial_every(), L.PARTIAL_EVERY)          # partial murah: tidak perlu dijarangkan
        s.engine_busy = None
        s.partial_cost = 0.3
        self.assertEqual(s._partial_every(), L.PARTIAL_EVERY)          # tanpa kait (klien lama/tes): perilaku lama

        def boom():
            raise RuntimeError("x")
        s.engine_busy = boom
        self.assertEqual(s._partial_every(), L.PARTIAL_EVERY)          # kait error tidak mematikan STT

    def test_gate_busy_and_wiring(self):
        from bihaba_serve.gate import EngineGate
        g = EngineGate()
        self.assertFalse(g.busy)
        with g.slot(client="A"):
            self.assertTrue(g.busy)
        self.assertFalse(g.busy)
        root = Path(__file__).resolve().parents[1] / "python/bihaba_serve"
        self.assertIn("gate.busy", (root / "server.py").read_text())    # /v1/audio/live
        self.assertIn("gate.busy", (root / "voice.py").read_text())     # asisten suara


def _write_st(path, tensors: dict, meta: dict | None = None):
    """Tulis safetensors kecil (stdlib): tensors = {nama: (dtype, shape)}, isi nol."""
    import json as _j, struct as _s
    size = {"F32": 4, "BF16": 2, "F16": 2}
    hdr, off = {}, 0
    for k, (dt, shape) in tensors.items():
        n = size[dt]
        for d in shape:
            n *= d
        hdr[k] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + n]}
        off += n
    if meta is not None:
        hdr["__metadata__"] = {k: (v if isinstance(v, str) else _j.dumps(v)) for k, v in meta.items()}
    hb = _j.dumps(hdr).encode()
    with open(path, "wb") as f:
        f.write(_s.pack("<Q", len(hb)) + hb + b"\0" * off)


class TestCards(unittest.TestCase):
    """Kartu Bihaba Modular (bihaba-card/1): rank/layer/modul dari tensor, validasi, base_hash, adapter mlx-lm."""

    def _card(self, path, layers, rank=16, keys=("q_proj", "down_proj"), meta=None, dtype="F32", drop=None):
        dims = {"q_proj": (896, 896), "k_proj": (896, 128), "down_proj": (2560, 896), "gate_proj": (896, 2560)}
        t = {}
        for l in layers:
            for k in keys:
                grp = "mlp" if k in ("down_proj", "gate_proj", "up_proj") else "self_attn"
                din, dout = dims[k]
                pth = f"model.layers.{l}.{grp}.{k}"
                t[pth + ".a"] = (dtype, (din, rank))
                t[pth + ".b"] = (dtype, (rank, dout))
        if drop:
            t.pop(drop)
        m = {"format": "bihaba-card/1", "domain": Path(path).stem, "version": "v1", "rank": str(rank),
             "scale": "2.0", "base_hash": "sha256:abc", "crown_start": str(layers[0])}
        m.update(meta or {})
        _write_st(path, t, m)

    def test_native_card_reads_shape_from_tensors(self):
        import tempfile
        from bihaba_serve import cards as C
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "coding.safetensors"
            self._card(p, range(9, 28))
            c = C.load_card(p)
            self.assertEqual((c.name, c.kind, c.rank, c.scale, c.version), ("coding", "native", 16, 2.0, "v1"))
            self.assertEqual(c.layers, list(range(9, 28)))
            self.assertEqual(c.keys, ["down_proj", "q_proj"])
            m = c.modules["model.layers.9.mlp.down_proj"]
            self.assertEqual((m.layer, m.key, m.din, m.dout), (9, "down_proj", 2560, 896))
            self.assertIn("layer 9–27", c.summary())
            p2 = Path(td) / "indo.safetensors"                    # kartu berikutnya: rank 64, layer lain
            self._card(p2, [3, 5, 20], rank=64, keys=("k_proj", "gate_proj"))
            c2 = C.load_card(p2)
            self.assertEqual((c2.rank, c2.layers, c2.keys), (64, [3, 5, 20], ["gate_proj", "k_proj"]))
            self.assertIn("layer 3,5,20", c2.summary())

    def test_invalid_cards_are_refused(self):
        import tempfile
        from bihaba_serve import cards as C
        with tempfile.TemporaryDirectory() as td:
            cases = {
                "pasangan": dict(drop="model.layers.9.self_attn.q_proj.b"),
                "dtype": dict(dtype="BF16"),
                "metarank": dict(meta={"rank": "8"}),
                "format": dict(meta={"format": "bihaba-card/2"}),
            }
            for name, kw in cases.items():
                p = Path(td) / f"{name}.safetensors"
                self._card(p, [9, 10], **kw)
                with self.assertRaises(C.CardError, msg=name):
                    C.load_card(p)
            p = Path(td) / "campur.safetensors"                   # rank tidak seragam
            _write_st(p, {"model.layers.9.self_attn.q_proj.a": ("F32", (896, 16)),
                          "model.layers.9.self_attn.q_proj.b": ("F32", (16, 896)),
                          "model.layers.10.self_attn.q_proj.a": ("F32", (896, 32)),
                          "model.layers.10.self_attn.q_proj.b": ("F32", (32, 896))}, {"scale": "2.0"})
            with self.assertRaises(C.CardError):
                C.load_card(p)

    def test_bank_notes_and_mlx_adapter(self):
        import json as _j
        import tempfile
        from bihaba_serve import cards as C
        with tempfile.TemporaryDirectory() as td:
            bank = Path(td) / "cards"
            bank.mkdir()
            self._card(bank / "coding.safetensors", range(9, 12))
            (bank / "meta.json").write_text(_j.dumps({"format": "bihaba-card/1", "base_hash": "sha256:abc",
                                                      "crown_start": 8, "rank": 16, "scale": 2.0,
                                                      "keys": ["q_proj", "down_proj"], "domains": ["coding"]}))
            b = C.load_bank(bank)
            self.assertEqual(list(b.cards), ["coding"])
            self.assertTrue(any("crown_start 8" in n for n in b.notes))   # meta beda dari tensor: dicatat
            (bank / "meta.json").write_text(_j.dumps({"format": "bihaba-card/1", "base_hash": "sha256:lain",
                                                      "domains": ["coding"]}))
            with self.assertRaises(C.CardError):                         # hash kartu ≠ hash bank
                C.load_bank(bank)
            (bank / "meta.json").write_text(_j.dumps({"format": "bihaba-card/1", "domains": ["coding", "indo"]}))
            with self.assertRaises(C.CardError):                         # kartu tercantum tetapi tidak ada
                C.load_bank(bank)
            ad = Path(td) / "coding-adapter"
            ad.mkdir()
            _write_st(ad / "adapters.safetensors", {"model.layers.9.self_attn.q_proj.lora_a": ("F32", (896, 16)),
                                                    "model.layers.9.self_attn.q_proj.lora_b": ("F32", (16, 896))})
            with self.assertRaises(C.CardError):                         # tanpa skala
                C.load_card(ad)
            (ad / "adapter_config.json").write_text(_j.dumps({"lora_parameters": {"rank": 16, "scale": 2.0}}))
            m = C.load_card(ad)
            self.assertEqual((m.kind, m.rank, m.scale, m.layers, m.base_hash), ("mlx", 16, 2.0, [9], None))

    def test_base_hash_definition_cache_and_refusal(self):
        import hashlib
        import json as _j
        import os
        import tempfile
        import time as _t
        from bihaba_serve import cards as C
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "base"
            base.mkdir()
            (base / "model-00002.safetensors").write_bytes(b"dua" * 1000)
            (base / "model-00001.safetensors").write_bytes(b"satu" * 1000)
            (base / "config.json").write_text(_j.dumps({"model_type": "qwen3"}))
            h = hashlib.sha256()
            for n in ("model-00001.safetensors", "model-00002.safetensors"):   # urut nama; nama lalu byte
                h.update(n.encode())
                h.update((base / n).read_bytes())
            want = "sha256:" + h.hexdigest()
            old = os.environ.get("BIHABA_CACHE_DIR")
            os.environ["BIHABA_CACHE_DIR"] = str(Path(td) / "cache")
            try:
                self.assertEqual(C.base_hash(base), want)
                self.assertTrue((Path(td) / "cache" / "base_hash.json").exists())
                self.assertEqual(C.base_hash(base), want)                # dari cache
                _t.sleep(0.01)
                (base / "model-00002.safetensors").write_bytes(b"DUA" * 1000)   # isi berubah → hash dihitung ulang
                self.assertNotEqual(C.base_hash(base), want)
                card = C.Card("coding", Path("x"), "native", 16, 2.0, {}, base_hash=want)
                with self.assertRaises(C.CardError):
                    C.check_card_for_base(card, base)
                card.base_hash = C.base_hash(base)
                self.assertEqual(C.check_card_for_base(card, base), [])
                (base / "config.json").write_text(_j.dumps({"quantization": {"bits": 4, "group_size": 64}}))
                self.assertTrue(any("4-bit" in w for w in C.check_card_for_base(card, base)))
            finally:
                if old is None:
                    os.environ.pop("BIHABA_CACHE_DIR", None)
                else:
                    os.environ["BIHABA_CACHE_DIR"] = old


class TestLoraEngineContract(unittest.TestCase):
    """Kartu di engine transformer: kernel ada, struct parameter C++ = Metal, argumen CLI tersedia."""

    def test_params_struct_matches_metal(self):
        import re
        root = Path(__file__).resolve().parents[1]
        k = (root / "engines/transformer/kernels.metal").read_text()
        m = (root / "engines/transformer/main.mm").read_text()
        self.assertIn("kernel void lora_down(", k)
        self.assertIn("kernel void lora_up_add(", k)
        norm = lambda body: re.findall(r"(int|float)\s+([\w\s,]+?);", body)   # noqa: E731
        flat = lambda body: [(t, n.strip()) for t, ns in norm(body) for n in ns.split(",")]   # noqa: E731
        for name in ("LoraParams", "LoraNormParams", "LoraSiluParams", "LoraDownTParams", "LoraEpi"):
            metal = re.search(r"struct %s \{([^}]*)\}" % name, k).group(1)
            host = re.search(r"struct %sH \{([^}]*)\}" % name, m).group(1)
            self.assertEqual(flat(metal), flat(host), name)
        for kern in ("rms_norm_lora", "silu_mul_lora", "lora_down_t"):
            self.assertIn(f"kernel void {kern}(", k)
        for inst in ("dmv_bf16_lora_1", "dmv_bf16_lora_8_add"):
            self.assertIn(f'host_name("{inst}")', k)
        # batas memori threadgroup kernel terfusi = batas yang dicek host sebelum memakai jalur terfusi
        self.assertIn("#define LORA_MAX_DIM   8192", k)
        self.assertIn("#define LORA_MAX_INTER 12288", k)
        self.assertIn("dim > 8192 || dense_inter > 12288", m)
        for arg in ("--card", "--card-check", "--lora-test", "--lora-layer", "--lora-key", "--lora-mult"):
            self.assertIn(f'"{arg}"', m)
        self.assertIn('#include "lora.h"', m)

    def test_runtime_and_merge_contract(self):
        root = Path(__file__).resolve().parents[1]
        m = (root / "engines/transformer/main.mm").read_text()
        # kartu dipasang PER REQUEST, sebelum perintah apa pun (bake/clear/generate) → tidak terbawa dari request lalu
        i_set = m.index('eng.set_active_cards(req[@"cards"]')
        i_cmd = m.index('NSString* cmd = req[@"cmd"];')
        self.assertLess(i_set, i_cmd)
        self.assertIn("if (live_sig != lora_sig) cached_ids.clear();", m)      # KV live hanya untuk set kartu yang sama
        self.assertIn("snap_sig == lora_sig", m)                               # ram_snap juga
        self.assertIn('"--merge"', m)
        self.assertIn("if (q->bits != 16)", m)                                  # lebur: hanya base bf16 dulu
        self.assertIn("const bool lo = !lora_act.empty() && lora_layer_on[size_t(l)];", m)   # tanpa kartu: jalur lama

    def test_daemon_passes_cards(self):
        import subprocess
        import tempfile
        from bihaba_serve.daemon import EngineDaemon
        with tempfile.TemporaryDirectory() as td:
            rec = Path(td) / "req.jsonl"
            eng = ("import sys, json\n"
                   f"rec = open({str(rec)!r}, 'a')\n"
                   "for line in sys.stdin:\n"
                   "    rec.write(line); rec.flush()\n"
                   "    print(json.dumps({'tok': 5}), flush=True)\n"
                   "    print(json.dumps({'done': True, 'tokens': 0}), flush=True)\n")
            d = object.__new__(EngineDaemon)
            d.proc = subprocess.Popen([sys.executable, "-c", eng], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      text=True, bufsize=1)
            d.lock = threading.Lock()
            d.tok = _Tok()
            d.default_temp, d.default_rep_pen, d.baked_toks = 0.0, 1.0, 0
            d.can_cancel = d.can_yield = False
            try:
                list(d.stream_prompt_ids([1, 2], max_tokens=2, cards={"coding": 1}))
                list(d.stream_prompt_ids([1, 2], max_tokens=2))
            finally:
                d.proc.stdin.close(); d.proc.wait(5); d.proc.stdout.close()
            reqs = [json.loads(x) for x in rec.read_text().splitlines()]
            self.assertEqual(reqs[0]["cards"], {"coding": 1.0})
            self.assertNotIn("cards", reqs[1])                                  # tanpa kartu: field tidak dikirim


class TestPreemptGate(unittest.TestCase):
    def test_voice_preempts_and_chat_resumes_first(self):
        import time as _t
        from bihaba_serve.gate import EngineGate
        g = EngineGate(max_queue=0, timeout_s=0, per_client=0)
        log, go = [], threading.Event()

        def chat_long():
            with g.slot(client="A") as tk:
                log.append("A1")
                while not g.should_yield(tk):
                    _t.sleep(0.005)
                g.resume_wait(tk)
                log.append("A2")

        def other(label, **kw):
            with g.slot(**kw):
                log.append(label)
        ta = threading.Thread(target=chat_long); ta.start()
        while not log:
            _t.sleep(0.005)
        tb = threading.Thread(target=other, args=("B",), kwargs={"client": "B"}); tb.start()
        while g.queued < 1:
            _t.sleep(0.005)
        _t.sleep(0.05)
        self.assertEqual(log, ["A1"])                               # chat lain TIDAK menyela tanpa slice
        tv = threading.Thread(target=other, args=("V",), kwargs={"client": "V", "prio": "voice"}); tv.start()
        for t in (ta, tb, tv):
            t.join(5)
        self.assertEqual(log, ["A1", "V", "A2", "B"])               # suara menyela; A lanjut sebelum B
        snap = g.snapshot()
        self.assertEqual((snap["preempted"], snap["served"], snap["queued"], snap["busy"]), (1, 3, 0, False))

    def test_slice_alternates_same_priority(self):
        import time as _t
        from bihaba_serve.gate import EngineGate
        g = EngineGate(max_queue=0, timeout_s=0, per_client=0, slice_s=0.05)
        log = []

        def chat(label, steps):
            with g.slot(client=label) as tk:
                for i in range(steps):
                    log.append(label)
                    _t.sleep(0.02)
                    if g.should_yield(tk):
                        g.resume_wait(tk)
        ta = threading.Thread(target=chat, args=("A", 12)); ta.start()
        while not log:
            _t.sleep(0.005)
        tb = threading.Thread(target=chat, args=("B", 12)); tb.start()
        ta.join(10); tb.join(10)
        first_b = log.index("B")
        self.assertLess(first_b, 8)                                 # B tidak menunggu A selesai (12 langkah)
        self.assertEqual(log.count("A"), 12); self.assertEqual(log.count("B"), 12)
        self.assertGreaterEqual(g.snapshot()["preempted"], 2)

    def test_cancel_while_paused_releases_cleanly(self):
        import time as _t
        from bihaba_serve.gate import Cancelled, EngineGate
        g = EngineGate()
        gone, res = threading.Event(), []

        def chat():
            try:
                with g.slot(client="A") as tk:
                    while not g.should_yield(tk):
                        _t.sleep(0.005)
                    g.resume_wait(tk, cancelled=gone.is_set)
            except Cancelled:
                res.append("cancelled")
        rel = threading.Event()

        def voice():
            with g.slot(client="V", prio="voice"):
                gone.set()                                          # klien A putus selama jeda
                rel.wait(5)
        ta = threading.Thread(target=chat); ta.start()
        _t.sleep(0.05)
        tv = threading.Thread(target=voice); tv.start()
        ta.join(5)
        self.assertEqual(res, ["cancelled"])
        self.assertTrue(g.snapshot()["busy"])                       # slot suara tidak terganggu oleh _leave A
        rel.set(); tv.join(5)
        self.assertFalse(g.snapshot()["busy"])
        with g.slot(client="Z") as tk:
            self.assertLess(tk.wait_ms, 100)

    def test_pool_pause_releases_gen_lock(self):
        from bihaba_serve.daemon import _Preempt
        from bihaba_serve.gate import EngineGate

        class P:
            pass
        pool = P(); pool.gen_lock = threading.RLock(); pool.gate = EngineGate(); pool.active = d = object()
        got = []
        with pool.gate.slot(client="A") as tk:
            pool.gen_lock.acquire()
            held = [True]
            hook = _Preempt(pool, tk, d, None, held)

            def voice():
                with pool.gate.slot(client="V", prio="voice"):
                    with pool.gen_lock:                             # tidak macet: pause() melepas gen_lock
                        got.append("V")
            tv = threading.Thread(target=voice); tv.start()
            while pool.gate.queued < 1:
                pass
            self.assertTrue(hook.should())
            self.assertTrue(hook.pause())
            self.assertEqual(got, ["V"])
            self.assertTrue(held[0])
            pool.gen_lock.release()
            tv.join(5)


# ─── Port dari dequant_gen16_to_tg (MMA 3/6/8-bit) vs unpack referensi ─────────────────────────
def pack_mlx(q, bits):
    """Bit-stream LSB-first, sama dengan mlx.core.quantize."""
    acc, n, words = 0, 0, []
    for v in q:
        acc |= int(v) << n
        n += bits
        while n >= 32:
            words.append(acc & 0xFFFFFFFF); acc >>= 32; n -= 32
    if n:
        words.append(acc & 0xFFFFFFFF)
    return words


def dequant_gen16(wrow, k, bits):
    mask = (1 << bits) - 1
    nw = (16 * bits + 31) // 32 + 1
    bit0 = k * bits
    base, sh = bit0 >> 5, bit0 & 31
    a = [(wrow[base + i] if i * 32 < sh + 16 * bits else 0) for i in range(nw)]
    out = []
    for j in range(16):
        pos = sh + j * bits
        wi, o = pos >> 5, pos & 31
        q = a[wi] >> o
        if o + bits > 32:
            q |= (a[wi + 1] << (32 - o)) & 0xFFFFFFFF
        out.append(q & mask)
    return out


@unittest.skipIf(np is None, "numpy tidak tersedia")
class TestGenericDequant(unittest.TestCase):
    def test_bits_3_6_8(self):
        rng = np.random.default_rng(1)
        for bits in (3, 6, 8):
            K = 256
            q = rng.integers(0, 1 << bits, size=K)
            w = pack_mlx(q, bits)
            self.assertEqual(len(w), K * bits // 32)            # = row_words di kernel
            for k in range(0, K, 16):
                self.assertEqual(dequant_gen16(w, k, bits), list(q[k:k + 16]), (bits, k))


# ─── Streaming: detokenizer inkremental, filter stop, cache sesi token-eksak ──────────────────
from bihaba_serve.daemon import EngineDaemon, StopFilter, StreamDecoder  # noqa: E402
from bihaba_serve.templates import format_messages  # noqa: E402

_SPECIAL = {"<|im_start|>": 1000, "<|im_end|>": 1001, "<think>": 1002, "</think>": 1003}
_SPECIAL_INV = {v: k for k, v in _SPECIAL.items()}


class _CharTok:
    """Tokenizer mainan: token khusus utuh, karakter lain = ord(c). Cukup untuk logika prefix/LCP."""
    template = "qwen35"
    eos_ids = {1001}

    def encode_raw(self, text):
        out, i = [], 0
        while i < len(text):
            for sp, tid in _SPECIAL.items():
                if text.startswith(sp, i):
                    out.append(tid); i += len(sp); break
            else:
                out.append(ord(text[i])); i += 1
        return out

    def decode(self, ids):
        return "".join(chr(t) for t in ids if t not in _SPECIAL_INV)

    def token_id(self, text):
        return _SPECIAL.get(text)

    def format_chat_with_prefix(self, messages, enable_thinking=False):
        sys_s, full = format_messages(messages, template=self.template, enable_thinking=enable_thinking)
        return self.encode_raw(full), 0


# Engine palsu dengan semantik cache yang sama dengan engine asli: state = prompt + token keluaran kecuali
# yang terakhir; cache live dipakai hanya bila state lama adalah prefix utuh prompt baru.
FAKE_CACHE_ENGINE = r"""
import sys, json
cached = []
for line in sys.stdin:
    req = json.loads(line)
    pids = req["prompt_ids"]
    reused = len(cached) if cached and pids[:len(cached)] == cached else 0
    out = [ord(c) for c in "Halo!"] + [1001]
    for t in out:
        print(json.dumps({"tok": t}), flush=True)
    cached = pids + out[:-1]
    print(json.dumps({"done": True, "tokens": len(out), "reused": reused}), flush=True)
"""

# 1.8.1.dev7: engine palsu dengan snapshot akhir giliran (snap_end) — reused = prefix terpanjang dari state live / snapshot
FAKE_SNAP_ENGINE = r"""
import sys, json
cached, snaps = [], []
for line in sys.stdin:
    req = json.loads(line)
    pids = req["prompt_ids"]
    reused = 0
    for c in [cached] + snaps:
        if c and len(c) < len(pids) and pids[:len(c)] == c:
            reused = max(reused, len(c))
    out = [ord(c) for c in "Halo!"] + [1001]
    for t in out:
        print(json.dumps({"tok": t}), flush=True)
    cached = pids + out[:-1]
    if req.get("snap_end"):
        snaps.append(list(cached))
    print(json.dumps({"done": True, "tokens": len(out), "reused": reused}), flush=True)
"""


class TestStreaming(unittest.TestCase):
    def test_stop_filter_holds_partial_stop(self):
        f = StopFilter(["\nUser:"])
        sent = ""
        for piece in ["Jawab", "an.\nUs", "er: lagi"]:
            out, hit = f.feed(piece)
            sent += out
            if hit:
                break
        self.assertTrue(hit)
        self.assertEqual(sent, "Jawaban.")          # potongan "\nUs" tidak pernah terkirim
        g = StopFilter(["###"])
        out, hit = g.feed("a#b#")
        self.assertEqual((out, hit), ("a#b", False))
        self.assertEqual(g.flush(), "#")

    def test_session_policy_per_engine(self):
        from bihaba_serve.daemon import SESSION_CACHE_BY_ENGINE
        self.assertTrue(SESSION_CACHE_BY_ENGINE["qwen35"])        # sesi token-persis (checkpoint = cadangan kanonik)
        self.assertFalse(SESSION_CACHE_BY_ENGINE["transformer"])  # model kecil: jawaban kanonik

    def test_context_overflow_is_clear_error(self):
        d = object.__new__(EngineDaemon)
        d.max_seq, d.default_temp, d.default_rep_pen = 32, 0.0, 1.0
        evs = list(d.stream_prompt_ids(list(range(30)), max_tokens=1024))
        self.assertEqual(len(evs), 1)
        self.assertIn("--max-seq", evs[0]["error"])

    def test_stream_decoder_matches_full_decode(self):
        tok = _CharTok()
        ids = tok.encode_raw("Halo dunia, apa kabar?")
        d = StreamDecoder(tok)
        self.assertEqual("".join(d.push(t) for t in ids), tok.decode(ids))

    @unittest.skipIf(os.name == "nt", "butuh pipe POSIX")
    def test_session_cache_hits_on_second_turn(self):
        import subprocess
        d = object.__new__(EngineDaemon)
        d.proc = subprocess.Popen([sys.executable, "-c", FAKE_CACHE_ENGINE], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, bufsize=1)
        d.lock = threading.Lock()
        d.tok = _CharTok()
        d.default_temp, d.default_rep_pen, d.baked_toks = 0.0, 1.0, 0
        d.enable_thinking, d.session_cache, d._sess, d.can_cancel = False, True, None, False
        d._im_end = 1001
        try:
            conv = [{"role": "system", "content": "Kamu asisten."}, {"role": "user", "content": "Hai"}]
            ev1 = list(d.stream_tokens(conv, max_tokens=50))
            self.assertEqual(ev1[-1]["stats"]["reused"], 0)
            # Klien mengirim balik jawaban (tanpa blok think, spasi dipangkas) + pesan baru
            conv2 = conv + [{"role": "assistant", "content": " Halo! "}, {"role": "user", "content": "Apa kabar?"}]
            # Bukti bug lama: render ulang kanonik TIDAK memuat state engine sebagai prefix
            canon, _ = d.tok.format_chat_with_prefix(conv2)
            first, _ = d.tok.format_chat_with_prefix(conv)
            state = first + d.tok.encode_raw("Halo!")
            self.assertNotEqual(canon[:len(state)], state)
            ev2 = list(d.stream_tokens(conv2, max_tokens=50))
            st = ev2[-1]["stats"]
            self.assertTrue(st["session_hit"])
            self.assertEqual(st["reused"], len(state))     # seluruh riwayat dipakai ulang, hanya ekor diproses
            # Percakapan lain (riwayat berbeda) → tidak memakai sesi
            ev3 = list(d.stream_tokens([{"role": "user", "content": "Topik baru"}], max_tokens=50))
            self.assertFalse(ev3[-1]["stats"]["session_hit"])
        finally:
            d.proc.kill(); d.proc.wait(); d.proc.stdin.close(); d.proc.stdout.close()

    @unittest.skipIf(os.name == "nt", "butuh pipe POSIX")
    def test_session_lru_resumes_other_conversation(self):
        """1.8.1.dev7: A → B → A: giliran kedua A tetap memakai id persis A (LRU sesi) dan engine memakai ulang
        seluruh riwayat A dari snapshot akhir giliran, walau state live sedang berisi B."""
        import subprocess
        from types import SimpleNamespace
        d = object.__new__(EngineDaemon)
        d.proc = subprocess.Popen([sys.executable, "-c", FAKE_SNAP_ENGINE], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, bufsize=1)
        d.lock = threading.Lock()
        d.tok = _CharTok()
        d.info = SimpleNamespace(engine="qwen35", vision=False, name="uji")
        d.default_temp, d.default_rep_pen, d.baked_toks = 0.0, 1.0, 0
        d.enable_thinking, d.session_cache, d._sess, d.can_cancel = False, True, None, False
        d._im_end = 1001
        try:
            a1 = [{"role": "user", "content": "Topik A"}]
            b1 = [{"role": "user", "content": "Topik B yang lain"}]
            list(d.stream_tokens(a1, max_tokens=50))
            list(d.stream_tokens(b1, max_tokens=50))
            a2 = a1 + [{"role": "assistant", "content": "Halo!"}, {"role": "user", "content": "Lanjut A"}]
            st = list(d.stream_tokens(a2, max_tokens=50))[-1]["stats"]
            self.assertTrue(st["session_hit"])
            first, _ = d.tok.format_chat_with_prefix(a1)
            self.assertEqual(st["reused"], len(first) + len("Halo!"))   # seluruh riwayat A, dari snapshot
            b2 = b1 + [{"role": "assistant", "content": "Halo!"}, {"role": "user", "content": "Lanjut B"}]
            self.assertTrue(list(d.stream_tokens(b2, max_tokens=50))[-1]["stats"]["session_hit"])
            self.assertEqual(len(d._sessions), 2)       # giliran lama A/B digantikan, bukan menumpuk
        finally:
            d.proc.kill(); d.proc.wait(); d.proc.stdin.close(); d.proc.stdout.close()


# ─── Port dari attn_split_impl + attn_merge_impl (flash-decoding 2 pass) vs softmax attention biasa ──────
@unittest.skipIf(np is None, "numpy tidak tersedia")
class TestAttnSplit(unittest.TestCase):
    @staticmethod
    def split_merge(q, K, V, n_blk):
        L, HD = K.shape
        LOG2E = 1.4426950408889634
        qs = q * (1.0 / np.sqrt(HD)) * LOG2E
        parts = []
        bl = (L + n_blk - 1) // n_blk
        for b in range(n_blk):
            b0, b1 = min(b * bl, L), min(b * bl + bl, L)
            sl = ((b1 - b0) + 7) >> 3
            sgs = []
            for sg in range(8):                         # 8 simdgroup, masing-masing online-softmax berurutan
                t0, t1 = b0 + sg * sl, min(b0 + sg * sl + sl, b1)
                ms, se, o = -1e30, 0.0, np.zeros(HD)
                for t in range(t0, t1):
                    s = float(qs @ K[t]); nm = max(ms, s)
                    al = 2.0 ** (ms - nm) if se > 0 else 0.0; w = 2.0 ** (s - nm)
                    se = se * al + w; o = o * al + w * V[t]; ms = nm
                sgs.append((ms, se, o))
            gm = max([m for m, s_, _ in sgs if s_ > 0], default=-1e30)
            gs, acc = 0.0, np.zeros(HD)
            for m, s_, o in sgs:
                if s_ > 0:
                    ws = 2.0 ** (m - gm); gs += s_ * ws; acc += o * ws
            parts.append((gm, gs, acc))
        gm = max([m for m, s_, _ in parts if s_ > 0], default=-1e30)
        gs, acc = 0.0, np.zeros(HD)
        for m, s_, o in parts:
            if s_ > 0:
                ws = 2.0 ** (m - gm); gs += s_ * ws; acc += o * ws
        return acc / max(gs, 1e-12)

    def test_matches_reference(self):
        rng = np.random.default_rng(3)
        for L, HD, nblk in [(1030, 64, 5), (3000, 128, 12), (257, 256, 2), (40, 128, 32)]:
            q, K, V = rng.standard_normal(HD), rng.standard_normal((L, HD)) * 2, rng.standard_normal((L, HD))
            s = K @ q / np.sqrt(HD); p = np.exp(s - s.max()); ref = (p / p.sum()) @ V
            np.testing.assert_allclose(self.split_merge(q, K, V, nblk), ref, rtol=1e-6, atol=1e-9)


# ─── Lint Metal: aturan yang sudah dua kali memakan korban di Mac ──────────────────────────────
class TestCkptPoint(unittest.TestCase):
    def test_after_last_assistant_header(self):
        from bihaba_serve.daemon import ckpt_point
        H = [7, 8, 9]
        ids = [1, 2] + H + [50, 51, 3] + [4, 5] + H + [60, 61, 62]
        self.assertEqual(ckpt_point(ids, H), len(ids) - 3)
        self.assertIsNone(ckpt_point([1, 2, 3, 4], H))
        self.assertIsNone(ckpt_point(H, H))


class TestPrefillChunkDefault(unittest.TestCase):
    def test_per_class(self):
        from types import SimpleNamespace as NS
        from bihaba_serve.daemon import default_prefill_chunk
        self.assertEqual(default_prefill_chunk(NS(engine="qwen35", is_moe=True)), 2048)
        self.assertEqual(default_prefill_chunk(NS(engine="qwen35", is_moe=False)), 512)   # ukuran tak diketahui
        self.assertEqual(default_prefill_chunk(NS(engine="qwen35", is_moe=False, hidden_size=4096)), 2048)
        self.assertEqual(default_prefill_chunk(NS(engine="qwen35", is_moe=False, hidden_size=5120)), 512)
        self.assertEqual(default_prefill_chunk(NS(engine="transformer", is_moe=False)), 2048)


class TestMetalLint(unittest.TestCase):
    FILES = ["engines/transformer/kernels.metal", "engines/qwen35/kernels.metal", "engines/qwen35/vision.metal",
             "engines/transformer/audio.metal"]

    def test_threadgroup_vars_only_at_kernel_scope(self):
        import re
        root = Path(__file__).resolve().parents[1]
        bad = []
        for f in self.FILES:
            cur = None
            for i, line in enumerate((root / f).read_text().split("\n"), 1):
                m = re.match(r"^(inline|template|kernel|#define|static)\b", line)
                if m:
                    cur = m.group(1)
                elif cur == "template" and re.match(r"^\[\[kernel\b", line):
                    cur = "kernel"   # kernel templat: `template <...>` lalu `[[kernel, ...]] void nama(`
                if re.match(r"\s+threadgroup\s+\w+\s+\w+\s*\[", line) and cur in ("inline", "template"):
                    bad.append(f"{f}:{i}: {line.strip()}")
        self.assertEqual(bad, [], "variabel threadgroup di fungsi non-kernel (Metal menolak):\n" + "\n".join(bad))

    def test_no_infinity_with_fast_math(self):
        root = Path(__file__).resolve().parents[1]
        for f in self.FILES:
            self.assertNotIn("INFINITY", (root / f).read_text(), f"{f}: pakai -1e30f (fast-math)")



class TestQwen35Pipe(unittest.TestCase):
    """Decode berpipa qwen35 (BIHABA_PIPE=1): opt-in, kernel ping-pong ada, baris bench tetap terbaca uji_semua."""
    ROOT = Path(__file__).resolve().parents[1]

    def test_kernels_and_opt_in(self):
        k = (self.ROOT / "engines/qwen35/kernels.metal").read_text()
        m = (self.ROOT / "engines/qwen35/main.mm").read_text()
        for name in ("deltanet_conv1d_silu_m1_pp", "deltanet_recurrent_m1_pp"):
            self.assertIn(f"kernel void {name}(", k)
            self.assertIn(f'"{name}"', m)
        self.assertIn("bool pipe = true", m)             # nyala bawaan sejak diukur (BIHABA_PIPE=0 mematikan)
        self.assertIn('getenv("BIHABA_PIPE")', m)
        self.assertIn("!q4 && !vis.active", m)            # Qwen4 dan visi tidak ikut

    def test_lockstep_contract(self):
        """Constrained decoding (JSON / tool call) di qwen35: protokol sama dengan engine transformer, tanpa pipa/spekulasi,
        tidak untuk gambar, tidak menulis checkpoint; ready mengumumkan lockstep agar Python mengaktifkan jalurnya."""
        m = (self.ROOT / "engines/qwen35/main.mm").read_text()
        t = (self.ROOT / "engines/transformer/main.mm").read_text()
        self.assertIn('\\"yield\\":true,\\"lockstep\\":true', m)
        self.assertIn('if ([req[@"lockstep"] boolValue] && !has_img)', m)
        body = lambda src: src[src.index("static int generate_lockstep("):].split("\n}\n", 1)[0]   # noqa: E731
        bq, bt = body(m), body(t)
        self.assertEqual(bq.replace("Qwen35Engine", "X"), bt.replace("TransformerEngine", "X"))   # salinan persis
        self.assertNotIn("pipe_submit", bq)
        i = m.index('if ([req[@"lockstep"] boolValue] && !has_img)')
        self.assertIn("eng.pending_ckpt_at = -1;", m[i:i + 400])

    def test_qmv_bench_production_only(self):
        """--qmv-bench mengukur jalur produksi M=1..4 dengan memutar semua layer; varian uji B3 (w16t, w16m4) ditarik."""
        k = (self.ROOT / "engines/qwen35/kernels.metal").read_text()
        m = (self.ROOT / "engines/qwen35/main.mm").read_text()
        self.assertNotIn("qmv_4b_w16t", k)
        self.assertNotIn("qmv_4b_w16m4", k)
        self.assertIn('"--qmv-bench"', m)
        bench = m[m.index("    void bench_qmv() {"):m.index("    void profile_xray(")]
        self.assertIn("for (const QTensor* qt : k.ts)", bench)

    def test_ckpt_disk_tier_opt_in(self):
        """Checkpoint tingkat disk (1.8.6.dev4): mati tanpa BIHABA_CKPT_DIR, folder per sidik jari 0700,
        dibersihkan oleh clear_state, tidak untuk state bergambar, dan dilaporkan di baris done."""
        m = (self.ROOT / "engines/qwen35/main.mm").read_text()
        self.assertIn('getenv("BIHABA_CKPT_DIR")', m)
        self.assertIn('getenv("BIHABA_CKPT_DISK_MB")', m)
        self.assertIn('getenv("BIHABA_CKPT_DISK_MODE")', m)
        self.assertIn("if (!d || !*d || ckpt_budget == 0) return;", m)      # tanpa env → tidak ada efek
        self.assertIn("mkdir(dk_dir.c_str(), 0700)", m)
        self.assertIn("eng.ckpt_disk_init();", m)
        self.assertLess(m.index("if (!eng.load(model_path, override_topk, willneed, req_max_seq)) return 1;"),
                        m.index("eng.ckpt_disk_init();"))                   # sesudah sidik jari model final
        clear = m[m.index('isEqualToString:@"clear_state"'):]
        self.assertIn("eng.dk_clear();", clear[:1500])
        self.assertIn("if (!dk_on() || vis.active) return;", m)
        self.assertIn('\\"ckpt_disk\\":%d', m)
        # Muat dari disk memakai validasi .tstate v2 yang sama dengan bake (sidik jari + ukuran per layer).
        promote = m[m.index("void dk_promote("):m.index("void dk_touch(")]
        self.assertIn("load_snapshot_file(s, e.path)", promote)

    def test_mma_threshold_default_unchanged(self):
        m = (self.ROOT / "engines/qwen35/main.mm").read_text()
        self.assertIn("static int g_mma_min_m4 = 4;", m)    # ambang bawaan tetap 4, env hanya untuk uji
        self.assertIn('getenv("BIHABA_MMA_MIN_M4")', m)

    def test_bench_line_regex(self):
        import re
        rx = r"Live Decode Bench \(Greedy M=1\):.*=> ([\d.]+) tok/s"
        biasa = "▸ Live Decode Bench (Greedy M=1):         128 toks in 2200.0 ms => 58.2 tok/s (GPU 17.4 ms/tok)"
        pipa = ("▸ Live Decode Bench (Greedy M=1):         128 toks in 2130.0 ms => 60.1 tok/s "
                "(pipa; tanpa pipa 58.2 tok/s, identik 128/128, buang 128/128)")
        self.assertEqual(re.search(rx, biasa).group(1), "58.2")
        self.assertEqual(re.search(rx, pipa).group(1), "60.1")


class TestVision(unittest.TestCase):
    """Vision 1.7.6: templat placeholder, pengumpulan & materialisasi gambar (tanpa engine)."""

    PNG_1x1 = ("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg==")

    def test_placeholder_order_and_text_only_unchanged(self):
        from bihaba_serve.templates import format_messages, VISION_PLACEHOLDER
        msg = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:x"}},
                                            {"type": "text", "text": "Apa ini?"}]}]
        _, full = format_messages(msg, template="qwen35", vision=True)
        self.assertIn(f"<|im_start|>user\n{VISION_PLACEHOLDER}Apa ini?<|im_end|>", full)
        _, full_off = format_messages(msg, template="qwen35", vision=False)
        self.assertNotIn("image_pad", full_off)
        txt = [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]
        self.assertEqual(format_messages(txt, vision=True), format_messages(txt, vision=False))

    def test_engine_env_uses_binary_dir_for_shaders(self):
        import bihaba_serve.daemon as dm
        old = os.environ.get("BIHABA_SHADER_DIR")
        os.environ["BIHABA_SHADER_DIR"] = "/salinan/lama/share"
        try:
            env = dm.engine_env(Path("/repo/build/bihaba-qwen35"))
            self.assertEqual(env["BIHABA_SHADER_DIR"], str(Path("/repo/build").resolve()))
        finally:
            if old is None:
                os.environ.pop("BIHABA_SHADER_DIR", None)
            else:
                os.environ["BIHABA_SHADER_DIR"] = old

    def test_session_key_includes_image_identity(self):
        import bihaba_serve.daemon as dm
        a = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                                          {"type": "text", "text": "apa ini?"}]}]
        b = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,BBBB"}},
                                          {"type": "text", "text": "apa ini?"}]}]
        self.assertNotEqual(dm._msg_key(a), dm._msg_key(b))   # teks sama, gambar beda → bukan sesi yang sama
        self.assertEqual(dm._msg_key(a), dm._msg_key([dict(a[0])]))

    def test_collect_and_materialize(self):
        import bihaba_serve.daemon as dm
        url = "data:image/png;base64," + self.PNG_1x1
        msgs = [{"role": "user", "content": [{"type": "text", "text": "x"}, {"type": "image_url", "image_url": {"url": url}}]},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": [{"type": "image_url", "image_url": url}]}]
        refs = dm.collect_image_refs(msgs)
        self.assertEqual(refs, [url, url])
        with tempfile.TemporaryDirectory() as td:
            old = dm.IMAGE_CACHE_DIR
            dm.IMAGE_CACHE_DIR = Path(td)
            try:
                p1, p2 = dm.materialize_image(refs[0]), dm.materialize_image(refs[1])
                self.assertEqual(p1, p2)                       # isi sama → path sama → cache ViT engine kena
                self.assertTrue(Path(p1).read_bytes().startswith(b"\x89PNG"))
                with self.assertRaises(ValueError):
                    dm.materialize_image("https://example.com/a.png")
                with self.assertRaises(ValueError):
                    dm.materialize_image(p1)                   # path lokal hanya bila allow_local
                self.assertEqual(dm.materialize_image(p1, allow_local=True), str(Path(p1).resolve()))
            finally:
                dm.IMAGE_CACHE_DIR = old


class TestGate(unittest.TestCase):
    """Gerbang engine: prioritas, keadilan antar klien, batas, timeout, batal, reentran."""

    def _hold(self, g, **kw):
        """Pegang slot di thread lain sampai event dilepas; kembali (event_lepas, thread)."""
        got, rel = threading.Event(), threading.Event()

        def run():
            with g.slot(**kw):
                got.set()
                rel.wait(10)
        th = threading.Thread(target=run, daemon=True)
        th.start()
        self.assertTrue(got.wait(5))
        return rel, th

    def _enqueue(self, g, order, label, **kw):
        def run():
            try:
                with g.slot(**kw):
                    order.append(label)
            except Exception as exc:          # dicatat agar tes bisa memeriksa
                order.append(f"{label}:{type(exc).__name__}")
        th = threading.Thread(target=run, daemon=True)
        th.start()
        return th

    def _wait_queued(self, g, n):
        import time as _t
        for _ in range(200):
            if g.queued >= n:
                return
            _t.sleep(0.01)
        self.fail(f"antrean tidak mencapai {n}")

    def test_priority_then_round_robin(self):
        from bihaba_serve.gate import EngineGate
        g = EngineGate(max_queue=0, timeout_s=0, per_client=0)
        rel, th0 = self._hold(g, client="x")
        order, ths = [], []
        for label, kw in [("a1", dict(client="A")), ("a2", dict(client="A")), ("a3", dict(client="A")),
                          ("b1", dict(client="B")), ("bg", dict(client="C", prio="background")),
                          ("v1", dict(client="V", prio="voice"))]:
            ths.append(self._enqueue(g, order, label, **kw))
            self._wait_queued(g, len(ths))
        rel.set(); th0.join(5)
        for t in ths:
            t.join(5)
        # suara dulu; lalu A dan B bergantian walau A datang lebih dulu dengan 3 request; latar paling akhir
        self.assertEqual(order, ["v1", "a1", "b1", "a2", "a3", "bg"])
        self.assertEqual(g.snapshot()["served"], 7)

    def test_sequential_client_cannot_starve_others(self):
        from bihaba_serve.gate import EngineGate
        g = EngineGate(max_queue=0, timeout_s=0, per_client=0)
        with g.slot(client="B"):
            pass                              # B baru saja dilayani
        rel, th0 = self._hold(g, client="B")
        order = []
        ta = self._enqueue(g, order, "a", client="A")
        self._wait_queued(g, 1)
        tb = self._enqueue(g, order, "b", client="B")
        self._wait_queued(g, 2)
        rel.set(); th0.join(5); ta.join(5); tb.join(5)
        self.assertEqual(order, ["a", "b"])

    def test_limits_timeout_cancel(self):
        import time as _t
        from bihaba_serve.gate import Busy, Cancelled, EngineGate
        g = EngineGate(max_queue=1, timeout_s=0.3, per_client=2)
        rel, th0 = self._hold(g, client="A")
        order = []
        t1 = self._enqueue(g, order, "q", client="B")
        self._wait_queued(g, 1)
        with self.assertRaises(Busy) as cm:                       # antrean penuh
            with g.slot(client="C"):
                pass
        self.assertEqual((cm.exception.status, cm.exception.code), (429, "queue_full"))
        self.assertGreaterEqual(cm.exception.retry_after, 1)
        g.max_queue = 0
        with self.assertRaises(Busy) as cm:                       # A: 1 berjalan + 1 antre = batas 2
            self._enqueue(g, order, "a2", client="A")
            self._wait_queued(g, 2)
            with g.slot(client="A"):
                pass
        self.assertEqual(cm.exception.code, "client_limit")
        t0 = _t.monotonic()
        with self.assertRaises(Busy) as cm:                       # timeout menunggu
            with g.slot(client="D"):
                pass
        self.assertEqual((cm.exception.status, cm.exception.code), (503, "queue_timeout"))
        self.assertLess(_t.monotonic() - t0, 2.0)
        flag = threading.Event(); flag.set()
        with self.assertRaises(Cancelled):                        # batal selagi menunggu
            with g.slot(client="E", cancelled=flag.is_set):
                pass
        rel.set(); th0.join(5); t1.join(5)
        _t.sleep(0.4)
        snap = g.snapshot()
        self.assertEqual(snap["queued"], 0)                       # tiket yang gagal tidak tertinggal
        self.assertEqual((snap["queue_full"], snap["client_limit"], snap["cancelled"]), (1, 1, 1))
        self.assertGreaterEqual(snap["timeout"], 1)
        with g.slot(client="Z") as tk:                            # gerbang tetap sehat
            self.assertLess(tk.wait_ms, 100)

    def test_reentrant_same_thread(self):
        from bihaba_serve.gate import EngineGate
        g = EngineGate()
        with g.slot(client="A"):
            with g.slot(client="A"):
                self.assertTrue(g.snapshot()["busy"])
            self.assertTrue(g.snapshot()["busy"])
        self.assertFalse(g.snapshot()["busy"])

    def test_on_queued_reports_position(self):
        from bihaba_serve.gate import EngineGate
        g = EngineGate()
        rel, th0 = self._hold(g, client="A")
        pos, got = [], []

        def run():
            with g.slot(client="B", on_queued=pos.append):
                got.append(1)
        th = threading.Thread(target=run, daemon=True); th.start()
        self._wait_queued(g, 1)
        rel.set(); th0.join(5); th.join(5)
        self.assertEqual((pos, got), ([1], [1]))


FAKE_ECHO_ENGINE = r'''
import sys, json
for line in sys.stdin:
    req = json.loads(line)
    print(json.dumps({"tok": 5}), flush=True)
    print(json.dumps({"done": True, "tokens": 0, "req": {k: req.get(k) for k in ("temperature", "top_p", "top_k", "min_p")}}), flush=True)
'''


@unittest.skipIf(os.name == "nt", "butuh pipe POSIX")
class TestModelDefaultsLoopGuard(unittest.TestCase):
    """P7: default sampling per model (hanya paket modular) dan pengaman loop; model lain tidak berubah."""

    def _d(self, engine, **attrs):
        import subprocess
        from bihaba_serve.daemon import EngineDaemon
        d = object.__new__(EngineDaemon)
        d.proc = subprocess.Popen([sys.executable, "-c", engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1)
        d.lock = threading.Lock()
        d.tok = _Tok()
        d.default_temp, d.default_rep_pen, d.baked_toks, d.can_cancel = 0.6, 1.0, 0, False
        for k, v in attrs.items():
            setattr(d, k, v)
        self.addCleanup(lambda: (d.proc.kill(), d.proc.wait(), d.proc.stdin.close(), d.proc.stdout.close()))
        return d

    def _req(self, d, **kw):
        return [e for e in d.stream_prompt_ids([1], max_tokens=4, **kw) if e.get("done")][0]["stats"]["req"]

    def test_defaults_resolution(self):
        old = self._d(FAKE_ECHO_ENGINE)                                   # model biasa: default lama persis
        self.assertEqual(self._req(old), {"temperature": 0.6, "top_p": 0.95, "top_k": 40, "min_p": 0.05})
        mod = self._d(FAKE_ECHO_ENGINE, gen_defaults={"temperature": 0.8, "top_p": 0.8, "top_k": 20}, default_temp=0.8)
        self.assertEqual(self._req(mod), {"temperature": 0.8, "top_p": 0.8, "top_k": 20, "min_p": 0.05})
        self.assertEqual(self._req(mod, temperature=0.0, top_p=0.5, top_k=3),   # request selalu menang
                         {"temperature": 0.0, "top_p": 0.5, "top_k": 3, "min_p": 0.05})

    def test_loop_guard_stops_degenerate_output(self):
        d = self._d(FAKE_ENGINE, loop_guard=(48, 4))
        evs = list(d.stream_prompt_ids([1, 2] * 40, max_tokens=100))
        self.assertEqual(len("".join(e.get("delta", "") for e in evs)), 48)   # berhenti tepat di jendela pertama
        st = evs[-1]["stats"]
        self.assertTrue(st["loop_guard"])
        self.assertEqual(st["finish_reason"], "stop")
        varied = self._d(FAKE_ENGINE, loop_guard=(48, 4))                    # teks bervariasi: tidak tersentuh
        evs = list(varied.stream_prompt_ids([(i % 9) + 1 for i in range(80)], max_tokens=100))
        self.assertEqual(len("".join(e.get("delta", "") for e in evs)), 80)
        self.assertNotIn("loop_guard", evs[-1]["stats"])
        off = self._d(FAKE_ENGINE)                                           # tanpa pengaman (model lain): tidak berubah
        evs = list(off.stream_prompt_ids([1, 2] * 40, max_tokens=100))
        self.assertEqual(len("".join(e.get("delta", "") for e in evs)), 80)

    def test_only_modular_packages_get_defaults(self):
        from types import SimpleNamespace as NS
        from bihaba_serve.daemon import model_gen_defaults, MODULAR_SAMPLING
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "generation_config.json").write_text(json.dumps({"temperature": 0.7, "top_k": 30,
                                                                          "eos_token_id": [65510, 65512]}))
            self.assertEqual(model_gen_defaults(NS(path=Path(td), modular=False)), {})
            self.assertEqual(model_gen_defaults(NS(path=Path(td), modular=True)),
                             {"temperature": 0.7, "top_k": 30, "top_p": MODULAR_SAMPLING["top_p"]})
            self.assertEqual(model_gen_defaults(NS(path=Path(td) / "tidak-ada", modular=True)), MODULAR_SAMPLING)


FAKE_FORK_ENGINE = r'''
import sys, json
for line in sys.stdin:
    req = json.loads(line)
    print(json.dumps({"tok": 3 + (req.get("seed") or 0) % 5}), flush=True)
    print(json.dumps({"done": True, "tokens": 0, "seed": req.get("seed"), "fork": req.get("fork", False)}), flush=True)
'''


FAKE_LOCKSTEP_ENGINE = r"""
import sys, json
for line in sys.stdin:
    req = json.loads(line)
    order = req.get("_order") or [7, 9, 2, 1, 4, 5, 6, 3, 8, 10]
    cand = (order * 64)[:64]
    n = 0
    while n < req["max_tokens"]:
        print(json.dumps({"cand": cand, "lv": [0.0] * 64}), flush=True)
        r = json.loads(sys.stdin.readline())
        if r.get("stop"):
            break
        t = r["force"] if "force" in r else cand[r["allow"][0]]
        print(json.dumps({"tok": t}), flush=True)
        n += 1
    print(json.dumps({"done": True, "tokens": n, "forced": 0, "prompt_toks": 3}), flush=True)
"""


class _JTok:
    """Tokenizer tiruan: id → potongan teks JSON."""
    V = {1: "{", 2: '"', 3: "a", 4: ":", 5: "1", 6: "}", 7: "Hello", 8: " ", 9: '"name"', 10: "x", 0: "<eos>",
         14: "0", 15: "]", 16: ",", 17: "["}   # token satu karakter ASCII seperti tokenizer sungguhan
    R = {v: k for k, v in V.items()}
    eos_ids = [0]
    template = "chatml"

    def decode(self, ids, **_):
        return "".join(self.V.get(i, "") for i in ids)

    def encode_raw(self, s):
        return [self.R[s]]

    def format_chat_with_prefix(self, messages, enable_thinking=False):
        return [11, 12, 13], 0


@unittest.skipIf(os.name == "nt", "butuh pipe POSIX")
class TestJsonMode(unittest.TestCase):
    """response_format json_object: automaton JSON (jsonmode) + protokol lockstep dengan engine."""

    def test_automaton(self):
        import json as _json
        from bihaba_serve.jsonmode import JsonPrefix
        for good in ['{}', '{"a":1}', '{ "a" : [1, -2.5e+3, true, null, "x\\n\\u00e9"], "b":{"c":"d"} }', '{\n  "x": "y"\n}']:
            j = JsonPrefix()
            self.assertTrue(j.feed(good) and j.done, good)
        for bad in ['[]', '{"a":01}', '{"a":}', '{a:1}', '{"a":"x\nb"}', '{"a":1,}', '{"a":1}}', '1']:
            j = JsonPrefix()
            self.assertFalse(j.feed(bad) and j.done, bad)
        for pre in ['', '{', '{"a', '{"a":', '{"a": [1, 2', '{"a": "hal', '{"a": tr', '{"a": 1.', '{"a":{"b":[', '{"a":1,']:
            j = JsonPrefix()
            self.assertTrue(j.feed(pre))
            _json.loads(pre + j.closing())                     # penutup terpendek selalu menghasilkan JSON valid
        j = JsonPrefix()
        self.assertFalse(j.feed("{" + " " * 40))               # loop spasi dicegah

    def _d(self):
        import subprocess
        d = object.__new__(_RealEngineDaemon)
        d.proc = subprocess.Popen([sys.executable, "-c", FAKE_LOCKSTEP_ENGINE], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, bufsize=1)
        d.lock, d.tok, d.can_lockstep, d.enable_thinking = threading.Lock(), _JTok(), True, False
        d.default_temp, d.default_rep_pen, d.baked_toks, d.max_seq = 0.0, 1.0, 0, 4096
        self.addCleanup(lambda: (d.proc.kill(), d.proc.wait(), d.proc.stdin.close(), d.proc.stdout.close()))
        return d

    def _run(self, d, **kw):
        import json as _json
        orig = d._payload
        order = kw.pop("_order", None)

        def pl(*a, **k):
            p, e = orig(*a, **k)
            if p is not None and order:
                p["_order"] = order
            return p, e
        d._payload = pl
        evs = list(d.stream_tokens([{"role": "user", "content": "x"}], json_mode=True, temperature=0, **kw))
        text = "".join(e.get("delta", "") for e in evs)
        return text, evs[-1]["stats"], _json

    def test_lockstep_picks_valid_candidates(self):
        text, st, _json = self._run(self._d(), max_tokens=64)
        self.assertEqual(text, '{"name":"name"}')
        self.assertTrue(st["json_valid"])
        self.assertEqual(st["finish_reason"], "stop")

    def test_forces_structure_when_no_candidate_valid(self):
        text, st, _json = self._run(self._d(), max_tokens=64, _order=[7])   # hanya "Hello" ditawarkan
        obj = _json.loads(text)                               # di luar string "Hello" tak sah → struktur dipaksa;
        self.assertTrue(st["json_valid"])                     # di dalam string sah → model menulisnya sampai anggaran
        self.assertEqual(list(obj.values()), [0])             # hampir habis, lalu penutup terpendek dipaksa
        self.assertTrue(list(obj)[0].startswith("Hello"))

    def test_closes_within_budget(self):
        text, st, _json = self._run(self._d(), max_tokens=3)
        _json.loads(text)
        self.assertTrue(st["json_valid"])

    def test_server_response_format_validation(self):
        sv = (Path(__file__).resolve().parents[1] / "python/bihaba_serve/server.py").read_text()
        self.assertIn('gen_kw["json_mode"] = True', sv)
        self.assertIn("json_schema belum didukung", sv)
        mm = (Path(__file__).resolve().parents[1] / "engines/transformer/main.mm").read_text()
        self.assertIn("static int generate_lockstep(", mm)
        self.assertIn('\\"lockstep\\":true', mm)


_TPL = Path(__file__).resolve().parent / "data" / "bihaba_chat_template.jinja"
_WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Cuaca kota",
                                             "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                            "required": ["city"]}}}


class _ToolD(_FakeDaemon):
    """Daemon tiruan untuk tools: mencatat kwargs, mengeluarkan teks yang diatur tes."""
    out = ""
    seen: list = []

    def stream_tokens(self, messages, **kw):
        _ToolD.seen.append(kw)
        if kw.get("tool_force"):
            yield {"delta": kw["tool_force"]}
        yield {"delta": _ToolD.out}
        yield {"done": True, "stats": {"tokens": 5, "prompt_tokens": 9, "finish_reason": "stop"}, "raw_ids": [1]}


class TestTools(unittest.TestCase):
    """B: function calling — render oleh template Jinja model (identik HF), parse <tool_call> tanpa menebak."""

    def _t(self):
        from bihaba_serve.templates import JinjaChatTemplate
        return JinjaChatTemplate(_TPL.read_text())

    def test_render_matches_template_semantics(self):
        from bihaba_serve.templates import jinja_messages
        t = self._t()
        self.assertEqual(t.render([{"role": "user", "content": "hai"}], enable_thinking=False),
                         "<|im_start|>user\nhai<|im_end|>\n<|im_start|>assistant\n")      # TANPA blok <think>
        m = [{"role": "system", "content": "S."}, {"role": "user", "content": "Cuaca?"},
             {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {
                 "name": "get_weather", "arguments": "{\"city\": \"Jakarta\"}"}}]},
             {"role": "tool", "tool_call_id": "c1", "content": "31"}, {"role": "tool", "content": "32"}]
        out = t.render(jinja_messages(m), tools=[_WEATHER])
        self.assertTrue(out.startswith("<|im_start|>system\nS.\n\n# Tools\n"))
        self.assertIn('<tools>\n{"type": "function", "function": {"name": "get_weather", "description": "Cuaca kota"', out)
        self.assertIn('<|im_start|>assistant\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Jakarta"}}\n'
                      '</tool_call><|im_end|>\n', out)
        self.assertIn("<|im_start|>user\n<tool_response>\n31\n</tool_response>\n<tool_response>\n32\n</tool_response>"
                      "<|im_end|>\n<|im_start|>assistant\n", out)       # tool berturut-turut = satu giliran user
        self.assertEqual(t.render([{"role": "user", "content": [{"type": "text", "text": "a"}]}]),
                         "<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n")       # HF: list mentah → ''
        self.assertIn("user\na<|im_end|>", t.render(jinja_messages([{"role": "user", "content": [{"type": "text", "text": "a"}]}])))
        self.assertIn("é 🚀", t.render([{"role": "user", "content": "x"}], tools=[{"type": "function", "function": {
            "name": "f", "description": "é 🚀"}}]))                          # tojson HF: ensure_ascii=False

    def test_tokenizer_prefix_and_guard(self):
        from bihaba_serve.tokenizer import ResilientTokenizer
        tok = object.__new__(ResilientTokenizer)
        tok.template, tok.jinja, tok._keep_ids = "jinja", self._t(), set()
        tok.encode_raw = lambda s: [ord(c) for c in s]
        ids, pre = tok.format_chat_with_prefix([{"role": "user", "content": "x"}], tools=[_WEATHER])
        txt = "".join(map(chr, ids))
        self.assertEqual(txt[:pre], txt[:txt.index("<|im_end|>\n") + 11])    # prefix = blok system (+ tools)
        ids, pre = tok.format_chat_with_prefix([{"role": "user", "content": "x"}])
        self.assertEqual(pre, 0)
        tok.jinja, tok.template = None, "qwen35"
        with self.assertRaises(ValueError):
            tok.format_chat_with_prefix([{"role": "user", "content": "x"}], tools=[_WEATHER])

    def test_detector_modular_uses_jinja(self):
        from bihaba_serve.detector import detect_model
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "pkg"
            (root / "base").mkdir(parents=True); (root / "cards").mkdir()
            (root / "base" / "config.json").write_text(json.dumps({"model_type": "qwen3", "num_hidden_layers": 2}))
            (root / "cards" / "meta.json").write_text("{}")
            self.assertEqual(detect_model(root).template, "qwen35")                 # tanpa template → seperti dulu
            (root / "base" / "chat_template.jinja").write_text(_TPL.read_text())
            self.assertEqual(detect_model(root).template, "jinja")
            self.assertEqual(detect_model(root / "base").template, "qwen35")         # model biasa tidak berubah

    def test_parse_and_validate(self):
        from bihaba_serve.tools import parse_tool_calls, validate_tools
        T = [_WEATHER]
        c, calls, e = parse_tool_calls('Sebentar.\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Bandung"}}\n'
                                       '</tool_call>', T)
        self.assertEqual((c, e), ("Sebentar.", []))
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Bandung"})
        self.assertTrue(calls[0]["id"].startswith("call_"))
        for bad in ('<tool_call>\n{"name": "get_weather", "arguments": {"city": }\n</tool_call>',
                    '<tool_call>{"name": "rm_rf", "arguments": {}}</tool_call>',
                    '<tool_call>{"name": "get_weather", "arguments": "x"}</tool_call>',
                    '<tool_call>{"name": "get_weather", "arguments": {"city": "A"}}</tool_call><tool_call>{"name"'):
            c, calls, e = parse_tool_calls(bad, T)
            self.assertEqual((c, calls), (bad, []), bad)              # tidak ditebak: teks mentah + error
            self.assertTrue(e)
        self.assertEqual(parse_tool_calls("halo", T), ("halo", [], []))
        self.assertEqual(validate_tools(None, None), (None, None))
        self.assertEqual(validate_tools(T, "none"), (None, None))
        self.assertEqual(validate_tools(T, "required")[1], '<tool_call>\n{"name": "')
        self.assertEqual(validate_tools(T, {"type": "function", "function": {"name": "get_weather"}})[1],
                         '<tool_call>\n{"name": "get_weather", "arguments": ')
        for tools, ch in ((T, {"type": "function", "function": {"name": "x"}}), ([{"name": "f"}], None), ([], None),
                          (None, "required"), (T, "kadang")):
            with self.assertRaises(ValueError):
                validate_tools(tools, ch)

    def test_http(self):
        import socket, time
        s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
        pool = _FakePool()
        pool.active = _ToolD()
        out = sys.stdout
        sys.stdout = io.StringIO()
        threading.Thread(target=srv.run_server, args=(pool, "127.0.0.1", port), daemon=True).start()
        for _ in range(50):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
                break
            except Exception:
                time.sleep(0.05)
        sys.stdout = out

        def post(body):
            r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                       headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(r, timeout=5) as resp:
                    return resp.status, json.loads(resp.read())
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read())
        msgs = [{"role": "user", "content": "Cuaca Bandung?"}]
        _ToolD.seen = []
        _ToolD.out = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Bandung"}}\n</tool_call>'
        code, r = post({"messages": msgs, "tools": [_WEATHER]})
        ch = r["choices"][0]
        self.assertEqual((code, ch["finish_reason"], ch["message"]["content"]), (200, "tool_calls", None))
        self.assertEqual(ch["message"]["tool_calls"][0]["function"]["name"], "get_weather")
        self.assertEqual(_ToolD.seen[-1].get("tools"), [_WEATHER])
        _ToolD.out = '{"city": "Bandung"}}\n</tool_call>'                       # sisa setelah awalan paksa
        code, r = post({"messages": msgs, "tools": [_WEATHER],
                        "tool_choice": {"type": "function", "function": {"name": "get_weather"}}})
        self.assertEqual(json.loads(r["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]), {"city": "Bandung"})
        _ToolD.out = '<tool_call>{"name": "get_weather", "arguments": {city}}</tool_call>'
        code, r = post({"messages": msgs, "tools": [_WEATHER]})
        ch = r["choices"][0]
        self.assertEqual((ch["message"]["content"], ch["finish_reason"]), (_ToolD.out, "stop"))
        self.assertTrue(ch["bihaba_tool_call_error"])
        _ToolD.out = "Biasa saja."
        code, r = post({"messages": msgs, "tools": [_WEATHER], "tool_choice": "none"})
        self.assertNotIn("tools", _ToolD.seen[-1])
        self.assertEqual(r["choices"][0]["message"], {"role": "assistant", "content": "Biasa saja."})
        code, r = post({"messages": msgs})                                       # tanpa tools: respons seperti dulu
        self.assertEqual(r["choices"][0]["message"], {"role": "assistant", "content": "Biasa saja."})
        for body in ({"tools": [_WEATHER], "n": 2},
                     {"tools": [_WEATHER], "response_format": {"type": "json_object"}},
                     {"tools": [{"type": "function"}]}, {"tool_choice": "required"}):
            code, r = post(dict(body, messages=msgs))
            self.assertEqual(code, 400, body)

        def stream(body):
            r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                       data=json.dumps(dict(body, stream=True)).encode(),
                                       headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(r, timeout=5) as resp:
                lines = [ln[6:] for ln in resp.read().decode().split("\n\n") if ln.startswith("data: ")]
            self.assertEqual(lines[-1], "[DONE]")
            return [json.loads(x) for x in lines[:-1]]
        _ToolD.out = 'Saya cek.\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Bandung"}}\n</tool_call>'
        ch = stream({"messages": msgs, "tools": [_WEATHER]})
        deltas = [c["choices"][0]["delta"] for c in ch]
        self.assertEqual("".join(d.get("content", "") for d in deltas), "Saya cek.")
        tc = [d["tool_calls"][0] for d in deltas if "tool_calls" in d]
        self.assertEqual((len(tc), tc[0]["index"], tc[0]["type"], tc[0]["function"]["name"]), (1, 0, "function", "get_weather"))
        self.assertEqual(json.loads(tc[0]["function"]["arguments"]), {"city": "Bandung"})
        self.assertEqual(ch[-1]["choices"][0]["finish_reason"], "tool_calls")
        _ToolD.out = "halo <b>"                                                  # tanpa tool call: teks utuh
        ch = stream({"messages": msgs, "tools": [_WEATHER]})
        self.assertEqual("".join(c["choices"][0]["delta"].get("content", "") for c in ch), "halo <b>")
        self.assertEqual(ch[-1]["choices"][0]["finish_reason"], "stop")
        ch = stream({"messages": msgs})                                           # tanpa tools: jalur lama
        self.assertEqual([c["choices"][0]["delta"] for c in ch[:-1]], [{"content": "halo <b>"}])   # delta apa adanya
        self.assertNotIn("bihaba_tool_call_error", ch[-1]["choices"][0])

    def test_tool_stream_equals_nonstream(self):
        from bihaba_serve.tools import ToolStream, parse_tool_calls
        T = [_WEATHER, {"type": "function", "function": {"name": "calc"}}]
        cases = ['  Sebentar.\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "A"}}\n</tool_call>\n'
                 '<tool_call>\n{"name": "calc", "arguments": {"e": "1<2"}}\n</tool_call>\n',
                 "teks biasa dengan < dan <tool tanpa tag",
                 '<tool_call>{"name": "get_weather", "arguments": {"city": "B"}}</tool_call>',
                 "", "\n\n"]
        for text in cases:
            for step in (1, 2, 5, 1000):
                st = ToolStream(T)
                evs = []
                for i in range(0, len(text), step):
                    evs += st.feed(text[i:i + step])
                evs += st.finish()
                content = "".join(e.get("content", "") for e in evs) or None
                calls = [e["tool_call"]["function"] for e in evs if "tool_call" in e]
                c, ref, e = parse_tool_calls(text, T)
                self.assertEqual((content, calls, st.errors), (c, [x["function"] for x in ref], e), (text, step))
                self.assertEqual([e["tool_call"]["index"] for e in evs if "tool_call" in e], list(range(len(calls))))
        st = ToolStream(T)                                                        # blok rusak / tidak ditutup
        evs = st.feed('<tool_call>{"name": "x"}</tool_call> lalu <tool_call>{"na') + st.finish()
        self.assertEqual("".join(e["content"] for e in evs), '<tool_call>{"name": "x"}</tool_call>lalu<tool_call>{"na')
        self.assertEqual(len(st.errors), 2)


class _TTok:
    """Tokenizer tiruan untuk tool call: id → potongan; encode = cocok terpanjang."""
    V = {0: "<eos>", 1: "<tool_call>", 2: "</tool_call>", 3: "\n", 4: '{"name": "', 5: "get", 6: "_weather",
         7: '", "arguments": ', 8: "{", 9: "}", 10: '"city"', 11: ": ", 12: '"Bandung"', 13: "3", 14: "Hello",
         15: "}\n", 16: "calc", 17: '"', 18: ":", 19: "0", 20: " "}
    eos_ids = [0]
    template = "jinja"

    def decode(self, ids, **_):
        return "".join(self.V.get(i, "") for i in ids if i != 0)

    def encode_raw(self, s):
        out = []
        while s:
            i, p = max(((i, p) for i, p in self.V.items() if i and s.startswith(p)), key=lambda x: len(x[1]))
            out.append(i)
            s = s[len(p):]
        return out


FAKE_TOOL_ENGINE = r"""
import sys, json
k = 0
for line in sys.stdin:
    req = json.loads(line)
    if req.get("lockstep"):
        cand = (req["_order"] * 64)[:64]
        n = 0
        while n < req["max_tokens"]:
            print(json.dumps({"cand": cand, "lv": [0.0] * 64}), flush=True)
            r = json.loads(sys.stdin.readline())
            if r.get("stop"):
                break
            t = r["force"] if "force" in r else cand[r["allow"][0]]
            print(json.dumps({"tok": t}), flush=True)
            n += 1
        print(json.dumps({"done": True, "tokens": n, "forced": 0, "prompt_toks": len(req["prompt_ids"])}), flush=True)
        continue
    script = req["_scripts"][min(k, len(req["_scripts"]) - 1)]; k += 1
    out = script[:req["max_tokens"]]
    for t in out:
        print(json.dumps({"tok": t}), flush=True)
    print(json.dumps({"done": True, "tokens": max(0, len(out) - 1), "prompt_toks": len(req["prompt_ids"])}), flush=True)
"""


class TestToolLockstep(unittest.TestCase):
    """tool_choice required/bernama: sisa <tool_call> di-constrain → selalu tool_call valid, penutup persis template."""

    def test_automaton(self):
        from bihaba_serve.tools import ToolCallPrefix, parse_tool_calls
        T = [_WEATHER, {"type": "function", "function": {"name": "calc"}}]
        a = ToolCallPrefix(["get_weather", "calc"])
        self.assertTrue(a.feed('get_weather", "arguments": {"city": "A"}}\n</tool_call>') and a.done)
        for bad in ('rm', 'get_weather", "arguments": [1]', 'calc", "arguments": {}}\n<x', 'calc", "arguments": {}} '):
            self.assertFalse(ToolCallPrefix(["get_weather", "calc"]).feed(bad), bad)
        for pre in ("", "g", "get_weather", 'calc", "arg', 'calc", "arguments": ', 'calc", "arguments": {"x": [1, "y',
                    'calc", "arguments": {}', 'calc", "arguments": {}}\n</tool'):
            a = ToolCallPrefix(["get_weather", "calc"])
            self.assertTrue(a.feed(pre), pre)
            txt = '<tool_call>\n{"name": "' + pre + a.closing()
            c, calls, e = parse_tool_calls(txt, T)
            self.assertEqual((e, len(calls)), ([], 1), txt)            # penutup terpendek selalu tool_call valid
        b = ToolCallPrefix()                                             # nama sudah dipaksa
        self.assertTrue(b.feed('{"city": "X"}}\n</tool_call>') and b.done)
        self.assertEqual(ToolCallPrefix().closing(), "{}}\n</tool_call>")

    def _d(self, order):
        import subprocess
        d = object.__new__(_RealEngineDaemon)
        d.proc = subprocess.Popen([sys.executable, "-c", FAKE_LOCKSTEP_ENGINE], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, bufsize=1)
        d.lock, d.tok, d.can_lockstep, d.enable_thinking = threading.Lock(), _TTok(), True, False
        d.default_temp, d.default_rep_pen, d.baked_toks, d.max_seq = 0.0, 1.0, 0, 4096
        orig = d._payload

        def pl(*a, **k):
            p, e = orig(*a, **k)
            if p is not None:
                p["_order"] = order
            return p, e
        d._payload = pl
        self.addCleanup(lambda: (d.proc.kill(), d.proc.wait(), d.proc.stdin.close(), d.proc.stdout.close()))
        return d

    def _gen(self, d, force, names, max_tokens=60):
        from bihaba_serve.tools import ToolCallPrefix, parse_tool_calls
        evs = list(d._stream_json([], matcher=ToolCallPrefix(names), prompt=([11, 12], 0), max_tokens=max_tokens))
        txt = force + "".join(e.get("delta", "") for e in evs)
        return txt, evs[-1]["stats"], parse_tool_calls(txt, [_WEATHER, {"type": "function", "function": {"name": "calc"}}])

    def test_required_picks_valid_tokens(self):
        d = self._d([14, 5, 6, 7, 10, 11, 12, 8, 13, 9, 15, 2, 3, 0])
        txt, st, (c, calls, e) = self._gen(d, '<tool_call>\n{"name": "', ["get_weather", "calc"])
        self.assertEqual(txt, '<tool_call>\n{"name": "get_weather", "arguments": {"city": "city"}}\n</tool_call>')
        self.assertEqual((st["tool_call_valid"], st["finish_reason"], e), (True, "stop", []))
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "city"})       # greedy: kandidat sah tertinggi

    def test_auto_constrains_spontaneous_call(self):
        import subprocess
        from bihaba_serve.tools import ToolStream, parse_tool_calls
        d = object.__new__(_RealEngineDaemon)
        d.proc = subprocess.Popen([sys.executable, "-c", FAKE_TOOL_ENGINE], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, bufsize=1)
        d.lock, d.tok, d.can_lockstep, d.enable_thinking = threading.Lock(), _TTok(), True, False
        d.default_temp, d.default_rep_pen, d.baked_toks, d.max_seq, d.can_cancel = 0.0, 1.0, 0, 4096, False
        self.addCleanup(lambda: (d.proc.kill(), d.proc.wait(), d.proc.stdin.close(), d.proc.stdout.close()))
        orig = d._payload

        def pl(*a, **k):
            p, e = orig(*a, **k)
            if p is not None:
                # segmen biasa 1: "Hello " lalu <tool_call> lalu sampah; segmen biasa 2 (setelah call): "Hello" + EOS
                p["_scripts"] = [[14, 20, 1, 13, 13, 13], [14, 0]]
                p["_order"] = [14, 5, 6, 7, 10, 11, 12, 9, 15, 2, 0]      # lockstep: sebagian besar kandidat tidak sah
            return p, e
        d._payload = pl
        T = [_WEATHER, {"type": "function", "function": {"name": "calc"}}]
        evs = list(d._stream_tools_auto([11, 12], 0, T, {"max_tokens": 80, "temperature": 0.0}))
        text = "".join(e.get("delta", "") for e in evs)
        self.assertEqual(text, 'Hello <tool_call>\n{"name": "get_weather", "arguments": {"city": "city"}}\n</tool_call>Hello')
        c, calls, e = parse_tool_calls(text, T)
        self.assertEqual((c, len(calls), e), ("Hello Hello", 1, []))
        st = evs[-1]["stats"]
        self.assertEqual((st["tool_segments"], st["prompt_tokens"], st["finish_reason"]), (1, 2, "stop"))
        ts = ToolStream(T)                                                  # jalur stream server: hasil sama
        sev = [x for e in evs if "delta" in e for x in ts.feed(e["delta"])] + ts.finish()
        self.assertEqual(sum("tool_call" in x for x in sev), 1)

    def test_garbage_model_still_valid(self):
        for order, names in (([14, 13, 0], ["get_weather", "calc"]), ([13, 14, 0], None), ([0], None)):
            d = self._d(order)
            force = '<tool_call>\n{"name": "' if names else '<tool_call>\n{"name": "get_weather", "arguments": '
            txt, st, (c, calls, e) = self._gen(d, force, names, max_tokens=40)
            self.assertEqual((e, len(calls), st["tool_call_valid"]), ([], 1, True), txt)
            self.assertTrue(txt.endswith("}\n</tool_call>"), txt)


def _kisi_min(tensors=(("emb", 0, (4, 32), None),), minor=1, prov=b'{"license":"Apache-2.0"}'):
    """Minimal valid KISI0004 file (spec 4.1 canonical layout), built independently of the reference writer."""
    import struct as st
    A = 16384
    fnv = lambda b: __import__("functools").reduce(lambda h, x: ((h ^ x) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF, b, 0xCBF29CE484222325)
    dsz = {0: 4, 1: 2, 2: 2}
    secs = []
    tdir, payload = b"", b""
    for name, dt, shape, data in tensors:
        n = 1
        for d in shape:
            n *= d
        data = data if data is not None else bytes((i * 7) % 251 for i in range(n * dsz[dt]))
        off = len(payload)
        payload += data + bytes((-len(data)) % 64)
        tdir += st.pack("<96sII4QQQiI", name.encode(), dt, len(shape), *(list(shape) + [0] * (4 - len(shape))), off, len(data), -1, 0)
    layer = st.pack("<8IQQ", 2, 32, 1, 0, 0, 0, 0, 0, 0, 0)
    modal = bytes(128)
    parts = [tdir, layer, b"", b"", prov, modal]
    meta, offs = b"", []
    for b in parts:
        offs.append((A + len(meta), len(b)))
        meta += b + bytes((-len(b)) % 8)
    pay_off = A + ((len(meta) + A - 1) // A) * A
    size = pay_off + len(payload)
    tdir2 = b""   # absolute tensor offsets
    for i in range(len(tensors)):
        e = bytearray(tdir[160 * i:160 * (i + 1)])
        o = st.unpack_from("<Q", e, 136)[0]
        st.pack_into("<Q", e, 136, pay_off + o)
        tdir2 += bytes(e)
    meta = tdir2 + meta[len(tdir2):]
    hdr = bytearray(A)
    st.pack_into("<8s12I2I7Q", hdr, 0, b"KISI0004", 4, minor, 1, 32, 1, 0, 0, 0, 4, len(tensors), 0, 1, 0, 0,
                 size, A, len(meta), fnv(meta), pay_off, len(payload), 0)
    for i, (o, n) in enumerate(offs):
        st.pack_into("<QQ", hdr, 120 + 16 * i, o, n)
    return bytes(hdr) + meta + bytes(pay_off - A - len(meta)) + payload


class TestKisiReader(unittest.TestCase):
    """KISI 4.3 reader (engines/kisi/kisi_reader.h): validates before use, reads values bit-exactly."""

    @classmethod
    def setUpClass(cls):
        import shutil
        import subprocess
        cxx = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
        if not cxx:
            raise unittest.SkipTest("no C++ compiler")
        cls.tmp = tempfile.mkdtemp()
        cls.exe = os.path.join(cls.tmp, "kisi_cek")
        src = Path(__file__).resolve().parents[1] / "engines/kisi/kisi_cek.cpp"
        r = subprocess.run([cxx, "-std=c++17", "-O1", "-o", cls.exe, str(src)], capture_output=True, text=True)
        if r.returncode:
            raise AssertionError(r.stderr[-2000:])

    def _run(self, blob, cmd="check"):
        import subprocess
        f = os.path.join(self.tmp, "x.kisi4")
        with open(f, "wb") as fh:
            fh.write(blob)
        return subprocess.run([self.exe, cmd, f], capture_output=True, text=True)

    def test_valid_and_values(self):
        import struct as st
        vals = [1.5, -0.0, 3.0e-5, -2.25] * 32
        blob = _kisi_min(tensors=(("emb", 0, (4, 32), st.pack("<128f", *vals)), ("x.h", 1, (32,), None)))
        r = self._run(blob)
        self.assertEqual(r.returncode, 0, r.stderr)
        d = json.loads(self._run(blob, "dump").stdout)
        fnv = lambda b: __import__("functools").reduce(lambda h, x: ((h ^ x) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF, b, 0xCBF29CE484222325)
        emb = [t for t in d["tensors"] if t["name"] == "emb"][0]
        self.assertEqual(emb["value_fnv1a64"], "%016x" % fnv(st.pack("<128f", *vals)))
        self.assertEqual((d["minor"], d["layers"], d["profile"], d["tokenizer"]), (1, ["delta"], None, None))

    def test_rejects_with_rule(self):
        blob = bytearray(_kisi_min())
        cases = {
            "H05": bytes(blob[:-64]),                                    # truncated download
            "H11": bytes(blob[:16384 + 3]) + b"\xff" + bytes(blob[16384 + 4:]),   # meta zone changed
            "H04": bytes(blob[:12]) + (4).to_bytes(4, "little") + bytes(blob[16:]),   # minor 4 > reader (4.3)
            "H02": b"KISI0003" + bytes(blob[8:]),
            "H01": bytes(blob[:100]),
        }
        for rule, b in cases.items():
            r = self._run(b)
            self.assertEqual(r.returncode, 1, rule)
            self.assertTrue(r.stderr.startswith(rule + ":"), (rule, r.stderr))
        r = self._run(_kisi_min(prov=b'{"license": oops}'))
        self.assertTrue(r.stderr.startswith("P01:"), r.stderr)


class TestKisiDetect(unittest.TestCase):
    """.kisi4 → engine kisi (build/bihaba-kisi); folder dengan beberapa .kisi4 = beberapa model; folder HF tanpa bobot dilewati."""

    def test_detect_and_scan(self):
        from bihaba_serve.detector import detect_model, scan_models_dir
        from bihaba_serve.daemon import QWEN35_FAMILY, SESSION_CACHE_BY_ENGINE, default_prefill_chunk
        with tempfile.TemporaryDirectory() as d:
            m = Path(d) / "Qwen-KISI"
            m.mkdir()
            (m / "config.json").write_text('{"model_type": "qwen3_5"}')   # folder HF tanpa *.safetensors
            for stem in ("m_bf16", "m_qpack4"):
                (m / (stem + ".kisi4")).write_bytes(_kisi_min())
            (m / "x-00001-of-00002.kisi4s").write_bytes(b"shard")          # shard bukan model
            (Path(d) / "lepas.kisi4").write_bytes(_kisi_min())
            info = detect_model(m / "m_qpack4.kisi4")
            self.assertEqual((info.engine, info.template, info.name, info.num_layers, info.hidden_size),
                             ("kisi", "qwen35", "m_qpack4", 1, 32))
            found = scan_models_dir(d)
            self.assertEqual(sorted(found), ["lepas", "m_bf16", "m_qpack4"])
            self.assertTrue(all(v.engine == "kisi" for v in found.values()))
            self.assertIn("kisi", QWEN35_FAMILY)
            self.assertTrue(SESSION_CACHE_BY_ENGINE["kisi"])
            self.assertEqual(default_prefill_chunk(info), 2048)
            bad = Path(d) / "rusak.kisi4"
            bad.write_bytes(b"BUKAN" * 20)
            with self.assertRaises(ValueError):
                detect_model(bad)
            self.assertNotIn("rusak", scan_models_dir(d))


class TestKisiFamily4Detect(unittest.TestCase):
    """KISI 4.4 profile family 4 (.kisi4, minor 4) → engine inkling, template jinja; visual.* → vision. The detector
    reads only header, profile family and tensor names (the engine validates the file)."""

    @staticmethod
    def _blob(minor, family, names):
        import struct as st
        h = bytearray(16384)
        h[:8] = b"KISI0004"
        st.pack_into("<4I", h, 8, 4, minor, 24, 2304)
        st.pack_into("<2I", h, 24, 24, 128)
        tens = b"".join(n.encode().ljust(160, b"\0") for n in names)
        st.pack_into("<QQ", h, 120, 16384, len(tens))                  # section 0: tensors
        st.pack_into("<QQ", h, 120 + 16 * 6, 16384 + len(tens), 512)   # section 6: profile
        return bytes(h) + tens + st.pack("<2I", family, 2) + bytes(504)

    def test_family4(self):
        from bihaba_serve.detector import detect_model, scan_models_dir
        with tempfile.TemporaryDirectory() as d:
            for nm, minor, fam, names in (("ink", 4, 4, ["emb", "visual.proj_in.weight"]), ("ink_teks", 4, 4, ["emb"]),
                                          ("lama", 3, 4, ["emb"]), ("qwen", 4, 1, ["emb"])):
                (Path(d) / (nm + ".kisi4")).write_bytes(self._blob(minor, fam, names))
            got = {k: (v.engine, v.template, v.vision) for k, v in scan_models_dir(d).items()}
            self.assertEqual(got, {"ink": ("inkling", "jinja", True), "ink_teks": ("inkling", "jinja", False),
                                   "lama": ("kisi", "qwen35", False), "qwen": ("kisi", "qwen35", False)})
            self.assertEqual(detect_model(Path(d) / "ink.kisi4").model_type, "inkling2_loop")


class TestVoiceRegression(unittest.TestCase):
    """cek_suara.py: WER & resample benar; uji_semua punya baris suara (dilewati bila model STT/TTS tidak ada)."""

    def test_helpers_and_wiring(self):
        import array, io, math, wave
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        import cek_suara as C
        self.assertEqual(C.wer("Apa ibu kota Jepang?", "apa ibu kota jepang"), 0)
        self.assertAlmostEqual(C.wer("a b c d e", "a b x d"), 0.4)
        sr = 44100
        x = array.array("h", (int(8000 * math.sin(2 * math.pi * 440 * i / sr)) for i in range(sr)))
        bio = io.BytesIO()
        with wave.open(bio, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(x.tobytes())
        pcm, dur = C.to_16k_pcm(bio.getvalue())
        self.assertAlmostEqual(dur, 1.0, places=5)
        self.assertLessEqual(abs(len(pcm) // 2 - 16000), 1)
        self.assertEqual((C.WER_MAKS, C.RTF_MAKS, C.AUDIO_PERTAMA_MAKS_MS), (0.20, 0.5, 3000))   # patokan tetap
        u = (Path(__file__).resolve().parents[1] / "scripts/uji_semua.py").read_text()
        self.assertIn('"cek_suara.py"', u)
        self.assertIn("dilewati: model STT/TTS tidak ada", u)


class TestSessionDisk(unittest.TestCase):
    """Sesi token-persis di SSD (BIHABA_CKPT_DIR): selamat dari restart; hanya untuk tokenizer/template yang sama;
    sesi berisi gambar tidak disimpan; file 0600; tanpa env tidak ada file."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.model = Path(self.td.name) / "m"
        self.model.mkdir()
        (self.model / "tokenizer.json").write_text('{"v": 1}')
        self._env = os.environ.get("BIHABA_CKPT_DIR")
        os.environ["BIHABA_CKPT_DIR"] = str(Path(self.td.name) / "ck")

    def tearDown(self):
        if self._env is None:
            os.environ.pop("BIHABA_CKPT_DIR", None)
        else:
            os.environ["BIHABA_CKPT_DIR"] = self._env
        self.td.cleanup()

    def _d(self, engine="qwen35"):
        from types import SimpleNamespace as NS
        from collections import OrderedDict
        d = object.__new__(_RealEngineDaemon)
        d.info = NS(path=self.model, engine=engine, vision=True)
        d.tok = NS(template="qwen35")
        d.enable_thinking, d.session_cache, d._sessions = False, True, OrderedDict()
        d._sess_file = d._sess_disk_path()
        d._sess_disk_load()
        return d

    def _put(self, d, key, ids, has_img=False):
        k = [("user", key), ("assistant", "jawab")]
        d._sessions[((), tuple(k))] = {"key": k, "cards": (), "ids": ids, "prefix_len": 3, "vision": True, "has_img": has_img}

    def test_survives_restart_and_guards(self):
        a = self._d()
        self._put(a, "dokumen panjang", [1, 2, 3, 65534, 271, 65535, 271, 9, 7])
        self._put(a, "ada gambar", [5, 6], has_img=True)
        a._sess_disk_save()
        self.assertEqual(oct(a._sess_file.stat().st_mode & 0o777), "0o600")
        self.assertEqual(oct(a._sess_file.parent.stat().st_mode & 0o777), "0o700")
        b = self._d()                                                     # "restart"
        got = list(b._sessions.values())
        self.assertEqual(len(got), 1)                                     # sesi bergambar tidak disimpan
        self.assertEqual(got[0]["ids"], [1, 2, 3, 65534, 271, 65535, 271, 9, 7])   # id persis, termasuk blok think
        self.assertTrue(got[0]["vision"])                                 # model ber-visi tanpa gambar tetap disimpan
        (self.model / "tokenizer.json").write_text('{"v": 2}')            # model lain di path yang sama
        self.assertEqual(len(self._d()._sessions), 0)

    def test_off_without_env_or_other_engine(self):
        self.assertIsNone(self._d(engine="transformer")._sess_file)
        os.environ.pop("BIHABA_CKPT_DIR")
        self.assertIsNone(self._d()._sess_file)


@unittest.skipIf(os.name == "nt", "butuh pipe POSIX")
class TestBestOfK(unittest.TestCase):
    """P6: n kandidat berurutan; kandidat ke-2.. meminta engine memakai ulang KV prompt ('fork'), seed s, s+1, …"""

    def _d(self, can_fork):
        import subprocess
        from bihaba_serve.daemon import EngineDaemon
        d = object.__new__(EngineDaemon)
        d.proc = subprocess.Popen([sys.executable, "-c", FAKE_FORK_ENGINE], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, bufsize=1)
        d.lock, d.tok, d.can_cancel, d.can_fork = threading.Lock(), _Tok(), False, can_fork
        d.default_temp, d.default_rep_pen, d.baked_toks = 0.8, 1.0, 0
        d.stream_tokens = lambda messages, **kw: d.stream_prompt_ids([1, 2], **kw)
        self.addCleanup(lambda: (d.proc.kill(), d.proc.wait(), d.proc.stdin.close(), d.proc.stdout.close()))
        return d

    def test_seeds_and_fork(self):
        c = self._d(True).complete_n([{"role": "user", "content": "x"}], 3, seed=7, max_tokens=4)
        self.assertEqual([(x["stats"]["seed"], x["stats"]["fork"]) for x in c], [(7, False), (8, True), (9, True)])
        self.assertEqual(len({x["text"] for x in c}), 3)                       # seed beda → kandidat beda
        c = self._d(False).complete_n([{"role": "user", "content": "x"}], 2, max_tokens=4)
        self.assertEqual([x["stats"]["fork"] for x in c], [False, False])        # engine tanpa fork: tidak dikirim
        self.assertEqual([x["stats"]["seed"] for x in c], [None, None])          # tanpa seed: acak per kandidat

    def test_engine_fork_is_opt_in(self):
        mm = (Path(__file__).resolve().parents[1] / "engines/transformer/main.mm").read_text()
        self.assertIn("if (fork_next && lcp_live == pids.size() && lcp_live > 1) lcp_live = pids.size() - 1;", mm)
        self.assertIn("fork_next = false;", mm)                                  # direset tiap request
        self.assertIn('eng.fork_next = [req[@"fork"] boolValue];', mm)


FAKE_BRANCH_ENGINE = r'''
import sys, json
for line in sys.stdin:
    req = json.loads(line)
    n, mt = req.get("branches", 0), req["max_tokens"]
    if n and req["prompt_ids"][0] == 99:
        print(json.dumps({"done": True, "error": "branches_unavailable", "tokens": 0}), flush=True); continue
    if not n:                                   # jalur biasa (fallback berurutan)
        for i in range(3):
            print(json.dumps({"tok": 7}), flush=True)
        print(json.dumps({"done": True, "tokens": 2, "fork": req.get("fork", False)}), flush=True); continue
    for step in range(mt):
        for b in range(n):
            t = 0 if (b == 1 and step == 2) else (b + 1 + step % 3)     # cabang 1: EOS di langkah 3
            print(json.dumps({"tok": t, "b": b}), flush=True)
    print(json.dumps({"done": True, "branches": n, "tokens": n * mt - n, "tps": 999.0, "prefill_ms": 5.0,
                      "reused": 0, "steps": mt - 1, "prompt_toks": len(req["prompt_ids"])}), flush=True)
'''


@unittest.skipIf(os.name == "nt", "butuh pipe POSIX")
class TestBestOfParallel(unittest.TestCase):
    '''P6b: n kandidat dalam satu generasi engine (token {"tok","b"}); EOS/stop/loop per cabang; fallback berurutan.'''

    def _d(self, first=1, max_branches=8):
        import subprocess
        from types import SimpleNamespace as NS
        d = object.__new__(_RealEngineDaemon)
        d.proc = subprocess.Popen([sys.executable, "-c", FAKE_BRANCH_ENGINE], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, bufsize=1)
        tok = _Tok()
        tok.format_chat_with_prefix = lambda messages, enable_thinking=False: ([first, 2, 3], 0)
        d.lock, d.tok, d.can_cancel, d.can_fork, d.max_branches = threading.Lock(), tok, False, True, max_branches
        d.default_temp, d.default_rep_pen, d.baked_toks, d.enable_thinking, d.max_seq = 0.8, 1.0, 0, False, 4096
        d.stream_tokens = lambda messages, **kw: d.stream_prompt_ids([first, 2, 3], **kw)
        self.addCleanup(lambda: (d.proc.kill(), d.proc.wait(), d.proc.stdin.close(), d.proc.stdout.close()))
        return d

    def test_parallel_candidates(self):
        msgs = [{"role": "user", "content": "x"}]
        c = self._d().complete_n(msgs, 3, max_tokens=6, seed=1)
        self.assertEqual(len(c), 3)
        self.assertEqual([x["stats"]["branches"] for x in c], [3, 3, 3])
        self.assertEqual(c[1]["text"], "bc")                                    # token 2, 3, lalu EOS di langkah ke-3
        self.assertEqual((c[0]["stats"]["finish_reason"], c[1]["stats"]["finish_reason"]), ("length", "stop"))
        self.assertEqual(c[0]["text"], "abcabc")
        c = self._d().complete_n(msgs, 3, max_tokens=6, stop=["ca"])            # stop sequence per cabang
        self.assertEqual(c[0]["text"], "ab")
        self.assertEqual(c[0]["stats"]["finish_reason"], "stop")

    def test_fallbacks(self):
        msgs = [{"role": "user", "content": "x"}]
        c = self._d(first=99).complete_n(msgs, 2, max_tokens=4)                 # memori cabang tidak cukup
        self.assertEqual([x["stats"].get("fork") for x in c], [False, True])     # → berurutan, KV prompt dipakai ulang
        c = self._d().complete_n(msgs, 2, max_tokens=4, rep_penalty=1.2)          # repetition penalty → berurutan
        self.assertNotIn("branches", c[0]["stats"])
        c = self._d(max_branches=0).complete_n(msgs, 2, max_tokens=4)            # engine tanpa cabang
        self.assertNotIn("branches", c[0]["stats"])

    def test_engine_contract(self):
        mm = (Path(__file__).resolve().parents[1] / "engines/transformer/main.mm").read_text()
        for frag in ("static bool generate_branches(", "bool br_begin(int k, int P, int len)",
                     'req[@"branches"]', "branches_unavailable", "id<MTLBuffer> __strong& kc",
                     "if (br_n == 0) {                                         // mode biasa", "toks.resize(static_cast<size_t>(k));"):
            self.assertIn(frag, mm)


from bihaba_serve.daemon import EngineDaemon as _RealEngineDaemon   # noqa: E402


class _CardD:
    """EngineDaemon tiruan untuk tes kartu P5: mencatat argumen start + kwargs generasi."""
    fail = False
    made: list = []

    def __init__(self, info, repo, **kw):
        if _CardD.fail:
            raise RuntimeError("engine gagal start (tiruan)")
        self.info, self.kw, self.model_name, self.closed, self.seen = info, kw, info.name, False, []
        self.arch, self.active_top_k, self.max_seq, self.baked_toks, self.max_spec = "qwen3", 0, 4096, 0, 7
        _CardD.made.append(self)

    def close(self):
        self.closed = True

    complete_n = _RealEngineDaemon.complete_n     # kelas asli (EngineDaemon modul ditukar selama tes kartu)

    def stream_tokens(self, messages, **kw):
        self.seen.append(kw)
        yield {"delta": "ok"}
        yield {"done": True, "stats": {"prompt_tokens": 3, "tokens": 1, "tps": 1.0, "finish_reason": "stop"}}


class TestCardsAPI(unittest.TestCase):
    """P5: paket modular terdeteksi, kartu per request (alias + field cards), muat/lepas/lebur lewat pool & HTTP,
    keamanan path, kunci sesi menyertakan kartu."""

    def setUp(self):
        from bihaba_serve import cards as C, daemon as D
        self.td = tempfile.TemporaryDirectory()
        self._env = os.environ.get("BIHABA_CACHE_DIR")
        os.environ["BIHABA_CACHE_DIR"] = self.td.name + "/cache"
        # resolve(): di macOS /var/folders → /private/var/folders; server me-resolve path kartu (pengaman symlink)
        root = self.root = Path(self.td.name).resolve() / "Bihaba-Modular-1-0.3B-preview-modular"
        (root / "base").mkdir(parents=True)
        (root / "cards").mkdir()
        (root / "base" / "config.json").write_text(json.dumps({"model_type": "qwen3", "num_hidden_layers": 28,
                                                                "hidden_size": 896}))
        _write_st(root / "base" / "model.safetensors", {"w": ("BF16", (4, 4))})
        bh = C.base_hash(root / "base")
        for dom in ("coding", "indo"):
            _write_st(root / "cards" / f"{dom}.safetensors",
                      {"model.layers.9.self_attn.q_proj.a": ("F32", (896, 16)),
                       "model.layers.9.self_attn.q_proj.b": ("F32", (16, 896))},
                      {"format": "bihaba-card/1", "rank": "16", "scale": "2.0", "base_hash": bh})
        (root / "cards" / "meta.json").write_text(json.dumps({"format": "bihaba-card/1", "base_hash": bh,
                                                               "domains": ["coding", "indo"]}))
        self._orig = D.EngineDaemon
        D.EngineDaemon = _CardD
        _CardD.fail, _CardD.made = False, []
        self._out = sys.stdout
        sys.stdout = io.StringIO()
        self.pool = D.ModelPool(Path("."), default_model=str(root))

    def tearDown(self):
        from bihaba_serve import daemon as D
        D.EngineDaemon = self._orig
        sys.stdout = self._out
        if self._env is None:
            os.environ.pop("BIHABA_CACHE_DIR", None)
        else:
            os.environ["BIHABA_CACHE_DIR"] = self._env
        self.td.cleanup()

    def test_modular_package_detected(self):
        from bihaba_serve.detector import detect_model, scan_models_dir
        info = detect_model(self.root)
        self.assertEqual((info.name, info.engine, info.path.name), (self.root.name, "transformer", "base"))
        self.assertEqual(info.cards_dir, self.root / "cards")
        self.assertIn(self.root.name, scan_models_dir(self.root.parent))

    def test_autoload_and_request_cards(self):
        p, X = self.pool, self.root.name
        a = p.active
        self.assertEqual(sorted(n for n, _, _ in a.kw["cards"]), ["coding", "indo"])   # bank dimuat saat start
        self.assertNotIn("merge", a.kw)
        self.assertEqual(p.request_cards(None, None), {})
        self.assertEqual(p.request_cards(f"{X}+coding", None), {"coding": 1.0})
        self.assertEqual(p.request_cards(X.lower() + "+coding", {"indo": 0.5}), {"coding": 1.0, "indo": 0.5})
        self.assertEqual(p.request_cards(None, ["indo"]), {"indo": 1.0})
        self.assertEqual(p.request_cards(None, {"coding": 0}), {})                    # α 0 = mati
        for bad in ({"nope": 1}, {"coding": 5}, {"coding": "x"}, "auto", 3):
            with self.assertRaises(ValueError, msg=bad):
                p.request_cards(None, bad)
        self.assertIs(p.get_daemon(f"{X}+coding"), a)                               # alias: engine sama, tanpa swap
        ids = [m["id"] for m in p.model_aliases()]
        self.assertIn(f"{X}+coding", ids)

    def test_modular_daemon_gets_defaults_and_loop_guard(self):
        from bihaba_serve.daemon import LOOP_GUARD_MODULAR, MODULAR_SAMPLING
        kw = self.pool.active.kw
        self.assertEqual(kw["gen_defaults"], MODULAR_SAMPLING)
        self.assertEqual(kw["loop_guard"], LOOP_GUARD_MODULAR)
        self.pool.cards_merge("coding", 1.0)                       # varian lebur: pengaman & default sama
        self.assertEqual(self.pool.active.kw["loop_guard"], LOOP_GUARD_MODULAR)

    def test_merge_is_separate_variant_and_unmerge(self):
        p, X = self.pool, self.root.name
        rt = p.active
        r = p.cards_merge("coding", 0.5)
        self.assertEqual(r["model"], f"{X}+coding@merged")
        m = p.active
        self.assertTrue(rt.closed)
        self.assertEqual(m.kw["merge"], {"coding": 0.5})
        self.assertEqual(m.variant, (X, (("coding", 0.5),)))
        with self.assertRaises(ValueError):                         # varian lebur: tanpa kartu per request
            p.request_cards(f"{X}+coding@merged", {"indo": 1})
        self.assertEqual(p.request_cards(f"{X}+coding@merged", None), {})   # alias lebur sendiri: sah, tanpa kartu runtime
        self.assertEqual(p.request_cards(None, None), {})
        self.assertIs(p.get_daemon(f"{X}+coding@merged"), m)
        back = p.get_daemon(X)                                      # base diminta → engine runtime, bukan yang lebur
        self.assertIsNot(back, m)
        self.assertNotIn("merge", back.kw)
        self.assertEqual(p.get_daemon(f"{X}+coding@merged").kw["merge"], {"coding": 0.5})
        p.cards_unmerge()
        self.assertEqual(p.active.variant, (X, ()))
        self.assertEqual(p.card_state[X]["merge"], {})

    def test_load_unload_and_failed_respawn_keeps_old(self):
        p = self.pool
        p.cards_unload("indo")
        self.assertEqual([n for n, _, _ in p.active.kw["cards"]], ["coding"])
        with self.assertRaises(ValueError):
            p.request_cards(None, {"indo": 1})
        old = p.active
        _CardD.fail = True
        with self.assertRaises(RuntimeError):
            p.cards_load("indo")
        self.assertIs(p.active, old)                                # engine lama tetap melayani
        self.assertFalse(old.closed)
        self.assertNotIn("indo", p.card_state[self.root.name]["loaded"])
        _CardD.fail = False
        p.cards_load("indo", scale=1.5)
        self.assertIn(("indo", str(self.root / "cards" / "indo.safetensors"), 1.5), p.active.kw["cards"])

    def test_card_path_security(self):
        from bihaba_serve import cards as C
        for bad in ("../coding", "/etc/passwd", "a/b", "", ".hidden", "x" * 65):
            with self.assertRaises(C.CardError, msg=bad):
                C.bank_card(self.root / "cards", bad)
        out = Path(self.td.name).resolve() / "luar"
        out.mkdir()
        (out / "evil.safetensors").write_bytes((self.root / "cards" / "coding.safetensors").read_bytes())
        (self.root / "cards" / "evil.safetensors").symlink_to(out / "evil.safetensors")
        meta = json.loads((self.root / "cards" / "meta.json").read_text())
        meta["domains"].append("evil")
        (self.root / "cards" / "meta.json").write_text(json.dumps(meta))
        with self.assertRaises(C.CardError):                       # symlink keluar folder kartu → ditolak
            C.bank_card(self.root / "cards", "evil")

    def test_card_mismatched_base_refused(self):
        from bihaba_serve import cards as C
        _write_st(self.root / "cards" / "indo.safetensors",
                  {"model.layers.9.self_attn.q_proj.a": ("F32", (896, 16)),
                   "model.layers.9.self_attn.q_proj.b": ("F32", (16, 896))},
                  {"format": "bihaba-card/1", "rank": "16", "scale": "2.0", "base_hash": "sha256:lain"})
        meta = json.loads((self.root / "cards" / "meta.json").read_text())
        meta.pop("base_hash")
        (self.root / "cards" / "meta.json").write_text(json.dumps(meta))
        p = self.pool
        p.cards_unload("indo")
        with self.assertRaises(C.CardError):
            p.cards_load("indo")

    def test_session_key_includes_cards(self):
        from collections import OrderedDict
        d = object.__new__(self._orig)
        d._sessions = OrderedDict()
        key = [("user", "hai")]
        d._sessions[((("coding", 1.0),), tuple(key + [("assistant", "x")]))] = {
            "key": key + [("assistant", "x")], "ids": [1, 2], "prefix_len": 0, "cards": (("coding", 1.0),)}
        msgs = [{"role": "user", "content": "hai"}, {"role": "assistant", "content": "x"}, {"role": "user", "content": "lagi"}]
        k2 = key + [("assistant", "x"), ("user", "lagi")]
        self.assertIsNone(d._session_prompt(msgs, k2, ()))                    # tanpa kartu ≠ sesi berkartu
        self.assertIsNone(d._session_prompt(msgs, k2, (("coding", 0.5),)))     # α beda ≠ sesi lama
        from types import SimpleNamespace
        d.tok, d.enable_thinking = SimpleNamespace(template="chatml", encode_raw=lambda t: [9]), False
        hit = d._session_prompt(msgs, k2, (("coding", 1.0),))                 # set kartu + α sama → lanjut sesi
        self.assertEqual(hit[0][:2], [1, 2])

    def test_http_routes(self):
        import socket, time
        X = self.root.name
        s_ = socket.socket(); s_.bind(("127.0.0.1", 0)); port = s_.getsockname()[1]; s_.close()
        threading.Thread(target=srv.run_server, args=(self.pool, "127.0.0.1", port), daemon=True).start()
        base = f"http://127.0.0.1:{port}"
        for _ in range(50):
            try:
                urllib.request.urlopen(base + "/health", timeout=1)
                break
            except Exception:
                time.sleep(0.05)

        def call(method, path, body=None):
            r = urllib.request.Request(base + path, method=method,
                                       data=json.dumps(body).encode() if body is not None else None)
            try:
                with urllib.request.urlopen(r, timeout=10) as resp:
                    return resp.status, json.loads(resp.read())
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read())

        st, js = call("GET", "/v1/cards")
        self.assertEqual(st, 200)
        self.assertEqual({c["id"]: c["loaded"] for c in js["data"]}, {"coding": True, "indo": True})
        self.assertTrue(all(c["base_ok"] for c in js["data"]))
        st, js = call("POST", "/v1/cards/load", {"name": "../coding"})
        self.assertEqual(st, 400)
        st, js = call("DELETE", "/v1/cards/indo")
        self.assertEqual((st, js), (200, {"unloaded": "indo"}))
        st, js = call("POST", "/v1/chat/completions", {"model": f"{X}+indo", "messages": [{"role": "user", "content": "a"}]})
        self.assertEqual(st, 400)                                   # kartu tidak termuat → 400 sebelum antre
        st, js = call("POST", "/v1/chat/completions", {"model": f"{X}+coding", "cards": {"coding": 0.7},
                                                      "messages": [{"role": "user", "content": "a"}]})
        self.assertEqual(st, 200)
        self.assertEqual(self.pool.active.seen[-1]["cards"], {"coding": 0.7})
        self.assertEqual((js["bihaba_stats"]["cards"], js["bihaba_stats"]["card_mode"]), ({"coding": 0.7}, "runtime"))
        st, js = call("POST", "/v1/chat/completions", {"model": f"{X}+coding", "n": 3, "seed": 5,
                                                      "messages": [{"role": "user", "content": "a"}]})
        self.assertEqual((st, len(js["choices"]), [c["index"] for c in js["choices"]]), (200, 3, [0, 1, 2]))
        self.assertEqual([k.get("seed") for k in self.pool.active.seen[-3:]], [5, 6, 7])
        self.assertEqual([k.get("fork") for k in self.pool.active.seen[-3:]], [False, True, True])
        self.assertEqual((js["bihaba_stats"]["n"], len(js["bihaba_stats"]["candidates"])), (3, 3))
        self.assertEqual(js["usage"]["completion_tokens"], 3)
        for bad in ({"n": 9}, {"n": 2, "stream": True}, {"best_of_check": "python"}):
            st, _ = call("POST", "/v1/chat/completions", dict(bad, messages=[{"role": "user", "content": "a"}]))
            self.assertEqual(st, 400, bad)
        st, js = call("POST", "/v1/cards/merge", {"name": "coding", "alpha": 1})
        self.assertEqual(st, 200)
        st, js = call("GET", "/v1/models")
        self.assertIn(f"{X}+coding@merged", [m["id"] for m in js["data"]])
        st, js = call("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "a"}]})
        self.assertEqual(js["bihaba_stats"]["card_mode"], "merged")
        st, js = call("POST", "/v1/chat/completions", {"model": f"{X}+coding@merged",
                                                      "messages": [{"role": "user", "content": "a"}]})
        self.assertEqual((st, js["bihaba_stats"]["card_mode"]), (200, "merged"))
        self.assertNotIn("cards", self.pool.active.seen[-1])

    def test_health_variant_and_console_contract(self):
        import re as _re
        X = self.root.name
        self.pool.cards_merge("coding", 1.0)
        act = self.pool.active
        sv = (Path(__file__).resolve().parents[1] / "python/bihaba_serve/server.py").read_text()
        self.assertIn('"active_variant"', sv)
        self.assertEqual(f"{act.model_name}+{'+'.join(n for n, _ in act.variant[1])}@merged", f"{X}+coding@merged")
        ui = (Path(__file__).resolve().parents[1] / "python/bihaba_serve/web/index.html").read_text()
        # konsol: kartu dikirim lewat field 'cards', varian lebur tidak mengirim kartu, polling tidak membalik alias
        for frag in ("body.cards = rc", "isMergedSel()", "health.active_variant", '"/v1/cards/merge"', "/v1/cards/unmerge"):
            self.assertIn(frag, ui)
        ids = _re.search(r"\n  id: \{(.*?)\n  \},?\n  en: \{(.*?)\n  \}", ui, _re.S)
        keys = lambda body: set(_re.findall(r'"((?:crd|sec\.cards|chip\.merged)[\w.]*)":', body))   # noqa: E731
        self.assertTrue(keys(ids.group(1)))
        self.assertEqual(keys(ids.group(1)), keys(ids.group(2)))              # teks kartu ada di kedua bahasa

    def test_console_best_of_k_and_ckpt_dir(self):
        """Console best-of-k memakai body yang sama dengan Kirim (chatBody: sampling, seed, kartu) + n; batal → pesan
        kembali ke input. --ckpt-dir mengisi BIHABA_CKPT_DIR sebelum engine dibuat; banner menyebutnya."""
        root = Path(__file__).resolve().parents[1]
        ui = (root / "python/bihaba_serve/web/index.html").read_text()
        self.assertIn("Object.assign(chatBody(buildMessages(c)), { stream: true })", ui)   # Kirim
        self.assertIn("Object.assign(chatBody(buildMessages(c)), { n: k })", ui)            # best-of-k
        self.assertIn('$("input").value = best.text;', ui)
        cli = (root / "python/bihaba_serve/cli.py").read_text()
        i = cli.index('os.environ["BIHABA_CKPT_DIR"]')
        self.assertLess(i, cli.index("pool = ModelPool(", i))
        self.assertIn("Ckpt   :", (root / "python/bihaba_serve/server.py").read_text())

    def test_network_card_changes_need_api_key(self):
        sv = (Path(__file__).resolve().parents[1] / "python/bihaba_serve/server.py").read_text()
        self.assertIn('if not api_key and host not in ("127.0.0.1", "localhost", "::1"):', sv)
        self.assertIn("def _cards_admin_ok", sv)
        for route in ('"/v1/cards/load"', "def _do_DELETE"):
            i = sv.index(route)
            self.assertIn("_cards_admin_ok()", sv[i:i + 600])


class TestQueueHTTP(unittest.TestCase):
    """429 + Retry-After saat antrean penuh; klien yang putus selagi antre tidak memakai engine."""

    @classmethod
    def setUpClass(cls):
        import socket, time
        s = socket.socket(); s.bind(("127.0.0.1", 0)); cls.port = s.getsockname()[1]; s.close()
        cls.pool = _FakePool()
        cls.pool.active = _ScriptDaemon("x" * 40, delay=0.05)     # ±0,5 s per request
        cls.pool.gate.max_queue, cls.pool.gate.per_client = 1, 0
        cls._stdout = sys.stdout
        sys.stdout = io.StringIO()
        threading.Thread(target=srv.run_server, args=(cls.pool, "127.0.0.1", cls.port), daemon=True).start()
        for _ in range(50):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{cls.port}/health", timeout=1)
                break
            except Exception:
                time.sleep(0.05)
        sys.stdout = cls._stdout

    def _post(self, body, out):
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", data=json.dumps(body).encode())
        try:
            with urllib.request.urlopen(r, timeout=10) as resp:
                out.append((resp.status, None, json.loads(resp.read())))
        except urllib.error.HTTPError as e:
            out.append((e.code, e.headers.get("Retry-After"), json.loads(e.read())))

    def _wait(self, cond):
        import time as _t
        for _ in range(300):
            if cond():
                return
            _t.sleep(0.01)
        self.fail("kondisi tidak tercapai")

    def test_queue_full_429_then_disconnect_cancels(self):
        import socket
        g, d = self.pool.gate, self.pool.active
        msg = {"messages": [{"role": "user", "content": "hai"}]}
        res, ths = [], []
        n_seen = len(d.seen)
        ths.append(threading.Thread(target=self._post, args=(dict(msg, user="a"), res))); ths[-1].start()
        self._wait(lambda: g.snapshot()["busy"])
        ths.append(threading.Thread(target=self._post, args=(dict(msg, user="b"), res))); ths[-1].start()
        self._wait(lambda: g.queued == 1)
        self._post(dict(msg, user="c"), res)                          # antrean (1) penuh → 429 langsung
        code, retry, body = res[-1]
        self.assertEqual(code, 429)
        self.assertEqual(body["error"]["code"], "queue_full")
        self.assertTrue(retry and int(retry) >= 1)
        for t in ths:
            t.join(10)
        ok = [r for r in res if r[0] == 200]
        self.assertEqual(len(ok), 2)
        self.assertEqual(len(d.seen), n_seen + 2)

        # klien putus selagi antre: tiketnya dibatalkan dan engine tidak dipanggil untuknya
        g.max_queue = 4
        c0, n_seen = g.snapshot()["cancelled"], len(d.seen)
        th = threading.Thread(target=self._post, args=(dict(msg, user="a"), res)); th.start()
        self._wait(lambda: g.snapshot()["busy"])
        body = json.dumps(dict(msg, user="z")).encode()
        sk = socket.create_connection(("127.0.0.1", self.port), timeout=5)
        sk.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                   + f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
        self._wait(lambda: g.queued == 1)
        sk.close()
        self._wait(lambda: g.snapshot()["cancelled"] == c0 + 1)
        th.join(10)
        self.assertEqual(len(d.seen), n_seen + 1)
        m = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{self.port}/v1/metrics", timeout=5).read())
        self.assertEqual(m["queue"]["limits"]["max_queue"], 4)
        self.assertTrue(any(r["status"] == 499 for r in m["recent"]))
        self.assertTrue(any(r["status"] == 429 for r in m["recent"]))
        self.assertTrue(any(r.get("queue_ms") is not None and r["queue_ms"] > 100 for r in m["recent"]))



class _FakeImage:
    name = "Mage-Flow"

    def __init__(self, work):
        import threading as _t
        self.work, self.lock, self.calls = work, _t.Lock(), []

    def generate_n(self, prompt, outs, seeds, w, h, steps):
        from bihaba_serve.mage import white_png
        self.calls.append((prompt, list(seeds), w, h, steps))
        for o in outs:
            white_png(o, 16, 8)
        blocked = "Pikachu" in prompt
        return {"blocked": blocked, "gate_s": 0.5, "te_s": 0.1, "dit_s": 9.0, "vae_s": 0.2, "total_s": 9.8,
                "_verdict": {"categories": ["copyright"]}}


class TestImages(unittest.TestCase):
    """/v1/images/generations: kontrak OpenAI, gerbang tidak membocorkan kategori, validasi ukuran."""

    @classmethod
    def setUpClass(cls):
        import socket, time
        s = socket.socket(); s.bind(("127.0.0.1", 0)); cls.port = s.getsockname()[1]; s.close()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.pool = _FakePool()
        cls.img = _FakeImage(cls.tmp.name)
        cls.pool.get_image = lambda: cls.img
        out = sys.stdout
        sys.stdout = io.StringIO()
        threading.Thread(target=srv.run_server, args=(cls.pool, "127.0.0.1", cls.port), daemon=True).start()
        for _ in range(50):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{cls.port}/health", timeout=1)
                break
            except Exception:
                time.sleep(0.05)
        sys.stdout = out

    req = TestHTTP.req

    def test_ok_b64_png_and_seeds(self):
        import base64
        code, r = self.req("/v1/images/generations", {"prompt": "kucing", "n": 2, "seed": 7}, key=None)
        self.assertEqual(code, 200)
        self.assertEqual([d["seed"] for d in r["data"]], [7, 8])
        self.assertTrue(base64.b64decode(r["data"][0]["b64_json"]).startswith(b"\x89PNG"))
        self.assertEqual(os.listdir(self.tmp.name), [])          # file sementara dihapus

    def test_blocked_no_reason(self):
        code, r = self.req("/v1/images/generations", {"prompt": "Pikachu"}, key=None)
        self.assertEqual(code, 400)
        self.assertEqual(r["error"]["code"], "content_policy_violation")
        self.assertNotIn("copyright", json.dumps(r))
        self.assertEqual(os.listdir(self.tmp.name), [])

    def test_validation(self):
        for body in ({"prompt": "x", "size": "1000x1000"}, {"prompt": "x", "n": 9}, {"prompt": 3},
                     {"prompt": "x", "response_format": "url"}):
            code, _ = self.req("/v1/images/generations", body, key=None)
            self.assertEqual(code, 400, body)

    def test_mage_helpers(self):
        from bihaba_serve.mage import extract_json_object, gate_text
        from bihaba_serve.mage_policy import CONTENT_FILTER_SYSTEM
        self.assertEqual(extract_json_object('```json\n{"violates": true}\n```'), {"violates": True})
        with self.assertRaises(ValueError):
            extract_json_object("tidak ada")
        t = gate_text("kucing")
        self.assertTrue(t.endswith("Prompt to classify:\nkucing<|im_end|>\n<|im_start|>assistant\n"))
        self.assertIn(CONTENT_FILTER_SYSTEM, t)


def _test_images_inactive(self):
    code, r = self.req("/v1/images/generations", {"prompt": "x"})
    self.assertEqual(code, 400)
    self.assertIn("--image-model", r["error"]["message"])


TestHTTP.test_images_inactive = _test_images_inactive   # server tanpa --image-model

if __name__ == "__main__":
    unittest.main(verbosity=2)


# ─── STT live: WebSocket /v1/audio/live dengan ASR palsu ─────────────────────
class _FakeAsr:
    class info:
        name = "fake-asr"

    def __init__(self):
        self.calls = []

    def transcribe_wav16k(self, wav, language=None, context=None, max_tokens=None):
        import wave as _w
        with _w.open(str(wav), "rb") as w:
            dur = w.getnframes() / 16000.0
        self.calls.append((round(dur, 2), language))
        return {"text": f"seg{len(self.calls)}", "language": language or "Indonesian", "duration": dur, "stats": {}}


class _AsrPool(_FakePool):
    def __init__(self):
        super().__init__()
        self.asr = _FakeAsr()
        self.asr_catalog = {"fake-asr": None}

    def get_asr(self):
        return self.asr


def _ws_frame(op, data):
    import os as _os, struct as _st
    mask = _os.urandom(4)
    n = len(data)
    head = bytes([0x80 | op]) + (bytes([0x80 | n]) if n < 126 else
                                 (bytes([0x80 | 126]) + _st.pack(">H", n) if n < 65536 else bytes([0x80 | 127]) + _st.pack(">Q", n)))
    return head + mask + bytes(b ^ mask[i & 3] for i, b in enumerate(data))


def _ws_read(sock):
    import struct as _st

    def rd(n):
        b = b""
        while len(b) < n:
            c = sock.recv(n - len(b))
            if not c:
                raise ConnectionError
            b += c
        return b
    h = rd(2)
    op, ln = h[0] & 0x0F, h[1] & 0x7F
    if ln == 126:
        ln = _st.unpack(">H", rd(2))[0]
    elif ln == 127:
        ln = _st.unpack(">Q", rd(8))[0]
    return op, rd(ln)


class TestLiveWs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import socket, time
        s = socket.socket(); s.bind(("127.0.0.1", 0)); cls.port = s.getsockname()[1]; s.close()
        cls.pool = _AsrPool()
        cls._stdout = sys.stdout
        sys.stdout = io.StringIO()
        threading.Thread(target=srv.run_server, args=(cls.pool, "127.0.0.1", cls.port),
                         kwargs=dict(api_key="rahasia"), daemon=True).start()
        for _ in range(50):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{cls.port}/health", timeout=1)
                break
            except Exception:
                time.sleep(0.05)
        sys.stdout = cls._stdout

    def _connect(self, key="rahasia"):
        import socket, base64, os as _os
        sock = socket.create_connection(("127.0.0.1", self.port), timeout=10)
        k = base64.b64encode(_os.urandom(16)).decode()
        sock.sendall((f"GET /v1/audio/live?key={key} HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                      f"Sec-WebSocket-Key: {k}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        resp = b""
        while b"\r\n\r\n" not in resp:
            resp += sock.recv(4096)
        return sock, k, resp.decode("latin-1")

    def test_handshake_rejects_bad_key(self):
        sock, _, resp = self._connect(key="salah")
        sock.close()
        self.assertIn(" 401 ", resp.splitlines()[0] + " ")

    def test_three_utterances_three_finals(self):
        import array, math
        from bihaba_serve.live import ws_accept
        sock, k, resp = self._connect()
        self.assertIn("101", resp.splitlines()[0])
        self.assertIn(ws_accept(k), resp)
        sock.sendall(_ws_frame(1, json.dumps({"type": "start", "language": "id", "silence_ms": 400}).encode()))
        self.assertEqual(json.loads(_ws_read(sock)[1])["type"], "ready")
        sr = 16000
        pcm = array.array("h")
        for burst in range(3):           # 0.5 s hening, 1.2 s nada, ×3, lalu 1 s hening
            pcm.extend([0] * (sr // 2))
            pcm.extend(int(6000 * math.sin(2 * math.pi * 300 * i / sr)) for i in range(int(1.2 * sr)))
        pcm.extend([0] * sr)
        raw = pcm.tobytes()
        for i in range(0, len(raw), 6400):   # potongan 200 ms
            sock.sendall(_ws_frame(2, raw[i:i + 6400]))
        sock.sendall(_ws_frame(1, json.dumps({"type": "stop"}).encode()))
        ev = []
        while True:
            op, data = _ws_read(sock)
            if op == 8:
                break
            ev.append(json.loads(data))
        sock.close()
        finals = [e for e in ev if e["type"] == "final"]
        self.assertEqual(len(finals), 3, ev)
        self.assertEqual(ev[-1]["type"], "end")
        self.assertEqual(ev[-1]["text"], "seg1 seg2 seg3")
        for f in finals:                  # tiap segmen ≈ 1.2 s ucapan + pra-onset 200 ms + hening 400 ms
            self.assertLess(f["end"] - f["start"], 2.2)
            self.assertGreater(f["end"] - f["start"], 1.2)
        self.assertTrue(all(lang == "id" for _, lang in self.pool.asr.calls))


# ─── Registri layanan: anggaran memori, pelepasan idle, /v1/services ─────────────────────
class TestServices(unittest.TestCase):
    def _pool(self, asr):
        import threading as _t, time as _time
        from bihaba_serve.daemon import ModelPool
        p = object.__new__(ModelPool)          # tanpa engine sungguhan
        p.active, p.asr, p.asr_catalog = None, asr, {"fake-asr": types_ns(name="fake-asr", path="/nonexistent")}
        p.asr_lock, p.asr_last_used, p.idle_unload_s = _t.Lock(), _time.time() - 100, 1
        p.mem_budget, p._stop = 0, _t.Event()
        p.tts, p.tts_spec = None, None
        return p

    def test_parse_say_voices(self):
        from bihaba_serve.tts import parse_say_voices
        out = ("Alex                en_US    # Most people recognize me by my voice.\n"
               "Damayanti           id_ID    # Halo, nama saya Damayanti.\n"
               "Eddy (English (US)) en_US    # Hello! My name is Eddy.\n"
               "garbage line\n")
        v = parse_say_voices(out)
        self.assertEqual([x["id"] for x in v], ["Alex", "Damayanti", "Eddy (English (US))"])
        self.assertEqual(v[1]["language"], "id")

    def test_tts_service_validation_and_wav(self):
        import wave as _w, io as _io
        from bihaba_serve import tts as T
        class _B(T.TtsBackend):
            name, family, sample_rate = "fake", "fake", 16000
            def voices(self): return [{"id": "x", "language": "id", "locale": "id_ID"}]
            def synthesize(self, text, voice=None, language=None, speed=1.0): return b"\x01\x00" * 16000
        svc = object.__new__(T.TtsService)
        svc.spec, svc.backend = "fake", _B()
        import threading as _t, time as _time
        svc.lock, svc.last_used, svc.users = _t.Lock(), _time.time(), 0
        body, info = svc.speech("halo", None, "id", 1.0, "wav")
        with _w.open(_io.BytesIO(body)) as w:
            self.assertEqual((w.getframerate(), w.getnframes()), (16000, 16000))
        self.assertEqual(info["duration"], 1.0)
        for bad in (("", "wav", 1.0), ("x" * 5000, "wav", 1.0), ("halo", "mp3", 1.0), ("halo", "wav", 9.0)):
            with self.assertRaises(T.TtsError):
                svc.speech(bad[0], None, None, bad[2], bad[1])

    def test_tts_catalog_and_switch(self):
        import threading as _t
        p = self._pool(None)
        p.tts_lock = _t.Lock()
        with tempfile.TemporaryDirectory() as td:
            st = Path(td, "supertonic-3", "onnx"); st.mkdir(parents=True)
            for f in ("vector_estimator.onnx", "vocoder.onnx"):
                (st / f).write_bytes(b"")
            Path(td, "bukan-tts").mkdir()
            p._init_tts_catalog(td, None)
            self.assertEqual(p.tts_spec, str(Path(td, "supertonic-3")))       # folder TTS pertama jadi pilihan awal
            self.assertEqual(p.tts_name(), "supertonic-3")
            self.assertNotIn("bukan-tts", p.tts_catalog)
            p.tts_catalog["system"] = "system"

            class _Svc:
                name, users, closed = "lama", 0, False
                def __init__(self): self.lock = _t.Lock()
                def close(self): self.closed = True
            old = _Svc(); p.tts = old
            p.select_tts("system")
            self.assertTrue(old.closed)
            self.assertIsNone(p.tts)
            self.assertEqual((p.tts_spec, p.tts_name()), ("system", "system"))
            busy = _Svc(); busy.users = 1; p.tts = busy
            from bihaba_serve.tts import TtsError
            with self.assertRaises(TtsError):
                p.select_tts("supertonic-3")                                   # sedang dipakai: tidak dilepas
            self.assertFalse(busy.closed)
            with self.assertRaises(TtsError):
                p.select_tts("tidak-ada")
            p.tts = None
            svc = {x["slot"]: x for x in p.services()}
            self.assertEqual(svc["tts"]["choices"], ["supertonic-3", "system"])

    def test_select_asr_switches_and_guards_live(self):
        import threading as _t
        from bihaba_serve.asr import AsrError
        p = self._pool(None)
        p.asr_catalog = {"a": types_ns(name="a", path="/x"), "b": types_ns(name="b", path="/y")}

        class _Asr:
            users, closed = 0, False
            def __init__(self, n): self.info = types_ns(name=n); self.lock = _t.Lock()
            def close(self): self.closed = True
        cur = _Asr("a"); p.asr = cur
        p.select_asr("b")
        self.assertTrue(cur.closed)
        self.assertIsNone(p.asr)
        self.assertEqual(list(p.asr_catalog), ["b", "a"])
        self.assertEqual(next(x for x in p.services() if x["slot"] == "stt")["choices"], ["b", "a"])
        live = _Asr("b"); live.users = 1; p.asr = live
        with self.assertRaises(AsrError):
            p.select_asr("a")
        self.assertFalse(live.closed)
        p.select_asr("b")                                                      # model yang sama: tidak apa-apa
        with self.assertRaises(AsrError):
            p.select_asr("c")

    def test_model_bytes(self):
        from bihaba_serve.daemon import model_bytes
        with tempfile.TemporaryDirectory() as td:
            Path(td, "a.safetensors").write_bytes(b"x" * 1000)
            Path(td, "b.safetensors").write_bytes(b"x" * 24)
            Path(td, "config.json").write_text("{}")
            self.assertEqual(model_bytes(types_ns(path=td)), 1024)

    def test_idle_unload_respects_live_sessions(self):
        import time as _time
        asr = _ClosableAsr()
        p = self._pool(asr)
        asr.users = 1                            # sesi live terbuka → tidak boleh dilepas
        p.start_idle_monitor(interval=0.02)
        _time.sleep(0.1)
        self.assertIs(p.asr, asr)
        asr.users = 0
        _time.sleep(0.1)
        p._stop.set()
        self.assertIsNone(p.asr)
        self.assertTrue(asr.closed)
        st = p.services()
        self.assertEqual([s["slot"] for s in st], ["chat", "stt"])
        self.assertFalse(st[1]["loaded"])


def types_ns(**kw):
    import types
    return types.SimpleNamespace(**kw)


class _ClosableAsr:
    def __init__(self):
        import threading as _t, time as _time
        self.lock, self.users, self.closed, self.last_used = _t.Lock(), 0, False, _time.time() - 100
        self.info = types_ns(name="fake-asr")

    def close(self):
        self.closed = True


# ─── Pekerja Supertonic dengan SDK palsu (protokol NDJSON, PCM16, deteksi sample rate) ─────────────────────
FAKE_SUPERTONIC = r'''
import numpy as np
class TTS:
    def __init__(self, model_dir=None, auto_download=False): self.d = model_dir
    def get_voice_style(self, voice_name): return voice_name
    def synthesize(self, text, voice_style=None, lang="en", speed=1.0, total_steps=None):
        n = int(44100 * 0.5 / speed)
        return np.sin(np.arange(n) / 10.0).astype(np.float32)[None, :] * 0.5, np.array([n / 44100.0])
'''


class TestSupertonicWorker(unittest.TestCase):
    def test_protocol(self):
        import subprocess, wave as _w
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy tidak ada")
        with tempfile.TemporaryDirectory() as td:
            pkg = Path(td, "pkg", "supertonic"); pkg.mkdir(parents=True)
            (pkg / "__init__.py").write_text(FAKE_SUPERTONIC)
            mdir = Path(td, "model", "voice_styles"); mdir.mkdir(parents=True)
            for v in ("F1", "M1"):
                (mdir / f"{v}.json").write_text("{}")
            worker = Path(__file__).resolve().parents[1] / "python" / "bihaba_serve" / "tts_worker_supertonic.py"
            env = dict(os.environ, PYTHONPATH=str(Path(td, "pkg")))
            p = subprocess.Popen([sys.executable, str(worker), str(mdir.parent)], stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, text=True, env=env)
            ready = json.loads(p.stdout.readline())
            self.assertEqual(ready["voices"], ["F1", "M1"])
            self.assertIn("id", ready["languages"])
            out = str(Path(td, "o.wav"))
            p.stdin.write(json.dumps({"text": "halo", "voice": "M1", "lang": "id", "speed": 1.0, "out": out}) + "\n")
            p.stdin.flush()
            r = json.loads(p.stdout.readline())
            self.assertTrue(r["ok"], r)
            self.assertEqual(r["sample_rate"], 44100)
            with _w.open(out) as w:
                self.assertEqual((w.getsampwidth(), w.getnchannels(), w.getnframes()), (2, 1, 22050))
            p.stdin.write(json.dumps({"text": "x", "voice": "ZZ", "lang": "id", "out": out}) + "\n")
            p.stdin.flush()
            self.assertFalse(json.loads(p.stdout.readline())["ok"])
            p.stdin.close(); p.wait(timeout=5)


# ─── Supertonic native: praproses teks (port SDK) & adapter engine (engine palsu, protokol NDJSON) ─────────────
class TestSupertonicText(unittest.TestCase):
    def test_preprocess(self):
        from bihaba_serve.supertonic_text import preprocess
        self.assertEqual(preprocess("Halo   dunia", "id"), "<id>Halo dunia.</id>")
        self.assertEqual(preprocess("Hello , world !", "en"), "<en>Hello, world!</en>")
        self.assertEqual(preprocess("“kutip”", "id"), '<id>"kutip"</id>')
        self.assertEqual(preprocess("Hai \U0001f600", "id"), "<id>Hai.</id>")
        self.assertEqual(preprocess("café a—b", None), "café a-b.")
        self.assertEqual(preprocess("kirim @ kantor", "en"), "<en>kirim at kantor.</en>")
        with self.assertRaises(ValueError):
            preprocess("x", "xx")

    def test_chunk(self):
        from bihaba_serve.supertonic_text import chunk_text
        self.assertEqual(chunk_text("Kalimat satu. Kalimat dua.", 15), ["Kalimat satu.", "Kalimat dua."])
        self.assertEqual(chunk_text("Dr. Budi datang. Ya.", 300), ["Dr. Budi datang. Ya."])
        self.assertEqual(chunk_text("Dr. Budi datang. Ya.", 12), ["Dr. Budi datang.", "Ya."])
        self.assertEqual(chunk_text("Satu.\n\n  Dua.", 300), ["Satu.", "Dua."])

    def test_indexer(self):
        from bihaba_serve.supertonic_text import Indexer, text_to_chunks
        with tempfile.TemporaryDirectory() as td:
            idx = [-1] * 128
            for i, ch in enumerate("<>/aidhol. "):
                idx[ord(ch)] = i + 1
            p = Path(td, "u.json"); p.write_text(json.dumps(idx))
            ix = Indexer(p)
            self.assertEqual(text_to_chunks("halo", "id", ix), [[ix.idx[ord(c)] for c in "<id>halo.</id>"]])
            with self.assertRaises(ValueError):
                ix.ids("halo!")
            with self.assertRaises(ValueError):
                text_to_chunks("  ", "id", ix)


FAKE_ST_ENGINE = r'''
import json, sys
print(json.dumps({"ready": True, "voices": ["F1", "M1"], "sample_rate": 44100, "load_ms": 5}), flush=True)
for line in sys.stdin:
    r = json.loads(line)
    if r.get("voice") not in (None, "F1", "M1"):
        print(json.dumps({"ok": False, "error": "suara tidak ada"}), flush=True); continue
    n = len(r["ids"]) * 10
    open(r["out"], "wb").write(b"\x01\x00" * n)
    print(json.dumps({"ok": True, "samples": n, "sample_rate": 44100, "dur": n / 44100, "ms": 1.0}), flush=True)
'''


class TestSupertonicMetalAdapter(unittest.TestCase):
    def _model(self, td):
        m = Path(td, "m"); (m / "onnx").mkdir(parents=True)
        idx = [-1] * 128
        for i, ch in enumerate("<>/aidhoklsmt.,! "):
            idx[ord(ch)] = i + 1
        (m / "onnx" / "unicode_indexer.json").write_text(json.dumps(idx))
        eng = Path(td, "eng.py"); eng.write_text(FAKE_ST_ENGINE)
        return m, [sys.executable, str(eng)]

    def test_protocol_chunks_silence(self):
        from bihaba_serve.tts import SupertonicMetalBackend, TtsError
        with tempfile.TemporaryDirectory() as td:
            m, cmd = self._model(td)
            be = SupertonicMetalBackend(m, cmd=cmd)
            try:
                self.assertEqual([v["id"] for v in be.voices()], ["F1", "M1"])
                pcm = be.synthesize("halo", "M1", "id", 1.0)
                self.assertEqual(len(pcm), len("<id>halo.</id>") * 10 * 2)
                pcm2 = be.synthesize("halo.\n\nkamis.", None, "id", 1.0)   # 2 potongan + jeda 0.3 s
                n = (len("<id>halo.</id>") + len("<id>kamis.</id>")) * 10 + int(0.3 * 44100)
                self.assertEqual(len(pcm2), n * 2)
                with self.assertRaises(TtsError):
                    be.synthesize("halo", "ZZ", "id", 1.0)
                with self.assertRaises(TtsError):
                    be.synthesize("halo", None, "id", 3.0)
                with self.assertRaises(TtsError):
                    be.synthesize("halo?", None, "id", 1.0)   # '?' tidak ada di indexer palsu
            finally:
                be.close()

    def test_detect_family(self):
        from bihaba_serve.tts import detect_tts_family
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "onnx").mkdir()
            for f in ("vector_estimator.onnx", "vocoder.onnx"):
                (p / "onnx" / f).write_bytes(b"")
            self.assertEqual(detect_tts_family(p), "supertonic-onnx")
            (p / "bihaba").mkdir()
            for f in ("text_encoder", "duration_predictor", "vector_estimator", "vocoder"):
                (p / "bihaba" / f"{f}.safetensors").write_bytes(b"")
            self.assertEqual(detect_tts_family(p), "supertonic-metal")
            old = os.environ.get("BIHABA_TTS_BACKEND")
            os.environ["BIHABA_TTS_BACKEND"] = "onnx"
            try:
                self.assertEqual(detect_tts_family(p), "supertonic-onnx")
            finally:
                if old is None:
                    os.environ.pop("BIHABA_TTS_BACKEND", None)
                else:
                    os.environ["BIHABA_TTS_BACKEND"] = old



# ─── align: salinan + fsync + rename atomik; interupsi aman; pembaca yang sedang memetakan tidak terganggu ─────────
def _make_st(path: Path, hdr_extra: int = 0) -> tuple[bytes, dict]:
    import struct as _s
    payload = bytes((i * 7 + 3) % 251 for i in range(4096 + 37))
    meta = {"a": {"dtype": "F32", "shape": [8], "data_offsets": [0, 32]},
            "b": {"dtype": "U8", "shape": [4101], "data_offsets": [32, 4133]},
            "__metadata__": {"format": "pt"}}
    hdr = json.dumps(meta).encode() + b" " * hdr_extra
    if (8 + len(hdr)) % 64 == 0:
        hdr += b" "
    path.write_bytes(_s.pack("<Q", len(hdr)) + hdr + payload)
    return payload, meta


def _read_st(path: Path) -> tuple[int, dict, bytes]:
    import struct as _s
    b = path.read_bytes()
    hl = _s.unpack("<Q", b[:8])[0]
    return 8 + hl, json.loads(b[8:8 + hl]), b[8 + hl:]


class TestAlign(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.d = Path(self.td.name)
        self.log = []

    def tearDown(self):
        self.td.cleanup()

    def test_aligns_and_preserves_payload(self):
        from bihaba_serve.align import align_model_dir
        fp = self.d / "model.safetensors"
        payload, meta = _make_st(fp)
        self.assertEqual(align_model_dir(self.d, verify=True, log=self.log.append), 0)
        off, meta2, payload2 = _read_st(fp)
        self.assertEqual(off % 64, 0)
        self.assertEqual(meta2, meta)
        self.assertEqual(payload2, payload)
        self.assertFalse(list(self.d.glob("*.align_tmp")))
        self.assertEqual(align_model_dir(self.d, log=self.log.append), 0)   # kedua kali: sudah selaras
        self.assertTrue(any("sudah selaras" in x for x in self.log))

    def test_check_changes_nothing(self):
        from bihaba_serve.align import align_model_dir
        fp = self.d / "m.safetensors"
        _make_st(fp)
        before = fp.read_bytes()
        self.assertEqual(align_model_dir(self.d, check=True, log=self.log.append), 1)
        self.assertEqual(fp.read_bytes(), before)

    def test_interrupt_midway_keeps_original(self):
        from bihaba_serve import align as A
        fp = self.d / "m.safetensors"
        _make_st(fp)
        before = fp.read_bytes()
        orig = A._copy

        def boom(src, dst, n, h):
            dst.write(src.read(n // 2))
            raise KeyboardInterrupt
        A._copy = boom
        try:
            with self.assertRaises(KeyboardInterrupt):
                A.align_model_dir(self.d, log=self.log.append)
        finally:
            A._copy = orig
        self.assertEqual(fp.read_bytes(), before)              # asli utuh, masih terbaca
        self.assertEqual(_read_st(fp)[1]["b"]["data_offsets"], [32, 4133])
        self.assertFalse(list(self.d.glob("*.align_tmp")))     # salinan sementara dibersihkan

    def test_stale_tmp_removed(self):
        from bihaba_serve.align import align_model_dir
        fp = self.d / "m.safetensors"
        payload, _ = _make_st(fp)
        (self.d / "m.safetensors.align_tmp").write_bytes(b"sisa")
        self.assertEqual(align_model_dir(self.d, log=self.log.append), 0)
        self.assertFalse(list(self.d.glob("*.align_tmp")))
        self.assertEqual(_read_st(fp)[2], payload)

    @unittest.skipIf(os.name == "nt", "butuh semantik inode POSIX")
    def test_reader_with_mapping_open_during_align(self):
        import mmap
        from bihaba_serve.align import align_model_dir
        fp = self.d / "m.safetensors"
        payload, _ = _make_st(fp)
        old = fp.read_bytes()
        with fp.open("rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)   # pembaca lain sudah memetakan file
            try:
                self.assertEqual(align_model_dir(self.d, log=self.log.append), 0)
                self.assertEqual(mm[:], old)                           # pemetaan lama tetap utuh (inode lama)
            finally:
                mm.close()
        self.assertEqual(_read_st(fp)[2], payload)                     # pembaca baru: file baru yang selaras

    @unittest.skipIf(os.name == "nt", "symlink")
    def test_symlink_skipped(self):
        from bihaba_serve.align import align_model_dir
        blob = self.d / "blob"
        _make_st(blob)
        before = blob.read_bytes()
        (self.d / "m.safetensors").symlink_to(blob)
        self.assertEqual(align_model_dir(self.d, log=self.log.append), 0)
        self.assertEqual(blob.read_bytes(), before)
        self.assertTrue(any("symlink" in x for x in self.log))

    def test_bad_header_refused(self):
        import struct as _s
        from bihaba_serve.align import align_model_dir
        fp = self.d / "m.safetensors"
        hdr = json.dumps({"a": {"dtype": "F32", "shape": [8], "data_offsets": [0, 9999]}}).encode()
        fp.write_bytes(_s.pack("<Q", len(hdr)) + hdr + b"x" * 32)
        before = fp.read_bytes()
        self.assertEqual(align_model_dir(self.d, log=self.log.append), 1)
        self.assertEqual(fp.read_bytes(), before)



# ─── Asisten suara & TTS streaming ─────────────────────────────────────────────────────────────────────────────
class TestSpeechSplit(unittest.TestCase):
    def test_speakable(self):
        from bihaba_serve.voice import speakable
        self.assertEqual(speakable("<think>hmm</think>**Halo** `x`"), "Halo x")
        self.assertEqual(speakable("Ya <think>belum selesai"), "Ya ")
        self.assertEqual(speakable("# Judul\n- satu\n- dua\n1. tiga"), "Judul satu dua tiga")

    def test_code_is_not_read_aloud(self):
        from bihaba_serve.voice import CODE_CUE, SentenceSplitter, speakable
        reply = ("Ini fungsinya. Berikut kodenya:\n```python\ndef hitung(x):\n    return x * 2\n```\n"
                 "Panggil dengan angka apa saja. Selesai.")
        self.assertEqual(speakable(reply), "Ini fungsinya. Berikut kodenya: Panggil dengan angka apa saja. Selesai.")
        self.assertEqual(speakable("Lihat:\n```py\nprint(1)"), "Lihat: ")          # blok belum ditutup: tidak diucapkan
        for cue in ("", CODE_CUE["id"]):
            sp, out = SentenceSplitter(code_cue=cue), []
            for i in range(0, len(reply), 3):                                    # delta kecil seperti token
                out += sp.feed(reply[i:i + 3])
            out += sp.flush()
            spoken = " ".join(out)
            self.assertNotIn("hitung", spoken)
            self.assertNotIn("return", spoken)
            self.assertTrue(spoken.startswith("Ini fungsinya."))
            self.assertTrue(spoken.endswith("Panggil dengan angka apa saja. Selesai."))
            if cue:
                self.assertIn("Berikut kodenya: " + cue, spoken)                # penanda menggantikan kode
            else:
                self.assertNotIn("layar", spoken)

    def test_splitter_streaming(self):
        from bihaba_serve.voice import SentenceSplitter
        text = "Halo, saya asisten suara. Harganya 3.5 juta rupiah. Ya. Selesai tanpa titik"
        sp, out = SentenceSplitter(), []
        for i in range(0, len(text), 3):            # delta kecil seperti token
            out += sp.feed(text[i:i + 3])
        out += sp.flush()
        self.assertEqual(out, ["Halo, saya asisten suara.", "Harganya 3.5 juta rupiah.", "Ya. Selesai tanpa titik"])
        self.assertEqual(" ".join(out), text)

    def test_splitter_first_chunk_at_comma(self):
        from bihaba_serve.voice import SentenceSplitter
        text = ("Biasanya kapal cepat dari Banda Aceh ke Sabang, berangkat pagi sekitar pukul tujuh, "
                "dan kembali siang hari. Harga 3,5 juta, tidak pasti.")
        sp, out = SentenceSplitter(), []
        for i in range(0, len(text), 3):
            out += sp.feed(text[i:i + 3])
        out += sp.flush()
        self.assertEqual(out[0], "Biasanya kapal cepat dari Banda Aceh ke Sabang,")
        self.assertEqual(out[1], "berangkat pagi sekitar pukul tujuh, dan kembali siang hari.")   # berikutnya: per kalimat
        self.assertEqual(" ".join(out), text)
        sp2 = SentenceSplitter(fast_first=False)
        self.assertEqual(sp2.feed(text)[0], "Biasanya kapal cepat dari Banda Aceh ke Sabang, berangkat pagi sekitar pukul tujuh, dan kembali siang hari.")

    def test_splitter_long_without_period(self):
        from bihaba_serve.voice import MAX_PENDING, SentenceSplitter
        sp = SentenceSplitter()
        out = sp.feed(("kata, " * 60).strip())
        self.assertTrue(out and all(len(x) <= MAX_PENDING for x in out))
        self.assertEqual(" ".join(out + sp.flush()), ("kata, " * 60).strip())


class _TtsFake:
    name, family, sample_rate = "fake-tts", "fake", 24000

    def __init__(self):
        self.said = []

    def voices(self):
        return [{"id": "v"}]

    def synthesize(self, text, voice=None, language=None, speed=1.0):
        return b"\x01\x00" * (10 * len(text))

    def stream(self, text, voice=None, language=None, speed=1.0):
        self.said.append((text, language))
        for part in text.split(" "):
            yield b"\x01\x00" * (10 * len(part))

    def close(self):
        pass


def _tts_service(backend):
    import threading as _th, time as _t
    from bihaba_serve.tts import TtsService
    svc = TtsService.__new__(TtsService)
    svc.spec, svc.backend, svc.lock, svc.last_used, svc.users = "system", backend, _th.Lock(), _t.time(), 0
    return svc


class _ScriptDaemon(_FakeDaemon):
    def __init__(self, reply, delay=0.0):
        super().__init__()
        self.reply, self.delay, self.seen, self.closed_early = reply, delay, [], False

    def stream_tokens(self, messages, **kw):
        import time as _t
        self.seen.append([dict(m) for m in messages])
        try:
            for i in range(0, len(self.reply), 4):
                if self.delay:
                    _t.sleep(self.delay)
                yield {"delta": self.reply[i:i + 4]}
            yield {"done": True, "stats": {"tokens": 9, "prompt_tokens": 3, "finish_reason": "stop"}}
        except GeneratorExit:
            self.closed_early = True
            raise


class _VoicePool(_FakePool):
    def __init__(self, reply, delay=0.0, with_asr=True):
        super().__init__()
        self.active = _ScriptDaemon(reply, delay)
        self.tts = _tts_service(_TtsFake())
        self.asr = _FakeAsr() if with_asr else None
        self.asr_catalog = {"fake-asr": None} if with_asr else {}

    def get_tts(self):
        return self.tts

    def get_asr(self):
        return self.asr


class _CaptureWs:
    def __init__(self):
        import threading as _th
        self.ev, self.bin, self.lock = [], [], _th.Lock()

    def send_json(self, o):
        with self.lock:
            self.ev.append(o)

    def send_json_bytes(self, o, data):
        with self.lock:
            self.ev.append(o); self.bin.append(data)


class TestVoiceWarm(unittest.TestCase):
    """Pemanasan prompt sistem suara: bake sekali saat sesi mulai (background), dilewati bila tidak aman/perlu."""

    def _pool(self, template="chatml"):
        from bihaba_serve.tokenizer import ResilientTokenizer
        pool = _VoicePool("Halo.")
        tok = object.__new__(ResilientTokenizer)
        tok.template, tok.jinja, tok._keep_ids = template, None, set()
        tok.encode_raw = lambda s: s.split()                      # ±1 token per kata (prompt "x" = 2 token)
        d = pool.active
        d.tok, d.enable_thinking, d.baked_toks, d.bakes = tok, False, 0, []

        def bake(text, path=None):
            d.bakes.append(text)
            n = len(tok.encode_raw(f"<|im_start|>system\n{text}<|im_end|>\n"))
            d.baked_toks = n
            return {"baked": True, "tokens": n, "ms": 1.0}
        d.bake_system_prompt = bake
        return pool, d

    def _session(self, pool, opts):
        from bihaba_serve.voice import Assistant
        a = Assistant(_CaptureWs(), None, pool.tts, pool, dict({"language": "id"}, **opts))
        import time as _t
        for _ in range(100):
            if a.turns.empty() and not a.worker.is_alive() or getattr(a, "warm_ms", None) is not None:
                break
            _t.sleep(0.01)
        a.close()
        return a

    def test_bakes_system_once_and_skips_when_present(self):
        from bihaba_serve.voice import DEFAULT_SYSTEM
        pool, d = self._pool()
        self._session(pool, {})
        self.assertEqual(d.bakes, [DEFAULT_SYSTEM])
        self._session(pool, {})                                   # snapshot masih ada → tidak di-bake ulang
        self.assertEqual(d.bakes, [DEFAULT_SYSTEM])
        self._session(pool, {"system": "Prompt sistem lain " + "yang cukup panjang untuk dipotret oleh engine " * 3})
        self.assertEqual(len(d.bakes), 2)

    def test_opt_out_llama3_and_short(self):
        pool, d = self._pool()
        self._session(pool, {"warm": False})
        self.assertEqual(d.bakes, [])
        pool, d = self._pool("llama3")
        self._session(pool, {})
        self.assertEqual(d.bakes, [])
        pool, d = self._pool()
        self._session(pool, {"system": "x"})                      # prefix < 16 token: engine tidak memotret
        self.assertEqual(d.bakes, [])


class TestAssistant(unittest.TestCase):
    REPLY = "Halo, saya asisten suara. Pelabuhan dibuka jam enam pagi! Sampai jumpa"

    @classmethod
    def setUpClass(cls):
        import socket, time
        s = socket.socket(); s.bind(("127.0.0.1", 0)); cls.port = s.getsockname()[1]; s.close()
        cls.pool = _VoicePool(cls.REPLY)
        cls._stdout = sys.stdout
        sys.stdout = io.StringIO()
        threading.Thread(target=srv.run_server, args=(cls.pool, "127.0.0.1", cls.port),
                         kwargs=dict(api_key="rahasia"), daemon=True).start()
        for _ in range(50):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{cls.port}/health", timeout=1)
                break
            except Exception:
                time.sleep(0.05)
        sys.stdout = cls._stdout

    def _ws(self, path):
        import socket, base64, os as _os
        sock = socket.create_connection(("127.0.0.1", self.port), timeout=20)
        k = base64.b64encode(_os.urandom(16)).decode()
        sock.sendall((f"GET {path}?key=rahasia HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                      f"Sec-WebSocket-Key: {k}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        resp = b""
        while b"\r\n\r\n" not in resp:
            resp += sock.recv(4096)
        self.assertIn("101", resp.decode("latin-1").splitlines()[0])
        return sock

    def _collect(self, sock):
        ev, audio = [], []
        while True:
            op, data = _ws_read(sock)
            if op == 8:
                return ev, audio
            if op == 2:
                audio.append(data)
            else:
                ev.append(json.loads(data))

    def test_voice_turn_from_microphone(self):
        import array, math
        self.pool.tts.backend.said.clear()
        sock = self._ws("/v1/audio/assistant")
        sock.sendall(_ws_frame(1, json.dumps({"type": "start", "language": "id", "voice": "F1"}).encode()))
        sr = 16000
        pcm = array.array("h", [0] * (sr // 2))
        pcm.extend(int(6000 * math.sin(2 * math.pi * 300 * i / sr)) for i in range(int(1.2 * sr)))
        pcm.extend([0] * sr)
        raw = pcm.tobytes()
        for i in range(0, len(raw), 6400):
            sock.sendall(_ws_frame(2, raw[i:i + 6400]))
        sock.sendall(_ws_frame(1, json.dumps({"type": "stop"}).encode()))
        ev, audio = self._collect(sock)
        sock.close()
        types = [e["type"] for e in ev]
        self.assertEqual(types[0], "ready")
        self.assertIn("final", types)
        start = next(e for e in ev if e["type"] == "reply.start")
        self.assertEqual(start["user"], "seg1")
        heads = [e for e in ev if e["type"] == "audio"]
        self.assertEqual([h["text"] for h in heads if h["seq"] == 0], ["Halo, saya asisten suara."])
        self.assertEqual(len(heads), len(audio))
        self.assertEqual([h["bytes"] for h in heads], [len(a) for a in audio])   # header & PCM berdempetan
        said = [t for t, _ in self.pool.tts.backend.said]
        self.assertEqual(said, ["Halo, saya asisten suara.", "Pelabuhan dibuka jam enam pagi!", "Sampai jumpa"])
        self.assertTrue(all(lang == "id" for _, lang in self.pool.tts.backend.said))
        done = next(e for e in ev if e["type"] == "reply.done")
        self.assertEqual(done["text"], self.REPLY)
        self.assertIsNotNone(done["stats"]["first_audio_ms"])
        self.assertEqual(types[-1], "end")
        self.assertEqual(self.pool.tts.users, 0)

    def test_text_turns_keep_history(self):
        sock = self._ws("/v1/audio/assistant")
        sock.sendall(_ws_frame(1, json.dumps({"type": "start", "system": "Sistem uji."}).encode()))
        sock.sendall(_ws_frame(1, json.dumps({"type": "text", "text": "pertama"}).encode()))
        while True:                       # giliran kedua baru dikirim setelah giliran pertama selesai (bukan barge-in)
            op, data = _ws_read(sock)
            if op == 1 and json.loads(data)["type"] == "reply.done":
                break
        sock.sendall(_ws_frame(1, json.dumps({"type": "text", "text": "kedua"}).encode()))
        sock.sendall(_ws_frame(1, json.dumps({"type": "stop"}).encode()))
        ev, _ = self._collect(sock)
        sock.close()
        seen = self.pool.active.seen[-1]
        self.assertEqual(seen[0], {"role": "system", "content": "Sistem uji."})
        self.assertIn({"role": "user", "content": "pertama"}, seen)
        self.assertIn({"role": "assistant", "content": self.REPLY}, seen)
        self.assertEqual(seen[-1], {"role": "user", "content": "kedua"})
        self.assertEqual(sum(e["type"] == "reply.done" for e in ev), 1)

    def test_barge_in_cancels_reply(self):
        import time as _t
        from bihaba_serve.voice import Assistant
        pool = _VoicePool("Kalimat pertama yang cukup panjang. " * 20, delay=0.02, with_asr=False)
        ws = _CaptureWs()
        a = Assistant(ws, None, pool.tts, pool, {"language": "id"})
        a.on_final("tolong ceritakan", "Indonesian")
        for _ in range(300):
            if ws.bin:
                break
            _t.sleep(0.01)
        a.on_speech()                       # pengguna mulai bicara
        for _ in range(300):
            if any(e["type"] in ("reply.cancelled", "reply.done") for e in ws.ev):
                break
            _t.sleep(0.01)
        a.close()
        types = [e["type"] for e in ws.ev]
        self.assertIn("reply.cancelled", types)
        self.assertNotIn("reply.done", types)
        self.assertTrue(pool.active.closed_early)    # generasi LLM dihentikan, bukan ditunggu sampai habis
        self.assertLess(sum(t == "reply.delta" for t in types), len("Kalimat pertama yang cukup panjang. " * 20) // 4)

    def test_voice_turn_queues_with_priority_and_barge_in_cancels(self):
        import time as _t
        from bihaba_serve.voice import Assistant
        pool = _VoicePool("Baik, jawabannya siap.", with_asr=False)
        got, rel = threading.Event(), threading.Event()

        def chat_holder():                 # request chat lain sedang memakai engine
            with pool.gate.slot(client="ip:1"):
                got.set(); rel.wait(10)
        threading.Thread(target=chat_holder, daemon=True).start()
        self.assertTrue(got.wait(5))
        ws = _CaptureWs()
        a = Assistant(ws, None, pool.tts, pool, {"language": "id"})
        n0 = len(pool.active.seen)
        a.on_final("halo", "Indonesian")
        for _ in range(300):
            if any(e["type"] == "reply.queued" for e in ws.ev):
                break
            _t.sleep(0.01)
        q = next(e for e in ws.ev if e["type"] == "reply.queued")
        self.assertEqual(q["position"], 1)
        a.on_speech()                      # barge-in selagi antre → tiket dibatalkan
        for _ in range(300):
            if any(e["type"] in ("reply.cancelled", "reply.done", "error") for e in ws.ev):
                break
            _t.sleep(0.01)
        self.assertIn("reply.cancelled", [e["type"] for e in ws.ev])
        self.assertEqual(len(pool.active.seen), n0)          # engine tidak dipakai untuk giliran batal
        self.assertEqual(pool.gate.queued, 0)

        # giliran suara berikutnya mendahului chat yang sudah antre lebih dulu
        order = []

        def chat_waiter():
            with pool.gate.slot(client="ip:2"):
                order.append(len(pool.active.seen))      # berapa giliran suara sudah memakai engine saat chat masuk
        tc = threading.Thread(target=chat_waiter, daemon=True); tc.start()
        for _ in range(300):
            if pool.gate.queued == 1:
                break
            _t.sleep(0.01)
        a.on_final("halo lagi", "Indonesian")
        for _ in range(300):
            if pool.gate.queued == 2:
                break
            _t.sleep(0.01)
        rel.set()
        for _ in range(300):
            if any(e["type"] == "reply.done" for e in ws.ev):
                break
            _t.sleep(0.01)
        tc.join(5)
        a.close()
        done = next(e for e in ws.ev if e["type"] == "reply.done")
        self.assertGreater(done["stats"]["queue_ms"], 0)
        self.assertEqual(order, [n0 + 1])                     # suara sudah dilayani sebelum chat yang antre duluan

    def test_speech_stream_sse_and_raw(self):
        import base64
        body = {"input": "satu dua tiga", "stream_format": "sse"}
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/audio/speech", data=json.dumps(body).encode(),
                                   headers={"Authorization": "Bearer rahasia", "Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=10) as resp:
            self.assertEqual(resp.headers["Content-Type"], "text/event-stream")
            evs = [json.loads(line[6:]) for line in resp.read().decode().splitlines() if line.startswith("data: ")]
        deltas = [base64.b64decode(e["audio"]) for e in evs if e["type"] == "speech.audio.delta"]
        self.assertEqual([len(d) for d in deltas], [80, 60, 80])
        self.assertEqual(evs[-1]["type"], "speech.audio.done")
        body = {"input": "satu dua tiga", "stream": True, "response_format": "wav"}
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/audio/speech", data=json.dumps(body).encode(),
                                   headers={"Authorization": "Bearer rahasia", "Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=10) as resp:
            data = resp.read()
            self.assertEqual(resp.headers["X-Bihaba-Sample-Rate"], "24000")
        self.assertEqual(data[:4], b"RIFF")
        self.assertEqual(len(data), 44 + 220)
        body = {"input": "", "stream": True}
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/audio/speech", data=json.dumps(body).encode(),
                                   headers={"Authorization": "Bearer rahasia", "Content-Type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(r, timeout=10)
        self.assertEqual(cm.exception.code, 400)



# ─── STT live: kesepakatan lokal (awalan paksa) ────────────────────────────────────────────────────────────────
class _PrefixAsr:
    class info:
        name = "fake-asr"
    WORDS = "satu dua tiga empat lima enam tujuh delapan sembilan sepuluh".split()

    def __init__(self):
        self.calls = []

    def transcribe_wav16k(self, wav, language=None, context=None, max_tokens=None, prefix=None):
        import wave as _w
        with _w.open(str(wav), "rb") as w:
            dur = w.getnframes() / 16000.0
        n = max(1, int(dur * 2))
        text = " ".join(self.WORDS[:n])
        if prefix:
            assert text.startswith(prefix), (prefix, text)
        self.calls.append((n, prefix, language))
        return {"text": text, "language": "Indonesian", "duration": dur, "stats": {}}


class TestLiveAgreement(unittest.TestCase):
    def test_agreed_words(self):
        from bihaba_serve.live import agreed_words
        self.assertEqual(agreed_words([], "a b".split()), 0)
        self.assertEqual(agreed_words("a b".split(), "a b c".split()), 2)
        self.assertEqual(agreed_words("a b c".split(), "a b c".split()), 2)    # kata terakhir tidak disepakati
        self.assertEqual(agreed_words("a x c".split(), "a b c d".split()), 1)
        self.assertEqual(agreed_words("a b".split(), ["a"]), 0)

    def _run(self, final_mode):
        import array
        from bihaba_serve.live import LiveSession
        ws, asr = _CaptureWs(), _PrefixAsr()
        sess = LiveSession(ws, asr, {"strategy": "stream", "language": "id", "final": final_mode})
        sess.seg_id, sess.speech_start = 0, 0
        for secs in (1.0, 1.5, 2.0, 2.5):
            sess.jobs.put(("partial", 0, array.array("h", [0] * int(secs * 16000)), 0.0, 0.0))
        sess.jobs.put(("final", 0, array.array("h", [0] * 48000), 0.0, 3.0))
        sess.jobs.put(None)
        sess.worker.join(timeout=10)
        return ws, asr

    def test_partials_force_agreed_prefix(self):
        ws, asr = self._run("exact")
        prefixes = [p for _, p, _ in asr.calls]
        self.assertEqual(prefixes, [None, None, "satu dua", "satu dua tiga", None])   # final exact: decode penuh
        parts = [e for e in ws.ev if e["type"] == "partial"]
        self.assertEqual([p["stable"] for p in parts], ["", "satu dua", "satu dua tiga", "satu dua tiga empat"])
        for p in parts:                     # teks stabil selalu awal teks partial
            self.assertTrue(p["text"].startswith(p["stable"]))
        fin = next(e for e in ws.ev if e["type"] == "final")
        self.assertEqual(fin["text"], "satu dua tiga empat lima enam")
        self.assertEqual(fin["forced"], 0)

    def test_final_fast_uses_prefix(self):
        ws, asr = self._run("fast")
        self.assertEqual(asr.calls[-1][1], "satu dua tiga empat")
        fin = next(e for e in ws.ev if e["type"] == "final")
        self.assertEqual(fin["text"], "satu dua tiga empat lima enam")
        self.assertEqual(fin["forced"], len("satu dua tiga empat"))

    def test_agree_false_disables_prefix(self):
        import array
        from bihaba_serve.live import LiveSession
        ws, asr = _CaptureWs(), _PrefixAsr()
        sess = LiveSession(ws, asr, {"strategy": "stream", "language": "id", "agree": False, "final": "fast"})
        sess.seg_id, sess.speech_start = 0, 0
        for secs in (1.0, 1.5, 2.0, 2.5):
            sess.jobs.put(("partial", 0, array.array("h", [0] * int(secs * 16000)), 0.0, 0.0))
        sess.jobs.put(("final", 0, array.array("h", [0] * 48000), 0.0, 3.0))
        sess.jobs.put(None)
        sess.worker.join(timeout=10)
        self.assertTrue(all(p is None for _, p, _ in asr.calls))

    def test_new_segment_resets_agreement(self):
        import array
        from bihaba_serve.live import LiveSession
        ws, asr = _CaptureWs(), _PrefixAsr()
        sess = LiveSession(ws, asr, {"strategy": "stream", "language": "id"})
        sess.seg_id, sess.speech_start = 0, 0
        for secs in (1.0, 1.5, 2.0):
            sess.jobs.put(("partial", 0, array.array("h", [0] * int(secs * 16000)), 0.0, 0.0))
        import time as _t
        for _ in range(200):
            if len(asr.calls) == 3:
                break
            _t.sleep(0.01)
        sess.seg_id = 1                       # segmen baru dimulai
        sess.jobs.put(("partial", 1, array.array("h", [0] * 32000), 0.0, 0.0))
        sess.jobs.put(None)
        sess.worker.join(timeout=10)
        self.assertIsNone(asr.calls[-1][1])   # awalan segmen lama tidak terbawa



class TestMetrics(unittest.TestCase):
    def test_percentiles_and_counters(self):
        from bihaba_serve.metrics import Metrics, _pct
        self.assertEqual(_pct([5, 1, 3, 2, 4], 0.5), 3)
        self.assertEqual(_pct(list(range(1, 101)), 0.95), 95)
        self.assertIsNone(_pct([], 0.5))
        m = Metrics()
        for i in range(10):
            tok = m.begin("POST", "/v1/x")
            m.end(tok, 200 if i < 9 else 500, model="a", tokens_in=3, tokens_out=5, ttft_ms=10.0 * i, tps=50.0)
        tok = m.begin("POST", "/v1/y")
        self.assertEqual(m.summary()["active"], 1)
        m.end(tok, 204)
        s = m.summary(n_recent=5)
        self.assertEqual((s["requests_total"], s["errors_total"], s["active"]), (11, 1, 0))
        self.assertEqual((s["tokens_in_total"], s["tokens_out_total"]), (30, 50))
        self.assertEqual(s["endpoints"]["/v1/x"]["count"], 10)
        self.assertEqual(s["endpoints"]["/v1/x"]["errors"], 1)
        self.assertEqual(s["endpoints"]["/v1/x"]["tps_avg"], 50.0)
        self.assertEqual(len(s["recent"]), 5)
        self.assertEqual(s["recent"][0]["path"], "/v1/y")          # terbaru dulu
        self.assertEqual(s["rpm_1m"], 11)



class TestInkling(unittest.TestCase):
    """Inkling 2 di server: kanal jawaban → konvensi server, gambar tetap bagian pesan untuk template model."""

    class Tok:
        ids = {"<|message_model|>": 200001, "<|content_thinking|>": 200008, "<|end_message|>": 200010,
               "<|content_text|>": 200004, "<|content_model_end_sampling|>": 200006, "<|message_user|>": 200000,
               "<|content_invoke_tool_json|>": 200049}

        def token_id(self, t):
            return self.ids.get(t)

    def _run(self, show, seq):
        from bihaba_serve.daemon import InklingChannels
        ch = InklingChannels(self.Tok(), show)
        out = []
        for t in seq:
            pre, keep = ch.feed(t)
            out.append(pre)
            if keep:
                out.append(f"[{t}]")
        return "".join(out)

    def test_channels(self):
        seq = [200001, 200008, 11, 12, 200010, 200001, 200004, 21, 22, 200010, 200006]
        self.assertEqual(self._run(False, seq), "[21][22]")                       # pemikiran dibuang
        self.assertEqual(self._run(True, seq), "<think>\n[11][12]\n</think>\n\n[21][22]")
        self.assertEqual(self._run(False, [200001, 7, 200004, 21]), "[21]")       # nama model setelah header dibuang

    def test_tool_call_channel(self):
        # teks, lalu tool call: header + nama dibuang, kanal JSON → <tool_call>…</tool_call> (dipakai ToolStream server)
        seq = [200001, 200004, 21, 200010, 200001, 7, 200049, 31, 32, 200010, 200006]
        self.assertEqual(self._run(False, seq), "[21]<tool_call>\n[31][32]\n</tool_call>")

    def test_tool_call_args_alias(self):
        from bihaba_serve.tools import parse_tool_calls, ToolStream
        tools = [{"type": "function", "function": {"name": "cuaca", "parameters": {}}}]
        txt = 'Sebentar.<tool_call>\n{"name":"cuaca","args":{"kota":"Jakarta"}}\n</tool_call>'
        content, calls, errs = parse_tool_calls(txt, tools)
        self.assertEqual(errs, [])
        self.assertEqual(content, "Sebentar.")
        self.assertEqual(calls[0]["function"]["name"], "cuaca")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"kota": "Jakarta"})
        ts = ToolStream(tools)
        out = ts.feed(txt) + ts.finish()
        self.assertEqual([o.get("content") for o in out if "content" in o], ["Sebentar."])
        self.assertEqual(json.loads(out[-1]["tool_call"]["function"]["arguments"]), {"kota": "Jakarta"})
        # "arguments" tetap diutamakan (model Hermes/Qwen tidak berubah); tanpa keduanya tetap ditolak
        _, calls, _ = parse_tool_calls('<tool_call>{"name":"cuaca","arguments":{"a":1},"args":{"b":2}}</tool_call>', tools)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"a": 1})
        _, calls, errs = parse_tool_calls('<tool_call>{"name":"cuaca"}</tool_call>', tools)
        self.assertEqual(calls, [])
        self.assertTrue(errs)

    def test_jinja_messages_keep_images(self):
        from bihaba_serve.templates import jinja_messages
        m = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:x"}},
                                          {"type": "text", "text": "apa ini?"}]},
             {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]
        k = jinja_messages(m, keep_images=True)
        self.assertEqual(k[0]["content"], [{"type": "image"}, {"type": "text", "text": "apa ini?"}])
        self.assertEqual(k[1]["content"], "a\nb")                                 # tanpa gambar: diratakan seperti biasa
        self.assertEqual(jinja_messages(m)[0]["content"], "apa ini?")            # perilaku lama tidak berubah

    def test_generation_tag(self):
        from bihaba_serve.templates import JinjaChatTemplate
        t = JinjaChatTemplate("{%- for m in messages -%}{%- if m.role == 'assistant' -%}{%- generation -%}"
                              "[{{ m.content }}]{%- endgeneration -%}{%- else -%}<{{ m.content }}>{%- endif -%}{%- endfor -%}")
        self.assertEqual(t.render([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]), "<a>[b]")

    def test_detector(self):
        import json as _json, tempfile
        from bihaba_serve.detector import detect_model
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "config.json").write_text(_json.dumps({"model_type": "inkling2_loop", "vision_config": {},
                                                        "text_config": {"num_hidden_layers": 24, "hidden_size": 2304}}))
            (p / "model.safetensors.index.json").write_text(_json.dumps({"weight_map": {
                "vision_tower.pre_layernorm.weight": "a", "language_model.lm_head.weight": "a"}}))
            info = detect_model(p)
            self.assertEqual((info.engine, info.template, info.vision, info.num_layers), ("inkling", "jinja", True, 24))

if __name__ == "__main__":
    unittest.main()
