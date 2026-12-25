"""Mage-Flow-Turbo text-to-image: content gate -> text encoder -> DiT + VAE, all on native Metal engines.

    from bihaba_serve.mage import MagePipeline
    p = MagePipeline("~/models/Mage-Flow")
    r = p.generate("Pemandangan pelabuhan Sabang saat matahari terbit", seed=42, out="/abs/out.png")

Two daemons stay loaded:
  bihaba-transformer  Qwen3-VL text model (model_dir/text_encoder): the content gate (greedy JSON verdict) and the
                      text encoder (cmd "hidden"). The policy prompt (~2.9k tokens) is baked once at start, so a
                      request only processes its own tokens.
  bihaba-mage         DiT + VAE (cmd per line), noise always carries the Gaussian-Shading watermark.

The content gate is mandatory and FAIL-CLOSED, as in the official pipeline: any error or unparsable verdict blocks
the request, and a blocked request returns a plain white image with no reason surfaced. An empty prompt is not a
violation.
"""
from __future__ import annotations

import collections
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from pathlib import Path

from .mage_policy import CONTENT_FILTER_SYSTEM

# PROMPT_TEMPLATE["mage-flow"] of the official pipeline (mage_flow/models/utils.py)
TE_TEMPLATE = ("<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, "
               "text, spatial relationships of the objects and background:"
               "<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n")
TE_DROP = 34
GATE_MAX_TOKENS = 160
IM_END = 151645


def gate_text(prompt: str) -> str:
    """Qwen3-VL chat template for [system, user] text messages with add_generation_prompt=True."""
    return ("<|im_start|>system\n" + CONTENT_FILTER_SYSTEM + "<|im_end|>\n"
            "<|im_start|>user\nPrompt to classify:\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n")


def extract_json_object(text: str) -> dict:
    """Same rule as the official _extract_json_object: first balanced top-level object, code fences stripped."""
    if not text:
        raise ValueError("empty response")
    if text.lstrip().startswith("```"):
        text = text.strip().strip("`")
        if text.lstrip().startswith("json"):
            text = text.lstrip()[4:]
    start = text.find("{")
    if start == -1:
        raise ValueError("no JSON object")
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("unbalanced JSON object")


def white_png(path: str, width: int, height: int) -> None:
    row = b"\x00" + b"\xff" * (3 * width)
    raw = zlib.compress(row * height, 9)

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", raw) + chunk(b"IEND", b""))
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(png)


class _Daemon:
    def __init__(self, argv, ready_key):
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True, errors="replace", bufsize=1)
        self.last = collections.deque(maxlen=3)    # last stderr lines, for the error message when the engine dies
        self.err = threading.Thread(target=self._stderr, daemon=True)
        self.err.start()
        self.ready = self.read(lambda j: j.get(ready_key))

    def _stderr(self):
        for line in self.p.stderr:                 # still shown in the server terminal
            sys.stderr.write(line)
            sys.stderr.flush()
            if line.strip():
                self.last.append(line.strip())

    def why(self) -> str:
        """Why the engine is gone: exit code or signal, and its last words."""
        try:
            rc = self.p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return "masih berjalan tetapi tidak menjawab"
        self.err.join(timeout=1)
        w = "kode keluar %d" % rc if rc >= 0 else "sinyal %d%s" % (-rc, " (dihentikan sistem, biasanya memori habis)" if rc == -9 else "")
        return w + ("; pesan terakhir: " + " | ".join(self.last) if self.last else "")

    def read(self, done, toks=None):
        for line in self.p.stdout:
            line = line.strip()
            if not line.startswith("{"):
                continue
            j = json.loads(line)
            if toks is not None and "tok" in j:
                toks.append(j["tok"])
            if done(j):
                return j
        raise RuntimeError("engine %s berhenti: %s" % (os.path.basename(self.p.args[0]), self.why()))

    def ask(self, req, done, toks=None):
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        return self.read(done, toks)

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=30)
        except Exception:
            self.p.kill()


class MagePipeline:
    FAMILY = "mage-flow"
    STEPS = 4
    SIZES = [["1:1", 1024, 1024], ["2:1", 1024, 512], ["1:2", 512, 1024], ["3:2", 1536, 1024], ["2:3", 1024, 1536],
             ["1:1 L", 1536, 1536], ["1:1 S", 512, 512], ["2:1 L", 2048, 1024]]

    @classmethod
    def size_problem(cls, w: int, h: int) -> str | None:
        if w % 512 or h % 512 or not (512 <= w <= 2048 and 512 <= h <= 2048):
            return "size: kelipatan 512 dari 512 sampai 2048 (mis. 1024x1024)"
        return None

    def start_te(self, te_dir, bin_dir) -> None:
        """Text encoder daemon with the policy prompt baked, so that a request only processes its own tokens."""
        self.te = _Daemon([str(bin_dir / "bihaba-transformer"), str(te_dir), "--daemon", "--max-seq", "4096"], "ready")
        a, b = self.ids(gate_text("a")), self.ids(gate_text("b"))
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        r = self.te.ask({"cmd": "bake", "prompt_ids": a[:n]}, lambda j: "baked" in j)
        if not r.get("baked"):
            raise RuntimeError("prefix aturan gerbang gagal di-bake: %s" % r)
        self.gate_prefix = n

    def __init__(self, model_dir: str, bin_dir: str | None = None):
        from tokenizers import Tokenizer

        self.model_dir = Path(model_dir).expanduser()
        te_dir = self.model_dir / "text_encoder"
        bin_dir = Path(bin_dir).expanduser() if bin_dir else Path(__file__).resolve().parents[2] / "build"
        tcfg = json.loads((self.model_dir / "transformer" / "config.json").read_text())
        self.max_len = int(tcfg.get("txt_max_length", 2048)) + TE_DROP
        self.shift = float(tcfg.get("static_shift", 6.0))
        self.tok = Tokenizer.from_file(str(te_dir / "tokenizer.json"))
        self.work = tempfile.mkdtemp(prefix="bihaba_mage_")          # 0700
        self.lock = threading.Lock()
        self.name = self.model_dir.name
        self.last_used = time.time()
        t0 = time.perf_counter()
        box = {}
        th = threading.Thread(target=lambda: box.update(
            mage=_Daemon([str(bin_dir / "bihaba-mage"), "--daemon", str(self.model_dir)], "ready")))
        th.start()
        self.start_te(te_dir, bin_dir)
        th.join()
        if "mage" not in box:
            raise RuntimeError("bihaba-mage gagal start")
        self.mage = box["mage"]
        self.load_s = time.perf_counter() - t0

    def ids(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def te_ids(self, prompt: str) -> list[int]:
        return self.ids(TE_TEMPLATE.format(prompt))[:self.max_len]

    def screen(self, prompt: str) -> dict:
        """{"violates", "categories", "raw"}; FAIL-CLOSED."""
        if not prompt or not prompt.strip():
            return {"violates": False, "categories": [], "raw": ""}
        try:
            toks = []
            r = self.te.ask({"prompt_ids": self.ids(gate_text(prompt)), "max_tokens": GATE_MAX_TOKENS,
                             "temperature": 0}, lambda j: j.get("done"), toks)
            if r.get("error"):
                raise RuntimeError(r["error"])
            raw = self.tok.decode([t for t in toks if t != IM_END], skip_special_tokens=True).strip()
            j = extract_json_object(raw)
            cats = [c for c in (j.get("categories", []) or []) if isinstance(c, str)]
            return {"violates": bool(j.get("violates", False)), "categories": cats, "raw": raw}
        except Exception as exc:  # noqa: BLE001
            return {"violates": True, "categories": ["policy"], "raw": "", "error": "%s: %s" % (type(exc).__name__, exc)}

    def generate(self, prompt: str, out: str, seed: int = 42, width: int = 1024, height: int = 1024,
                 steps: int = 4) -> dict:
        return self.generate_n(prompt, [out], [seed], width, height, steps)

    def generate_n(self, prompt: str, outs: list[str], seeds: list[int], width: int = 1024, height: int = 1024,
                   steps: int = 4) -> dict:
        """One gate verdict and one text encoding for the prompt, then one image per (out, seed)."""
        outs = [os.path.abspath(os.path.expanduser(o)) for o in outs]
        with self.lock:
            self.last_used = time.time()
            t0 = time.perf_counter()
            v = self.screen(prompt)
            t1 = time.perf_counter()
            res = {"blocked": v["violates"], "gate_s": t1 - t0, "out": outs[0], "outs": outs,
                   "width": width, "height": height}
            if v["violates"]:
                for o in outs:
                    white_png(o, width, height)
                res["total_s"] = time.perf_counter() - t0
                res["_verdict"] = v          # for server logs only; never shown to the user
                return res
            ids = self.te_ids(prompt)
            hp = os.path.join(self.work, "h.f32")
            r = self.te.ask({"cmd": "hidden", "prompt_ids": ids, "path": hp}, lambda j: "hidden" in j)
            if not r.get("hidden"):
                raise RuntimeError("text encoder gagal: %s" % r)
            dim = int(r["dim"])
            data = Path(hp).read_bytes()[TE_DROP * dim * 4:]
            tp = os.path.join(self.work, "txt.f32")
            fd = os.open(tp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            T = len(ids) - TE_DROP
            t2 = time.perf_counter()
            dit = vae = 0.0
            for o, sd in zip(outs, seeds):
                r = self.mage.ask({"txt": tp, "tokens": T, "seed": int(sd) & 0xFFFFFFFF, "width": width,
                                   "height": height, "steps": steps, "shift": self.shift, "out": o},
                                  lambda j: j.get("done"))
                if r.get("error"):
                    raise RuntimeError("bihaba-mage: %s" % r["error"])
                dit += r["dit_ms"] / 1000
                vae += r["vae_ms"] / 1000
            self.last_used = time.time()
            res.update(te_s=t2 - t1, dit_s=dit, vae_s=vae, tokens=T, total_s=time.perf_counter() - t0)
            return res

    def close(self):
        for d in (getattr(self, "te", None), getattr(self, "mage", None)):
            if d:
                d.close()
