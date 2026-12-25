"""Krea 2 Turbo text-to-image: content gate -> text encoder -> DiT + VAE, all on native Metal engines.

Same shape as MagePipeline (mage.py), with two differences:
- the DiT needs about 26 GB, so the gate engine (Krea's own Qwen3-VL-4B on Metal) is closed before drawing and started
  again for the next prompt. A blocked prompt never loads the DiT;
- the prompt is encoded in fp32 inside bihaba-mage (engines/mage/te32.h), because the sampler amplifies the 0.3% rounding
  error of the fp16 Metal text encoder to 33 dB (threshold 40).

The gate is mandatory and FAIL-CLOSED. The Krea 2 Community License requires content filtering from whoever deploys the
model; the policy text is Mage-Flow's (mage_policy.py), asked to Krea's own Qwen3-VL-4B text encoder. Stricter than
mage.py in one point: a verdict without a boolean "violates" blocks.

Krea 2 is licensed under the Krea 2 Community License Agreement: https://krea.ai/krea-2-licensing
"""
from __future__ import annotations

import contextlib
import os
import tempfile
import threading
import time
from pathlib import Path

from .mage import TE_DROP, MagePipeline, _Daemon, extract_json_object, white_png

# krea-2 (encoder.py): text-encoder template and prompt limit. Prefix + prompt and suffix are tokenized
# separately, as the official code does.
PREFIX = ("<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
          "spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
MAX_IDS = 512 + TE_DROP - 5
WEIGHTS = "transformer_mixed_4_8.safetensors"


def is_krea(model_dir) -> bool:
    return (Path(model_dir).expanduser() / WEIGHTS).is_file()


class KreaPipeline(MagePipeline):
    FAMILY = "krea2"
    STEPS = 8
    SIZES = [["1:1", 1024, 1024], ["3:2", 1216, 832], ["2:3", 832, 1216], ["16:9", 1344, 768], ["9:16", 768, 1344],
             ["4:3", 1152, 896], ["3:4", 896, 1152], ["1:1 S", 512, 512]]
    LICENSE = "Krea 2 is licensed under the Krea 2 Community License Agreement. https://krea.ai/krea-2-licensing"
    MEM_BYTES = 26 * 2 ** 30                       # fp16 DiT 22.7 GiB + working buffers + VAE
    GATE_BYTES = 8 * 2 ** 30                       # gate engine while it runs (estimate): weights, KV, buffers
    mem_room: int | None = None                    # memory budget minus the chat model, set by the server; None = no limit
    hush = None                                    # context manager from the server: the chat engine rests inside it

    def __init__(self, model_dir: str, bin_dir: str | None = None):
        from tokenizers import Tokenizer

        self.model_dir = Path(model_dir).expanduser()
        self.bin_dir = Path(bin_dir).expanduser() if bin_dir else Path(__file__).resolve().parents[2] / "build"
        self.te_dir = self.model_dir / "text_encoder"
        for need in (self.model_dir / WEIGHTS, self.te_dir, self.model_dir / "vae" / "diffusion_pytorch_model.safetensors"):
            if not need.exists():
                raise RuntimeError(f"model Krea 2 tidak lengkap: {need.name} tidak ada")
        tj = next((p for p in (self.model_dir / "tokenizer" / "tokenizer.json", self.te_dir / "tokenizer.json") if p.exists()), None)
        if tj is None:
            raise RuntimeError("model Krea 2 tidak lengkap: tokenizer.json tidak ada")
        self.tok = Tokenizer.from_file(str(tj))
        self.work = tempfile.mkdtemp(prefix="bihaba_krea_")          # 0700
        self.lock = threading.Lock()
        self.name = self.model_dir.name
        self.last_used = time.time()
        self.te = self.mage = self.progress = None
        self.load_s = 0.0                          # engines start with the first request

    @classmethod
    def size_problem(cls, w: int, h: int) -> str | None:
        if w % 64 or h % 64 or not (512 <= w <= 2048 and 512 <= h <= 2048) or w * h > 1024 * 1024:
            return "size: kelipatan 64, sisi 512 sampai 2048, luas paling besar 1024x1024 (mis. 1344x768)"
        return None

    def te_ids(self, prompt: str) -> list[int]:
        return self.ids(PREFIX + prompt)[:MAX_IDS] + self.ids(SUFFIX)

    def screen(self, prompt: str) -> dict:
        v = super().screen(prompt)
        if v["raw"] and not v["violates"]:
            try:
                sure = extract_json_object(v["raw"]).get("violates") is False
            except ValueError:
                sure = False
            if not sure:
                v = {"violates": True, "categories": ["policy"], "raw": v["raw"], "error": "vonis tanpa violates: false"}
        elif prompt and prompt.strip() and not v["raw"]:
            v["violates"] = True
        return v

    def _stop(self, name: str) -> None:
        d = getattr(self, name, None)
        setattr(self, name, None)
        if d:
            d.close()

    def _alive(self, name: str) -> bool:
        d = getattr(self, name, None)
        if d is not None and d.p.poll() is not None:
            setattr(self, name, None)
            d = None
        return d is not None

    def generate(self, prompt, out, seed=42, width=1024, height=1024, steps=8):
        return self.generate_n(prompt, [out], [seed], width, height, steps)

    def _tight(self) -> bool:
        """The chat model, the DiT and the gate do not fit together."""
        return self.mem_room is not None and self.mem_room < self.MEM_BYTES + self.GATE_BYTES

    def generate_n(self, prompt: str, outs: list[str], seeds: list[int], width: int = 1024, height: int = 1024,
                   steps: int = 8) -> dict:
        outs = [os.path.abspath(os.path.expanduser(o)) for o in outs]
        bad = self.size_problem(width, height)
        if bad:
            raise ValueError(bad)
        with self.lock, (self.hush() if self.hush and self._tight() else contextlib.nullcontext()):
            try:
                self.last_used = time.time()
                t0 = time.perf_counter()
                self.progress = {"phase": "gate"}
                if not self._alive("te"):
                    if self._alive("mage") and self._tight():
                        self._stop("mage")       # chat + DiT + gate do not fit: the DiT is loaded again after the verdict
                    try:
                        self.start_te(self.te_dir, self.bin_dir)
                    except RuntimeError:
                        if not self._alive("mage"):
                            raise
                        self._stop("te")         # once more with the DiT's memory free
                        self._stop("mage")
                        self.start_te(self.te_dir, self.bin_dir)
                t1 = time.perf_counter()
                v = self.screen(prompt)
                t2 = time.perf_counter()
                res = {"blocked": v["violates"], "gate_s": t2 - t1, "out": outs[0], "outs": outs,
                       "width": width, "height": height}
                if v["violates"]:
                    for o in outs:
                        white_png(o, width, height)
                    res.update(load_s=t1 - t0, total_s=time.perf_counter() - t0)
                    res["_verdict"] = v          # for server logs only; never shown to the user
                    return res
                ids = self.te_ids(prompt)
                self._stop("te")                 # memory for the DiT
                if not self._alive("mage"):
                    self.progress = {"phase": "load"}
                    self.mage = _Daemon([str(self.bin_dir / "bihaba-mage"), "--daemon", str(self.model_dir)], "ready")
                t4 = time.perf_counter()
                te = dit = vae = 0.0
                for i, (o, sd) in enumerate(zip(outs, seeds)):
                    base = {"phase": "draw", "of": steps, "image": i + 1, "n": len(outs)}
                    self.progress = dict(base, step=0)

                    def seen(j, base=base):
                        if "step" in j:
                            self.progress = dict(base, step=int(j["step"]))
                            self.last_used = time.time()
                        return j.get("done")
                    r = self.mage.ask({"ids": ids, "seed": int(sd) & 0xFFFFFFFF, "width": width,
                                       "height": height, "steps": steps, "out": o}, seen)
                    if r.get("error"):
                        raise RuntimeError("bihaba-mage: %s" % r["error"])
                    te += r["te_ms"] / 1000
                    dit += r["dit_ms"] / 1000
                    vae += r["vae_ms"] / 1000
                res.update(te_s=te, load_s=(t1 - t0) + (t4 - t2), dit_s=dit, vae_s=vae, tokens=len(ids) - TE_DROP,
                           total_s=time.perf_counter() - t0)
                return res
            except Exception:                    # an engine that failed is not reused; the next request starts fresh
                self._stop("te")
                self._stop("mage")
                raise
            finally:
                self.progress = None
                self.last_used = time.time()
