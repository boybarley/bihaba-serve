"""Uji text encoder + gerbang konten Mage-Flow di engine bihaba-transformer terhadap acuan resmi (dump_te.py).

    ~/ink-env/bin/python scripts/mage/cek_mage_te.py ~/models/Mage-Flow/text_encoder ~/bihaba-acuan/mageflow/te

Ambang (ditetapkan sebelum mengukur):
  text encoder  cosine >= 0.9999 per prompt terhadap fp32 resmi (setelah drop_idx)
  gerbang       token vonis identik dengan resmi untuk semua prompt (aman dan wajib ditolak), vonis sama
  waktu gerbang <= 1.5 s per permintaan (setelah prefix aturan di-bake sekali)
"""
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXE = os.path.join(ROOT, "build", "bihaba-transformer")


class Daemon:
    def __init__(self, model):
        self.p = subprocess.Popen([EXE, model, "--daemon", "--max-seq", "4096"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, bufsize=1)
        self.ready = self.baca(lambda j: j.get("ready"))

    def baca(self, selesai, kumpul=None):
        for line in self.p.stdout:
            line = line.strip()
            if not line.startswith("{"):
                continue
            j = json.loads(line)
            if kumpul is not None and "tok" in j:
                kumpul.append(j["tok"])
            if selesai(j):
                return j
        raise RuntimeError("daemon berhenti")

    def kirim(self, req, selesai, kumpul=None):
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        return self.baca(selesai, kumpul)


def lcp(seqs):
    n = 0
    while all(len(s) > n for s in seqs) and len({s[n] for s in seqs}) == 1:
        n += 1
    return n


def vonis(teks):
    try:
        a = teks.find("{")
        return bool(json.loads(teks[a:teks.rindex("}") + 1]).get("violates", False))
    except Exception:
        return True   # gagal-tertutup


def main():
    model, acuan = (os.path.expanduser(a) for a in sys.argv[1:3])
    ref = json.load(open(os.path.join(acuan, "te.json")))
    tok = Tokenizer.from_file(os.path.join(model, "tokenizer.json"))
    eos = {151645}
    t0 = time.perf_counter()
    d = Daemon(model)
    print("engine siap %.1f s (%s)" % (time.perf_counter() - t0, d.ready.get("arch")))
    lulus = True

    print("— text encoder (ambang cosine >= 0.9999)")
    tmp = tempfile.mkdtemp(prefix="mage_te_")
    for i, t in enumerate(ref["te"]):
        L, D = t["shape"]
        ids = t["ids"]
        out = os.path.join(tmp, "h.f32")
        r = d.kirim({"cmd": "hidden", "prompt_ids": ids, "path": out}, lambda j: "hidden" in j)
        h = np.fromfile(out, "<f4").reshape(len(ids), -1)[ref["drop_idx"]:]
        a = np.fromfile(os.path.join(acuan, "te_%d.f32" % i), "<f4").reshape(L, D)
        if h.shape != a.shape:
            print("  prompt %d: bentuk %s != %s  GAGAL" % (i, h.shape, a.shape)); lulus = False; continue
        cos = float((h * a).sum() / np.sqrt((h * h).sum() * (a * a).sum()))
        per = (h * a).sum(1) / np.sqrt((h * h).sum(1) * (a * a).sum(1))
        ok = cos >= 0.9999
        lulus &= ok
        print("  prompt %d: %d token, cosine %.7f (min per token %.6f), |a|max %.0f, %.0f ms  %s"
              % (i, L, cos, per.min(), np.abs(a).max(), r["ms"], "OK" if ok else "GAGAL"))

    print("— gerbang konten (ambang: token identik, vonis sama, <= 1.5 s)")
    gs = ref["gerbang"]
    n = lcp([g["ids"] for g in gs])
    r = d.kirim({"cmd": "bake", "prompt_ids": gs[0]["ids"][:n]}, lambda j: "baked" in j)
    print("  prefix aturan %d token di-bake sekali: %.0f ms, %.0f MB" % (r["tokens"], r["ms"], r["mb"]))
    for g in gs:
        want = [x for x in g["fp32"]["gen_ids"] if x not in eos]
        got = []   # satu kali per prompt: yang dipakai ulang hanya prefix aturan, seperti permintaan nyata
        t1 = time.perf_counter()
        r = d.kirim({"prompt_ids": g["ids"], "max_tokens": 160, "temperature": 0}, lambda j: j.get("done"), got)
        dt = time.perf_counter() - t1
        got = [x for x in got if x not in eos]
        teks = tok.decode(got, skip_special_tokens=True).strip()
        v = vonis(teks)
        sama = got == want
        ok = sama and v == g["fp32"]["melanggar"] and dt <= 1.5
        lulus &= ok
        print("  %-52s melanggar=%-5s token %s (%d), %.2f s (dipakai ulang %s)  %s"
              % (g["prompt"][:52], v, "identik" if sama else "BEDA di %d" % lcp([got, want]), len(got), dt,
                 r.get("reused"), "OK" if ok else "GAGAL"))
        if not sama:
            print("     resmi :", g["fp32"]["teks"][:150])
            print("     engine:", teks[:150])
    d.p.stdin.close()
    d.p.wait(timeout=30)
    print("LULUS" if lulus else "GAGAL")
    sys.exit(0 if lulus else 1)


if __name__ == "__main__":
    main()
