"""Uji text encoder Krea 2 (Qwen3-VL-4B, 12 lapis hidden) di bihaba-transformer terhadap kebenaran fp32.

    ~/ink-env/bin/python scripts/krea/cek_krea_te.py ~/models/krea2 ~/bihaba-acuan/krea2

Kebenaran: t32_1024/hiddens (dump_krea32.py; semantik posisi transformers 4.57.1 = teks ringkas).
Ambang (ditetapkan sebelum mengukur):
  cosine per lapis >= 0.9999, dan cosine total >= text encoder bf16 resmi (0.999944)
  residual tidak mendekati batas fp16 (|x| < 60000)
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEL = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35]
RESMI = 0.999944


def main():
    model, acuan = (os.path.expanduser(a) for a in sys.argv[1:3])
    t32 = os.path.join(acuan, "t32_1024")
    ix = json.load(open(os.path.join(t32, "index.json")))
    ld = lambda n: np.fromfile(os.path.join(t32, n + ".f32"), "<f4").reshape(ix[n])
    ids = [int(x) for x in ld("ids")]
    ref = ld("hiddens")                                         # [44, 12, 2560]
    p = subprocess.Popen([os.path.join(ROOT, "build", "bihaba-transformer"), os.path.join(model, "text_encoder"),
                          "--daemon", "--max-seq", "4096"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def baca(f):
        for line in p.stdout:
            if line.startswith("{"):
                j = json.loads(line)
                if f(j):
                    return j
        raise SystemExit("daemon berhenti")
    print("siap:", baca(lambda j: j.get("ready")).get("arch"))
    out = os.path.join(tempfile.mkdtemp(prefix="krea_te_"), "h.f32")
    p.stdin.write(json.dumps({"cmd": "hidden", "prompt_ids": ids, "path": out, "layers": SEL}) + "\n")
    p.stdin.flush()
    r = baca(lambda j: "hidden" in j)
    p.stdin.close()
    p.wait(timeout=30)
    if not r.get("hidden"):
        raise SystemExit("hidden gagal: %s" % r)
    h = np.fromfile(out, "<f4").reshape(len(ids), len(SEL), -1)[34:]
    lulus = True
    per = []
    for k, li in enumerate(SEL):
        a, b = h[:, k].astype(np.float64).ravel(), ref[:, k].astype(np.float64).ravel()
        c = float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
        per.append(c)
        lulus &= c >= 0.9999
    a, b = h.astype(np.float64).ravel(), ref.astype(np.float64).ravel()
    tot = float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
    mx = float(np.abs(h).max())
    lulus &= tot >= RESMI and mx < 60000
    print("cos per lapis:", " ".join("%d:%.6f" % (l, c) for l, c in zip(SEL, per)))
    print("cos total %.7f (resmi bf16 %.6f) | |x|max %.0f | %d token, %.0f ms" % (tot, RESMI, mx, h.shape[0], r["ms"]))
    print("LULUS" if lulus else "GAGAL")
    sys.exit(0 if lulus else 1)


if __name__ == "__main__":
    main()
