#!/usr/bin/env python3
"""Profil kasar engine bihaba-inkling: decode dengan tiap jenis kernel dilewati, satu per satu.

  python3 scripts/prof_inkling.py ~/models/Inkling-2-Mini-MLX-4bit [--n 24]

Keluaran salah selama kernel dilewati; yang diukur hanya waktu per token. Selisih ms/token terhadap jalan penuh
memperkirakan biaya kernel itu (termasuk biaya dispatch-nya).
"""
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KERNELS = ["qmv8r4", "mv_bf16", "rmsnorm", "ares1", "ctl_pair3", "ctl_down3", "ctl_out3", "ctl_pair", "ctl_down4",
           "ctl_out_sg", "sconv", "dconv", "prep_heads", "attend", "gate_mul", "route_scores", "route_topk",
           "moe_gate_up2", "moe_down2", "copyv", "softcap_argmax1"]


def run(model, n, skip):
    env = {"BIHABA_SHADER_DIR": str(REPO / "build"), "PATH": "/usr/bin:/bin"}
    if skip:
        env["BIHABA_INK_SKIP"] = skip
    r = subprocess.run([str(REPO / "build" / "bihaba-inkling"), model, "--ids", "200000 9906 11", "--n", str(n)],
                       capture_output=True, text=True, env=env)
    m = re.search(r"decode \d+ token, ([\d.]+) tok/s", r.stderr)
    return float(m.group(1)) if m else None


def main():
    model = str(Path(sys.argv[1]).expanduser())
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 24
    run(model, 4, "")
    base = run(model, n, "")
    print(f"▸ penuh: {base:.1f} tok/s = {1000 / base:.1f} ms/token")
    hasil = []
    for k in KERNELS:
        t = run(model, n, k)
        if t:
            hasil.append((1000 / base - 1000 / t, k, t))
    for d, k, t in sorted(hasil, reverse=True):
        print(f"  tanpa {k:16s} {t:6.1f} tok/s  -> {k} ~{d:6.2f} ms/token")


if __name__ == "__main__":
    main()
