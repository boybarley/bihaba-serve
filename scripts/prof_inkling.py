#!/usr/bin/env python3
"""Profil kasar engine bihaba-inkling: decode (atau prefill) dengan tiap jenis kernel dilewati, satu per satu.

  python3 scripts/prof_inkling.py ~/models/Inkling-2-Mini-MLX-4bit [--n 24]
  python3 scripts/prof_inkling.py ~/models/Inkling-2-Mini-MLX-4bit --prefill 128

--prefill N: prompt N token (prompt prosa acuan diulang), dengan pemanasan GPU dulu; diukur waktu prompt.
Melewati kernel router atau moe_group2 ikut mengubah kerja MoE (pilihan expert), jadi angka itu kasar.

Keluaran salah selama kernel dilewati; yang diukur hanya waktu per token. Selisih ms/token terhadap jalan penuh
memperkirakan biaya kernel itu (termasuk biaya dispatch-nya).
"""
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KERNELS = ["qmv8", "mv_bf16", "rmsnorm", "ares1", "ctl_pair3", "ctl_down3", "ctl_out3", "ctl_pair", "ctl_down4",
           "ctl_out_sg", "sconv", "dconv", "prep_heads", "attend", "gate_mul", "route_scores", "route_topk",
           "moe_gate_up3", "moe_down2", "copyv", "softcap_argmax1"]

KERNELS_PREFILL = ["qmm8s", "moe_group2", "moe_gate_ups", "moe_downs", "moe_sumk", "sconvp", "dconvp", "conv_state",
                   "mv_bf16b", "rmsnorm", "ares1b", "ctl_pairb", "ctl_downb", "ctl_outb", "prep_headsb", "attendb",
                   "gate_mul", "route_scoresb", "route_topkb", "copyv", "embed8b", "qmv8", "softcap_argmax1"]


def run_prefill(model, ids, skip):
    env = {"BIHABA_SHADER_DIR": str(REPO / "build"), "PATH": "/usr/bin:/bin"}
    if skip:
        env["BIHABA_INK_SKIP"] = skip
    r = subprocess.run([str(REPO / "build" / "bihaba-inkling"), model, "--ids", " ".join(map(str, ids)), "--n", "1",
                        "--panas"], capture_output=True, text=True, env=env)
    m = re.search(r"prompt (\d+) token dalam ([\d.]+) s", r.stderr)
    return float(m.group(2)) * 1000 if m else None


def prefill(model, N):
    acuan = Path.home() / "bihaba-acuan" / "inkling" / Path(model).name / "acuan.json"
    base_ids = json.loads(acuan.read_text())["prompt"]["prosa"]["input_ids"]
    ids = (base_ids * (N // len(base_ids) + 1))[:N]
    for n in sorted({min(26, N), N, 4 * N}):
        idn = (base_ids * (n // len(base_ids) + 1))[:n]
        ms = run_prefill(model, idn, "")
        print(f"▸ prefill {n} token: {ms:.0f} ms = {n / ms * 1000:.1f} tok/s")
    base = run_prefill(model, ids, "")
    hasil = []
    for k in KERNELS_PREFILL:
        t = run_prefill(model, ids, k)
        if t:
            hasil.append((base - t, k))
    print(f"▸ {N} token, penuh {base:.0f} ms; biaya per kernel (ms per potongan):")
    for d, k in sorted(hasil, reverse=True):
        print(f"  {k:16s} ~{d:7.1f} ms")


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
    if "--prefill" in sys.argv:
        prefill(model, int(sys.argv[sys.argv.index("--prefill") + 1]))
        return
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
