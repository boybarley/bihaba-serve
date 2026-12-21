#!/usr/bin/env python3
"""Profil kasar engine bihaba-inkling: decode (atau prefill) dengan tiap jenis kernel dilewati, satu per satu.

  python3 scripts/prof_inkling.py ~/models/Inkling-2-Mini-MLX-4bit [--n 24]
  python3 scripts/prof_inkling.py ~/models/Inkling-2-Mini-MLX-4bit --prefill 128
  python3 scripts/prof_inkling.py ~/models/Inkling-2-Mini-MLX-4bit --ukuran 16,32,64,128   (hanya waktu prefill)
  python3 scripts/prof_inkling.py ~/models/Inkling-2-Mini-MLX-4bit --waktu-decode [--n 32]  (GPU per kernel, decode)

BIHABA_INK_LAMA / _MOE / _QT / _CUT dari lingkungan diteruskan ke engine (pembanding varian kernel).

--prefill N: prompt N token (prompt prosa acuan diulang), dengan pemanasan GPU dulu; diukur waktu prompt.
Per kernel: waktu GPU dari timestamp tiap dispatch (BIHABA_INK_WAKTU=1, aliran data tidak berubah), dibagi
menurut bagian dari jumlah waktu kernel dan dikali waktu prefill biasa.

Keluaran salah selama kernel dilewati; yang diukur hanya waktu per token. Selisih ms/token terhadap jalan penuh
memperkirakan biaya kernel itu (termasuk biaya dispatch-nya).
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KERNELS = ["attend_part", "attend_comb", "qmv8", "mv_bf16", "rmsnorm", "ares1", "ctl_pair3", "ctl_down3", "ctl_out3", "ctl_pair", "ctl_down4",
           "ctl_out_sg", "sconv", "dconv", "prep_heads", "attend", "gate_mul", "route_scores", "route_topk",
           "moe_gate_up3", "moe_down2", "copyv", "softcap_argmax1"]

KERNELS_PREFILL = ["qmm8s", "moe_group2", "moe_gate_ups", "moe_downs", "moe_sumk", "sconvp", "dconvp", "conv_state",
                   "mv_bf16b", "rmsnorm", "ares1b", "ctl_pairb", "ctl_downb", "ctl_outb", "prep_headsb", "attendb",
                   "gate_mul", "route_scoresb", "route_topkb", "copyv", "embed8b", "qmv8", "softcap_argmax1"]


def run_prefill(model, ids, skip, waktu=False):
    env = {"BIHABA_SHADER_DIR": str(REPO / "build"), "PATH": "/usr/bin:/bin"}
    env.update({k: os.environ[k] for k in ("BIHABA_INK_LAMA", "BIHABA_INK_MOE", "BIHABA_INK_QT", "BIHABA_INK_QK", "BIHABA_INK_CUT", "BIHABA_INK_MOEP") if os.environ.get(k)})
    if skip:
        env["BIHABA_INK_SKIP"] = skip
    if waktu:
        env["BIHABA_INK_WAKTU"] = "1"
    r = subprocess.run([str(REPO / "build" / "bihaba-inkling"), model, "--ids", " ".join(map(str, ids)), "--n", "1",
                        "--panas"], capture_output=True, text=True, env=env)
    if waktu:   # totals of the last (timed) prefill chunk(s) printed by the engine
        tot = {}
        for k, v in re.findall(r"▸ waktu (\S+) (\d+)", r.stderr):
            tot[k] = tot.get(k, 0) + int(v)
        return tot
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
    tot = run_prefill(model, ids, "", waktu=True)
    # the warm-up prefill is timed too; both runs have the same shape, so shares are unaffected
    s = sum(tot.values())
    print(f"▸ {N} token, penuh {base:.0f} ms; waktu GPU per kernel (bagian dari jumlah waktu kernel, ms setara):")
    for k, v in sorted(tot.items(), key=lambda kv: -kv[1]):
        print(f"  {k:16s} {100 * v / s:5.1f} %  ~{base * v / s:7.1f} ms")


KONTEKS = ["200000", "9906", "11"]


def run(model, n, skip):
    env = {"BIHABA_SHADER_DIR": str(REPO / "build"), "PATH": "/usr/bin:/bin"}
    env.update({k: os.environ[k] for k in ("BIHABA_INK_LAMA", "BIHABA_INK_MOE", "BIHABA_INK_QT", "BIHABA_INK_QK", "BIHABA_INK_CUT", "BIHABA_INK_MOEP") if os.environ.get(k)})
    if skip:
        env["BIHABA_INK_SKIP"] = skip
    r = subprocess.run([str(REPO / "build" / "bihaba-inkling"), model, "--ids", " ".join(KONTEKS), "--n", str(n)],
                       capture_output=True, text=True, env=env)
    m = re.search(r"decode \d+ token, ([\d.]+) tok/s", r.stderr)
    return float(m.group(1)) if m else None


def main():
    model = str(Path(sys.argv[1]).expanduser())
    if "--waktu-decode" in sys.argv:
        n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 32
        base = run(model, n, "")
        env = {"BIHABA_SHADER_DIR": str(REPO / "build"), "PATH": "/usr/bin:/bin", "BIHABA_INK_WAKTU": "dec"}
        env.update({k: os.environ[k] for k in ("BIHABA_INK_LAMA", "BIHABA_INK_MOED") if os.environ.get(k)})
        r = subprocess.run([str(REPO / "build" / "bihaba-inkling"), model, "--ids", " ".join(KONTEKS), "--n", str(n)],
                           capture_output=True, text=True, env=env)
        tot = {}
        for k, v in re.findall(r"▸ waktud (\S+) (\d+)", r.stderr):
            tot[k] = tot.get(k, 0) + int(v)
        s_ = sum(tot.values())
        if not s_:
            print("✗ tidak ada waktu decode (build terbaru?)\n" + r.stderr[-800:])
            return
        ms = 1000 / base
        print(f"▸ decode {base:.1f} tok/s = {ms:.1f} ms/token; waktu GPU per kernel (bagian, ms/token setara):")
        for k, v in sorted(tot.items(), key=lambda kv: -kv[1]):
            print(f"  {k:16s} {100 * v / s_:5.1f} %  ~{ms * v / s_:6.2f} ms")
        return
    if "--ukuran" in sys.argv:
        acuan = Path.home() / "bihaba-acuan" / "inkling" / Path(model).name / "acuan.json"
        base_ids = json.loads(acuan.read_text())["prompt"]["prosa"]["input_ids"]
        lama = " ".join(f"{k[11:]}={os.environ[k]}" for k in ("BIHABA_INK_LAMA", "BIHABA_INK_QT", "BIHABA_INK_QK", "BIHABA_INK_CUT", "BIHABA_INK_MOEP")
                        if os.environ.get(k)) or "bawaan"
        for n in map(int, sys.argv[sys.argv.index("--ukuran") + 1].split(",")):
            idn = (base_ids * (n // len(base_ids) + 1))[:n]
            ms = min(run_prefill(model, idn, "") for _ in range(2))
            print(f"▸ [{lama}] prefill {n} token: {ms:.0f} ms = {n / ms * 1000:.1f} tok/s")
        return
    if "--prefill" in sys.argv:
        prefill(model, int(sys.argv[sys.argv.index("--prefill") + 1]))
        return
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 24
    if "--konteks" in sys.argv:   # decode after a prompt of this many tokens (prompt prosa acuan repeated)
        k = int(sys.argv[sys.argv.index("--konteks") + 1])
        acuan = Path.home() / "bihaba-acuan" / "inkling" / Path(model).name / "acuan.json"
        base = json.loads(acuan.read_text())["prompt"]["prosa"]["input_ids"]
        KONTEKS[:] = [str(i) for i in (base * (k // len(base) + 1))[:k]]
        print(f"▸ decode setelah konteks {k} token")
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
