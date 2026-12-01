#!/usr/bin/env python3
"""Adu adil bihaba vs mlx-lm: dijalankan BERSELANG-SELING di sesi yang sama, beberapa ronde.

  python3 scripts/banding_mlx.py                       # 9B + 27B, 3 ronde
  python3 scripts/banding_mlx.py --ronde 5 --model ~/models/Qwythos-9B-Claude

- Prompt sama-sama 512 token, decode sama-sama 128 token (mlx_lm.benchmark -p 512 -g 128 -n 1).
- 1.8.2.dev5: --prompt 4096 / 8192 → konteks panjang: prefill L token dari nol + decode T token SETELAHNYA di kedua
  mesin (bihaba: BIHABA_BENCH_LONG=L; MLX: -p L). Jalur produksi default (flash prefill, split decode) — tanpa trik.
- Urutan dibalik tiap ronde (bihaba dulu, lalu MLX dulu, ...) supaya efek panas GPU tidak memihak.
- Jeda pendingin di antara setiap run (--jeda detik).
- Hasil: median dan rentang min–max per mesin, plus selisih median dalam persen.

bihaba dijalankan dengan python ini (repo ini); MLX dengan --mlx-python (default ~/mlx-env/bin/python).
"""
from __future__ import annotations

import argparse
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HOME = Path.home()
DEFAULT_MODELS = [HOME / "models/Qwythos-9B-Claude", HOME / "models/qwen3.8-27b"]

RX_BIHABA = {
    "decode":  r"Live Decode Bench \(Greedy M=1\):.*=> ([\d.]+) tok/s",
    "prefill": r"Prefill Bench \(512 tok, chunk *(?:128|256|512)\):.*=> ([\d.]+) tok/s",
}
RX_LONG = {
    "decode":  r"Long Bench @\d+:.*\| decode .*=> ([\d.]+) tok/s",
    "prefill": r"Long Bench @\d+: prefill [\d.]+ ms => ([\d.]+) tok/s",
}
RX_MLX = {
    "decode":  r"generation_tps=([\d.]+)",
    "prefill": r"prompt_tps=([\d.]+)",
}


def run(cmd: list[str], env: dict | None = None) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    return r.stdout + r.stderr


def parse(out: str, rx: dict) -> dict:
    res = {}
    for k, pat in rx.items():
        ms = re.findall(pat, out)
        res[k] = float(ms[-1]) if ms else None
    return res


def run_bihaba(model: Path, tokens: int, prompt: int = 512) -> dict:
    env = dict(os.environ, BIHABA_SERVE_HOME=str(REPO), BIHABA_SHADER_DIR=str(REPO / "build"),
               PYTHONPATH=str(REPO / "python"))
    cmd = [sys.executable, "-m", "bihaba_serve.cli", "bench", "--model", str(model), "--tokens", str(tokens)]
    if prompt != 512:
        env["BIHABA_BENCH_LONG"] = str(prompt)
        cmd += ["--max-seq", str(prompt + tokens + 64)]
    out = run(cmd, env)
    res = parse(out, RX_BIHABA if prompt == 512 else RX_LONG)
    if None in res.values():
        print("   ! output bihaba tidak terbaca, 15 baris terakhir:\n" + "\n".join(out.splitlines()[-15:]))
    return res


def run_mlx(py: str, model: Path, tokens: int, prompt: int = 512) -> dict:
    out = run([py, "-m", "mlx_lm.benchmark", "--model", str(model), "-p", str(prompt), "-g", str(tokens), "-n", "1"])
    res = parse(out, RX_MLX)
    if None in res.values():
        print("   ! output MLX tidak terbaca, 15 baris terakhir:\n" + "\n".join(out.splitlines()[-15:]))
    return res


def ringkas(vals: list[float]) -> str:
    v = [x for x in vals if x is not None]
    if not v:
        return "-"
    return f"{statistics.median(v):7.2f} ({min(v):.2f}–{max(v):.2f})"


def med(vals: list[float]) -> float | None:
    v = [x for x in vals if x is not None]
    return statistics.median(v) if v else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", default=[], help="path model (boleh berulang); default 9B + 27B")
    ap.add_argument("--ronde", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--prompt", type=int, default=512, help="panjang prompt; 4096/8192 = adu konteks panjang")
    ap.add_argument("--jeda", type=int, default=20, help="detik pendinginan di antara run")
    ap.add_argument("--mlx-python", default=str(HOME / "mlx-env/bin/python"))
    a = ap.parse_args()
    models = [Path(m).expanduser() for m in a.model] or DEFAULT_MODELS

    v = run([a.mlx_python, "-c", "import mlx_lm, mlx.core as mx; print(mlx_lm.__version__, mx.__version__)"]).strip()
    print(f"bihaba: {REPO}  |  mlx-lm / mlx: {v.splitlines()[-1] if v else '?'}")
    print(f"{a.ronde} ronde berselang-seling, prompt {a.prompt}, decode {a.tokens} (setelah prompt), jeda {a.jeda} s\n")

    tabel = []
    for model in models:
        hasil = {"bihaba": {"decode": [], "prefill": []}, "mlx": {"decode": [], "prefill": []}}
        for r in range(a.ronde):
            urutan = ["bihaba", "mlx"] if r % 2 == 0 else ["mlx", "bihaba"]
            for mesin in urutan:
                t0 = time.time()
                res = (run_bihaba(model, a.tokens, a.prompt) if mesin == "bihaba"
                       else run_mlx(a.mlx_python, model, a.tokens, a.prompt))
                for k in ("decode", "prefill"):
                    hasil[mesin][k].append(res[k])
                print(f"   {model.name:<22} ronde {r + 1}  {mesin:<6}  decode {res['decode']}  prefill {res['prefill']}"
                      f"  ({time.time() - t0:.0f} s)", flush=True)
                time.sleep(a.jeda)
        tabel.append((model.name, hasil))

    print("\nmedian (min–max), tok/s")
    print(f"{'Model':<22} {'Metrik':<8} {'bihaba':>24} {'mlx-lm':>24} {'selisih':>9}")
    for nama, h in tabel:
        for k in ("decode", "prefill"):
            mb, mm = med(h["bihaba"][k]), med(h["mlx"][k])
            sel = f"{100.0 * (mb / mm - 1.0):+7.1f}%" if mb and mm else "-"
            print(f"{nama:<22} {k:<8} {ringkas(h['bihaba'][k]):>24} {ringkas(h['mlx'][k]):>24} {sel:>9}")
    print("\nCatatan: selisih di dalam rentang min–max kedua mesin = seri secara statistik.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
