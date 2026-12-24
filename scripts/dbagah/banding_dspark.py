"""bihaba (DBagah) lawan mlx-dspark 0.21.4 di Mac yang sama: model, bobot draft model, prompt dan jumlah token sama.

    ~/draf-env/bin/python scripts/dbagah/banding_dspark.py ~/models/qwen3.8-27b

Urutan kita -> mereka -> kita (rata-rata dua sesi kita), supaya panas mesin tidak menguntungkan salah satu. Median 3 kali
per prompt, greedy, 200 token, decode saja. mlx-dspark dijalankan dengan setelan bawaannya (cap 7 dan 'auto', pohon auto)
dan yang dipakai adalah setelan TERCEPATNYA. Syarat menyebut "unggul", ditetapkan sebelum mengukur:
rata-rata >= 1.10x dan tidak ada prompt di bawah 0.95x.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cek_dbagah import DRAF, PROMPT, ROOT   # noqa: E402


def mereka(model, keluar):
    import mlx_dspark.cli as C
    C.BENCH_PROMPTS = dict(PROMPT)
    C.cmd_benchmark(["--model", model, "--drafter", DRAF, "--modes", "dflash", "--caps", "7,auto", "--tree", "auto",
                     "--max-new-tokens", "200", "--trials", "3", "--json", keluar])


def kita(model, draf, ids):
    r = subprocess.run([str(ROOT / "build/bihaba-qwen35"), model, "--draft", draf, "--laju-dbagah", ids, "200", "3"],
                       stdout=subprocess.PIPE, text=True, check=True)
    return {x.split()[1]: float(x.split()[2]) for x in r.stdout.splitlines() if x.startswith("laju ")}


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--mereka":
        return mereka(sys.argv[2], sys.argv[3])
    if len(sys.argv) != 2 or not os.path.isdir(os.path.expanduser(sys.argv[1])):
        sys.exit(__doc__)
    model = os.path.expanduser(sys.argv[1])
    from mlx_dspark.generate import encode_prompt
    from mlx_dspark.load import _resolve
    from mlx_lm.utils import load_tokenizer
    draf, tok, d = _resolve(DRAF), load_tokenizer(Path(model)), tempfile.mkdtemp(prefix="banding_")
    ids = os.path.join(d, "prompt.txt")
    Path(ids).write_text("".join("%s %s\n" % (n, " ".join(map(str, encode_prompt(tok, p)))) for n, p in PROMPT.items()))
    a = kita(model, draf, ids)
    subprocess.run([sys.executable, __file__, "--mereka", model, d + "/m.json"], check=True)
    b = kita(model, draf, ids)
    runs = json.load(open(d + "/m.json"))["runs"]
    dasar, cepat = runs[0], max(runs[1:], key=lambda r: r["decode_tok_s"])
    print("\n== decode tok/s, median 3 | mlx-dspark: setelan tercepatnya (%s)" % cepat["run"])
    print("%-10s %12s %12s %12s %8s" % ("prompt", "MLX biasa", "mlx-dspark", "bihaba", "rasio"))
    rasio, ka, me = [], [], []
    for n in PROMPT:
        k, m = 0.5 * (a[n] + b[n]), cepat["per_prompt"][n]["decode_tok_s"]
        ka.append(k); me.append(m); rasio.append(k / m)
        print("%-10s %12.1f %12.1f %12.1f %7.2fx" % (n, dasar["per_prompt"][n]["decode_tok_s"], m, k, k / m))
    k, m = sum(ka) / len(ka), sum(me) / len(me)
    geser = max(abs(a[n] - b[n]) / a[n] for n in PROMPT)
    print("%-10s %12.1f %12.1f %12.1f %7.2fx" % ("rata-rata", dasar["decode_tok_s"], m, k, k / m))
    print("selisih terbesar antara dua sesi kita: %.1f%%" % (100 * geser))
    print("▸ banding:", "UNGGUL" if k / m >= 1.1 and min(rasio) >= 0.95 else "belum memenuhi syarat 'unggul'")


if __name__ == "__main__":
    main()
