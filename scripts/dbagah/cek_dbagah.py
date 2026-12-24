"""Uji DBagah pada Qwen3.8-27B: ketepatan draft model terhadap acuan, lalu kecepatan dan kesamaan jawaban.

    ~/draf-env/bin/python scripts/dbagah/cek_dbagah.py ~/models/qwen3.8-27b [--hanya acuan|laju] [--token 200]

Tahap 1 (acuan): engine menyimpan residual target dan hasil satu ronde draf per prompt; draft model yang sama dihitung
ulang dengan mlx-dspark 0.21.4 (MIT) dalam fp32, lalu dengan kuantisasi 4-bit mereka sebagai pembanding.
Ambang, ditetapkan sebelum pengukuran pertama: galat hidden kita <= 1.1x galat 4-bit MLX, dan token draf yang sama
dengan fp32 tidak lebih sedikit dari MLX 4-bit dikurangi 2.
Tahap 2 (laju): ambangnya ada di engines/dbagah/uji.h.
"""
import argparse
import glob
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DRAF = "incoai/Qwen3.8-27B-DFlash2"
PROMPT = {   # sama dengan pengukuran panjang terima sebelum kernel ditulis
    "obrolan": "Bagaimana cara merawat tanaman cabai di pot supaya cepat berbuah?",
    "prosa": "Tulis cerita pendek tentang nelayan tua di pelabuhan Sabang yang menemukan surat dalam botol.",
    "hitung": "Sebuah kapal berlayar 126 km dalam 3 jam 30 menit. Berapa kecepatan rata-ratanya dalam m/s? "
              "Tunjukkan langkahnya.",
    "ringkas": "Ringkas dalam tiga poin: Pelabuhan Sabang dibuka sebagai pelabuhan bebas pada akhir abad ke-19 dan "
               "menjadi tempat pengisian batu bara bagi kapal uap yang melintasi Selat Malaka. Setelah kapal beralih "
               "ke minyak, perannya menurun. Kini kawasan itu dikembangkan untuk wisata bahari dan perikanan.",
    "kode": "Tulis fungsi Python untuk membaca file CSV penjualan dan menghitung total per bulan, lengkap dengan "
            "penanganan galat.",
    "json": "Ubah menjadi JSON dengan kunci nama, umur, kota, pekerjaan: Rahmat, 34 tahun, tinggal di Banda Aceh dan "
            "bekerja sebagai guru; Cut Nadia, 28 tahun, dari Lhokseumawe, seorang perawat.",
}


def baca(p, np):
    b = Path(p).read_bytes()
    pos, nt, h, anchor = np.frombuffer(b, np.int32, 4)
    o = 16
    tap = np.frombuffer(b, np.float16, pos * nt * h, o).reshape(1, pos, nt * h).astype(np.float32) * 16.0
    o += pos * nt * h * 2
    hid = np.frombuffer(b, np.float16, 7 * h, o).reshape(7, h).astype(np.float64)
    o += 7 * h * 2 + 7 * 16 * 4
    return tap, int(anchor), hid, np.frombuffer(b, np.int32, 7, o)


def acuan(model, draf, folder):
    import mlx.core as mx
    import numpy as np
    from mlx_dspark.dflash_model import walk_greedy
    from mlx_dspark.load import load_dflash

    t = {}
    for f in glob.glob(os.path.join(model, "*.safetensors")):
        for k, v in mx.load(f).items():
            for n in ("embed_tokens", "lm_head"):
                for s in ("weight", "scales", "biases"):
                    if k.endswith(f"{n}.{s}"):
                        t[n, s] = v
    if ("lm_head", "weight") not in t:
        for s in ("weight", "scales", "biases"):
            t["lm_head", s] = t["embed_tokens", s]

    def param(n, h):
        w, s = t[n, "weight"], t[n, "scales"]
        return {"bits": w.shape[1] * 32 // h, "group_size": h // s.shape[1]}

    def ikat(d):
        h = d.config.hidden_size
        e, u = param("embed_tokens", h), param("lm_head", h)
        d.embed_tokens = lambda i: mx.dequantize(*(t["embed_tokens", s][i] for s in ("weight", "scales", "biases")), **e)
        d.lm_head = lambda x: mx.quantized_matmul(x, *(t["lm_head", s] for s in ("weight", "scales", "biases")),
                                                  transpose=True, **u)
        return d

    def jalan(d, tap, anchor):
        block = mx.array([[anchor] + [d.config.mask_token_id] * 7])
        c, sc, hid = d._lattice(block, mx.array(tap), d.make_cache(), 7, anchor)
        pilih = walk_greedy(sc, c)
        hid = hid.astype(mx.float32)
        mx.eval(pilih, hid)
        return np.array(hid).astype(np.float64), np.array(pilih)

    data = {n: baca(f"{folder}/{n}.draf", np) for n in PROMPT if os.path.exists(f"{folder}/{n}.draf")}
    hasil = {}
    for nama, q in (("fp32", False), ("mlx4", True)):
        d = ikat(load_dflash(draf, quantize=q)[0])
        if not q:
            d.set_dtype(mx.float32)
        hasil[nama] = {n: jalan(d, v[0], v[1]) for n, v in data.items()}
        del d
        mx.clear_cache()

    def galat(a, b):
        return float(np.mean(1 - (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)))
    print("== Draft model terhadap acuan fp32 (galat = 1 - kosinus hidden akhir, rata-rata 7 posisi)")
    print("%-10s %12s %12s | token sama dari 7: %6s %6s" % ("prompt", "DBagah", "MLX 4-bit", "DBagah", "MLX"))
    ga, gb, sa, sb = [], [], 0, 0
    for n, (_, _, hid, pil) in data.items():
        ref, rp = hasil["fp32"][n]
        mh, mp = hasil["mlx4"][n]
        ga.append(galat(hid, ref)); gb.append(galat(mh, ref))
        a, b = int((pil == rp).sum()), int((mp == rp).sum())
        sa += a; sb += b
        print("%-10s %12.6f %12.6f | %26d %6d" % (n, ga[-1], gb[-1], a, b))
    x, y = sum(ga) / len(ga), sum(gb) / len(gb)
    ok = len(data) == len(PROMPT) and x == x and x <= 1.1 * y and sa >= sb - 2
    print("rata-rata %.6f vs %.6f (ambang <= 1.1x) | token sama %d vs %d (ambang >= MLX - 2)" % (x, y, sa, sb))
    print("▸ acuan draf:", "LULUS" if ok else "GAGAL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--draft", default=DRAF)
    ap.add_argument("--hanya", choices=("acuan", "laju"))
    ap.add_argument("--token", type=int, default=200)
    a = ap.parse_args()
    model = os.path.expanduser(a.model)
    if not os.path.isdir(model):
        sys.exit("folder model tidak ada: " + model)
    from mlx_dspark.generate import encode_prompt
    from mlx_dspark.load import _resolve
    from mlx_lm.utils import load_tokenizer
    draf = _resolve(os.path.expanduser(a.draft))
    tok = load_tokenizer(Path(model))
    folder = tempfile.mkdtemp(prefix="dbagah_")
    ids = os.path.join(folder, "prompt.txt")
    Path(ids).write_text("".join("%s %s\n" % (n, " ".join(map(str, encode_prompt(tok, p)))) for n, p in PROMPT.items()))
    mesin = [str(ROOT / "build/bihaba-qwen35"), model, "--draft", draf]
    ok = True
    if a.hanya != "laju":
        subprocess.run(mesin + ["--acuan-draf", ids, folder], check=True)
        ok = acuan(model, draf, folder)
    if a.hanya != "acuan":
        ok = subprocess.run(mesin + ["--uji-dbagah", ids, str(a.token)]).returncode == 0 and ok
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
