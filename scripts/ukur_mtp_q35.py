#!/usr/bin/env python3
"""Ukur tingkat penerimaan draft MTP Qwen3.5 secara offline (mlx-lm), sebelum ada kernel apa pun.

  ~/venv-mlx/bin/python3 scripts/ukur_mtp_q35.py ~/model/Qwen3.5-0.8B [--mtp-dari FOLDER_HF] [--n 128]
        [--biaya2 1.11] [--lapis 0.04] [--kepala 0.16]

Bobot `mtp.*` dibaca dari safetensors folder model, atau dari --mtp-dari (folder HF asli) bila model berupa konversi
MLX (sanitize mlx-lm membuang MTP).

Cara ukur (teacher forcing, setara langkah verifikasi spekulatif dengan 1 draft):
  1. Tiap prompt (prosa, chat, kode; templat chat) diteruskan greedy N token oleh model utama.
  2. Satu forward penuh atas prompt + keluaran memberi hidden H[t] dan target[t+1] = argmax model utama di posisi t.
  3. MTP di posisi t: masukan H[t] dan token x[t+1] -> draft untuk x[t+2]. Lapis MTP melihat entri MTP posisi <= t
     (seperti cache MTP di vLLM). Draft diterima bila sama dengan target model utama.

Struktur MTP (Qwen3-Next / Qwen3.5, seperti DeepSeek MTP):
  e = rms_{1+w}(embed(x[t+1]));  h = rms_{1+w}(H[t]);  z = fc(concat(e, h))
  z -> satu DecoderLayer attention penuh (kelas mlx-lm yang sama dengan lapis attention model utama)
  draft = argmax lm_head(rms_{1+w}(z))   (lm_head dipakai bersama dengan model utama)
Dua hal diuji sebagai varian di prompt chat lalu dipilih yang terbaik: H sebelum atau sesudah norm akhir, dan urutan
concat (e, h) atau (h, e). Struktur yang salah memberi penerimaan mendekati nol, jadi pilihannya tegas.

Kepala draft dipangkas: draft cukup usulan (model utama tetap memverifikasi dengan kepala penuh, hasil tetap eksak),
jadi argmax draft boleh dihitung hanya atas K id pertama vocab (urutan merge BPE Qwen, kasarnya urutan frekuensi).
Pada 0.8B kepala penuh (V 248320) jauh lebih mahal daripada satu lapis MTP, jadi K menentukan untung-rugi.

Perkiraan percepatan (1 draft): (1 + a) / (biaya2 + lapis + kepala * K / V)
  biaya2 : langkah verifikasi 2 baris relatif decode 1 baris (terukur 1.11 di 0.8B)
  lapis  : satu lapis MTP relatif decode (perkiraan; rantai langkah ±60 us per lapis)
  kepala : kepala output penuh relatif decode (perkiraan; ukur dengan BIHABA_BENCH_OVERHEAD baris Head)
Patokan (ditetapkan sebelum mengukur): lanjut ke engine bila median perkiraan 3 prompt >= 1.25 x untuk salah satu K.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.models import qwen3_5

PROMPTS = {
    "prosa": "Tuliskan sebuah cerita pendek tentang seorang nelayan tua di pesisir Aceh yang menemukan botol "
             "berisi surat dari masa lalu. Ceritakan dengan detail suasana laut dan perasaannya.",
    "chat": "Saya ingin mulai berolahraga lari tapi sering cepat lelah dan lutut terasa sakit. Apa saja yang perlu "
            "saya perhatikan di minggu-minggu pertama, dan bagaimana cara menambah jarak dengan aman?",
    "kode": "Write a Python function that parses a CSV file of transactions (date, description, amount), groups "
            "them by month, and returns the total income and expenses per month. Include type hints and a short "
            "docstring, then show an example of calling it.",
}
DAFTAR_K = (16384, 32768, 65536, 0)          # 0 = kepala penuh
NORM_SUFFIX = ("input_layernorm.weight", "post_attention_layernorm.weight", "q_norm.weight", "k_norm.weight")


def opsi(argv: list[str], nama: str, bawaan):
    if nama in argv:
        return type(bawaan)(argv[argv.index(nama) + 1]) if bawaan is not None else argv[argv.index(nama) + 1]
    return bawaan


def muat_mtp(folder: Path) -> dict[str, mx.array]:
    idx = folder / "model.safetensors.index.json"
    if idx.exists():
        peta = json.loads(idx.read_text())["weight_map"]
        berkas = sorted({f for k, f in peta.items() if k.startswith("mtp.")})
    else:
        berkas = sorted(p.name for p in folder.glob("*.safetensors"))
    w: dict[str, mx.array] = {}
    for f in berkas:
        w.update({k: v for k, v in mx.load(str(folder / f)).items() if k.startswith("mtp.")})
    return w


class MTP:
    def __init__(self, args, w: dict[str, mx.array]):
        perlu = ("mtp.fc.weight", "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight", "mtp.norm.weight")
        kurang = [k for k in perlu if k not in w]
        if kurang or not any(k.startswith("mtp.layers.0.") for k in w):
            print("Nama tensor MTP tidak sesuai dugaan. Kurang:", kurang)
            print("Yang ada:", sorted(w)[:60])
            sys.exit(2)
        self.eps = args.rms_norm_eps
        self.fc = w["mtp.fc.weight"]
        self.n_e = 1.0 + w["mtp.pre_fc_norm_embedding.weight"].astype(mx.float32)
        self.n_h = 1.0 + w["mtp.pre_fc_norm_hidden.weight"].astype(mx.float32)
        self.n_o = 1.0 + w["mtp.norm.weight"].astype(mx.float32)
        self.lapis = qwen3_5.DecoderLayer(args, layer_idx=args.full_attention_interval - 1)
        if self.lapis.is_linear:
            raise SystemExit("lapis MTP harus attention penuh")
        lw = []
        for k, v in w.items():
            if k.startswith("mtp.layers.0."):
                k2 = k[len("mtp.layers.0."):]
                if k2.endswith(NORM_SUFFIX) and v.ndim == 1:
                    v = v + 1.0
                lw.append((k2, v))
        self.lapis.load_weights(lw, strict=True)
        self.n_param = int(self.fc.size) + sum(int(v.size) for _, v in lw)

    def __call__(self, H: mx.array, emb: mx.array, urutan_eh: bool) -> mx.array:
        e = mx.fast.rms_norm(emb, self.n_e.astype(emb.dtype), self.eps)
        h = mx.fast.rms_norm(H, self.n_h.astype(H.dtype), self.eps)
        z = mx.concatenate([e, h] if urutan_eh else [h, e], axis=-1) @ self.fc.T.astype(H.dtype)
        z = self.lapis(z[None], mask="causal", cache=None)[0]
        return mx.fast.rms_norm(z, self.n_o.astype(z.dtype), self.eps)


def hidden_pra(tm, ids: mx.array) -> mx.array:
    """Hidden sesudah lapis terakhir, sebelum norm akhir. [T, D]"""
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask
    h = tm.embed_tokens(ids[None])
    fa, ssm = create_attention_mask(h, None), create_ssm_mask(h, None)
    for layer in tm.layers:
        h = layer(h, mask=ssm if layer.is_linear else fa, cache=None)
    return h[0]


def greedy(model, ids: list[int], n: int, eos: set[int]) -> list[int]:
    cache = model.make_cache()
    lg = model(mx.array(ids)[None], cache=cache)
    out: list[int] = []
    for _ in range(n):
        t = int(mx.argmax(lg[0, -1]).item())
        if t in eos:
            break
        out.append(t)
        lg = model(mx.array([[t]]), cache=cache)
    return out


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    folder = Path(argv[1]).expanduser()
    n = opsi(argv, "--n", 128)
    b2, c_lapis, c_kepala = opsi(argv, "--biaya2", 1.11), opsi(argv, "--lapis", 0.04), opsi(argv, "--kepala", 0.16)
    sumber = Path(opsi(argv, "--mtp-dari", str(folder))).expanduser()

    model, tok = load(str(folder))
    lm = getattr(model, "language_model", model)
    tm, args = lm.model, lm.args
    w = muat_mtp(sumber)
    if not w:
        print("Tidak ada tensor mtp.* di %s. Konversi MLX membuangnya: pakai --mtp-dari FOLDER_HF_ASLI." % sumber)
        return 2
    mtp = MTP(args, w)
    V, D = args.vocab_size, args.hidden_size
    W = tm.embed_tokens.weight if args.tie_word_embeddings else lm.lm_head.weight
    if hasattr(tm.embed_tokens, "scales") or hasattr(getattr(lm, "lm_head", None), "scales"):
        W = None                                         # kepala terkuantisasi: pakai modulnya untuk logit penuh
    kepala = tm.embed_tokens.as_linear if args.tie_word_embeddings else lm.lm_head

    def logit_draft(z: mx.array, K: int) -> mx.array:
        if K == 0 or K >= V:
            return mx.argmax(kepala(z), axis=-1)
        if W is not None:
            return mx.argmax(z @ W[:K].T, axis=-1)
        return mx.argmax(kepala(z)[:, :K], axis=-1)      # setara hasil, hanya untuk ukur penerimaan

    eos = set(getattr(tok, "eos_token_ids", None) or [tok.eos_token_id])
    print("%s: V %d, D %d, lapis %d; MTP %d tensor, %.1f M param; tie %s" % (folder.name, V, D, args.num_hidden_layers,
          len(w), mtp.n_param / 1e6, args.tie_word_embeddings))

    data = {}
    for nama, teks in PROMPTS.items():
        pesan = [{"role": "user", "content": teks}]
        try:
            p = tok.apply_chat_template(pesan, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p = tok.apply_chat_template(pesan, add_generation_prompt=True)
        gen = greedy(model, list(p), n, eos)
        ids = mx.array(list(p) + gen)
        Hp = hidden_pra(tm, ids)
        Hq = tm.norm(Hp[None])[0]
        target = mx.argmax(kepala(Hq), axis=-1)          # target[t] = token sesudah posisi t
        mx.eval(Hp, Hq, target)
        data[nama] = (ids, Hp, Hq, target, len(p), len(gen))

    def terima(nama: str, pasca: bool, eh: bool, K: int) -> tuple[int, int]:
        ids, Hp, Hq, target, P, G = data[nama]
        H = Hq if pasca else Hp
        z = mtp(H[:-1], tm.embed_tokens(ids[1:]), eh)     # posisi t: H[t] + x[t+1] -> draft x[t+2]
        d = logit_draft(z, K)                            # d[t] usulan untuk posisi t+2
        a, b = P - 1, len(ids) - 2                       # hanya bagian hasil generate
        if b <= a:
            return 0, 0
        cocok = (d[a:b] == target[a + 1:b + 1]).astype(mx.int32)
        return int(mx.sum(cocok).item()), b - a

    print("\nVarian struktur (prompt chat, kepala penuh):")
    terbaik, skor = None, -1.0
    for pasca in (True, False):
        for eh in (True, False):
            c, t = terima("chat", pasca, eh, 0)
            r = c / max(t, 1)
            print("  H %-5s  concat %-5s : %5.1f %%  (%d/%d)" % ("pasca" if pasca else "pra", "(e,h)" if eh else "(h,e)",
                  100 * r, c, t))
            if r > skor:
                terbaik, skor = (pasca, eh), r
    pasca, eh = terbaik
    print("  dipilih: H %s, concat %s" % ("pasca" if pasca else "pra", "(e,h)" if eh else "(h,e)"))

    print("\nPenerimaan draft 1 per prompt dan perkiraan percepatan (biaya2 %.2f, lapis %.2f, kepala %.2f):"
          % (b2, c_lapis, c_kepala))
    print("  %-8s" % "K" + "".join("%-22s" % k for k in PROMPTS) + "median perkiraan")
    hasil_k = {}
    for K in DAFTAR_K:
        kk = V if K == 0 else K
        biaya = b2 + c_lapis + c_kepala * kk / V
        sel, est = [], []
        for nama in PROMPTS:
            c, t = terima(nama, pasca, eh, K)
            a = c / max(t, 1)
            est.append((1 + a) / biaya)
            sel.append("%5.1f %% -> %.2f x     " % (100 * a, est[-1]))
        med = statistics.median(est)
        hasil_k[K] = med
        print("  %-8s" % ("penuh" if K == 0 else K) + "".join(sel) + "%.2f x" % med)

    k_best = max(hasil_k, key=hasil_k.get)
    lulus = hasil_k[k_best] >= 1.25
    print("\nTerbaik: K %s, median perkiraan %.2f x -> %s" % ("penuh" if k_best == 0 else k_best, hasil_k[k_best],
          "LULUS patokan 1.25 x: lanjut ke engine" if lulus else "TIDAK LULUS patokan 1.25 x: MTP 0.8B ditunda"))
    print("Catatan: perkiraan, bukan ukuran engine. Biaya kepala dan lapis diukur ulang sebelum kernel ditulis.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
