#!/usr/bin/env python3
"""Ukur tingkat penerimaan draft MTP Qwen4 secara offline (mlx-lm), sebelum ada kernel apa pun.

  ~/q4-env/bin/python scripts/ukur_mtp_q4.py ~/models/Qwen4-35B-A3B-4bit [--n 128] [--kedalaman 3]
        [--biaya "1.45,1.8,2.15"] [--draft 0.09] [--varian]

--biaya: biaya langkah verifikasi 2, 3, 4 baris relatif terhadap satu langkah decode (ukur dengan microbench engine);
--draft: biaya satu draft MTP relatif terhadap decode (1 lapisan + lm_head ≈ 1/40 + lm_head);
--varian: ulangi uji varian struktur di kedalaman 1 (hasil 1.8.5.dev7: residual e wajib — 68.5% lawan 14.8%;
          posisi RoPE t / t+1 identik karena pergeseran seragam tidak mengubah atensi relatif).

Butuh <model>/mtp/mtp.safetensors dari scripts/ambil_mtp_q4.py.

Cara ukur (teacher forcing, setara langkah verifikasi spekulatif):
  1. Tiap prompt (prosa, chat, kode) diteruskan greedy N token oleh model utama.
  2. Satu forward penuh atas prompt + keluaran memberi stream hyper-connection H[t] (sebelum mixer akhir) dan
     target[t+1] = argmax logit model utama di posisi t.
  3. MTP kedalaman 1 di posisi t: masukan H[t] dan token x[t+1] → draft untuk x[t+2].
     Kedalaman j > 1: masukan multi_hidden kedalaman j−1 dan draft j−1 (rekursif, seperti vLLM
     `num_speculative_tokens` > 1); atensinya melihat cache MTP posisi ≤ t (token benar) + entri draft sebelumnya.
  4. Draft kedalaman j diterima bila semua draft 1..j sama dengan target model utama.

Struktur MTP (vLLM qwen4_exp nvidia/mtp.py, "residual_linear_shared"):
  e  = fc_embedding(gemma_rms(embed(x[t+1])))            gemma_rms: bobot dipakai (1 + w)
  hs = fc_hidden(gemma_rms_{hc·H}(H[t]).view(hc, H))    satu fc untuk tiap stream
  h  = hs + e di tiap stream → DecoderLayer qwen_sparse_attention (attn + MoE dengan hyper-connection)
  draft = lm_head(mixer_mtp(h));  h → multi_hidden untuk kedalaman berikutnya
Dua hal yang tidak tertulis eksplisit di sumber diuji sebagai varian dan dipilih yang terbaik di kedalaman 1:
  posisi RoPE entri MTP (t atau t+1) dan penambahan e ke stream (ya/tidak).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

PROMPTS = {
    "prosa": "Tuliskan sebuah cerita pendek tentang seorang nelayan tua di pesisir Aceh yang menemukan botol "
             "berisi surat dari masa lalu. Ceritakan dengan detail suasana laut dan perasaannya.",
    "chat": "Saya ingin mulai berolahraga lari tapi sering cepat lelah dan lutut terasa sakit. Apa saja yang perlu "
            "saya perhatikan di minggu-minggu pertama, dan bagaimana cara menambah jarak dengan aman?",
    "kode": "Write a Python function that parses a CSV file of transactions (date, description, amount), groups "
            "them by month, and returns the total income and expenses per month. Include type hints and a short "
            "docstring, then show an example of calling it.",
}


def rope_manual(x: mx.array, pos: mx.array, dims: int, base: float) -> mx.array:
    """RoPE non-traditional (seperti nn.RoPE) dengan posisi per baris. x [N, heads, d], pos [N]."""
    half = dims // 2
    inv = 1.0 / (base ** (mx.arange(0, dims, 2, dtype=mx.float32) / dims))
    ang = pos.astype(mx.float32)[:, None] * inv[None, :]                    # [N, half]
    cos, sin = mx.cos(ang)[:, None, :], mx.sin(ang)[:, None, :]
    xf = x.astype(mx.float32)
    x1, x2 = xf[..., :half], xf[..., half:dims]
    return mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin, xf[..., dims:]], axis=-1)


class MTP:
    def __init__(self, model, mdir: Path):
        from mlx_lm.models.qwen4_exp.layers import DecoderLayer, GatedResidual
        a = model.args.text
        self.a, self.model = a, model
        self.hc, self.H, self.eps = a.hc_count, a.hidden_size, a.rms_norm_eps
        # lapisan atensi penuh tanpa PLE (ple_layer_ids dihitung dari 1)
        fa = [i for i, t in enumerate(a.layer_types) if t == "full_attention" and (i + 1) not in a.ple_layer_ids]
        self.layer = DecoderLayer(a, layer_idx=fa[-1])
        self.mixer = GatedResidual(a, use_combine=False)
        w = mx.load(str(mdir / "mtp" / "mtp.safetensors"))
        info = json.loads((mdir / "mtp" / "info.json").read_text())
        q = next(v for v in info["aturan"].values() if "bits" in v)
        pred = lambda p, m: hasattr(m, "to_quantized") and not p.endswith("mlp.gate")
        nn.quantize(self.layer, group_size=q["gs"], bits=q["bits"], class_predicate=pred)
        nn.quantize(self.mixer, group_size=q["gs"], bits=q["bits"], class_predicate=pred)
        lw = [(k[len("mtp.layers.0."):], v) for k, v in w.items() if k.startswith("mtp.layers.0.")]
        mw = [(k[len("mtp.hyper_connection_mixer."):], v) for k, v in w.items()
              if k.startswith("mtp.hyper_connection_mixer.")]
        self.layer.load_weights(lw, strict=True)
        self.mixer.load_weights(mw, strict=True)
        self.fc_e = w["mtp.fc_embedding.weight"]
        self.fc_h = w["mtp.fc_hidden.weight"]
        self.n_e = 1.0 + w["mtp.pre_fc_norm_embedding.weight"].astype(mx.float32)
        self.n_h = 1.0 + w["mtp.pre_fc_norm_hidden.weight"].astype(mx.float32)
        mx.eval(self.layer.parameters(), self.mixer.parameters())
        att = self.layer.self_attn
        self.att = att
        self.nh, self.nkv, self.hd = att.n_heads, att.n_kv_heads, att.head_dim
        self.rdims, self.rbase = att.rope.dims, att.rope.base
        print(f"MTP: DecoderLayer(layer_idx={fa[-1]}) {q['bits']}-bit gs {q['gs']} | heads {self.nh}/{self.nkv}×{self.hd}, "
              f"RoPE {self.rdims} dim base {self.rbase:g}")

    def masuk(self, streams: mx.array, tok: mx.array, resid: bool) -> mx.array:
        """streams [N, hc·H], tok [N] → stream awal lapisan MTP [N, hc·H]."""
        e = self.model.model.embed_tokens(tok)
        e = mx.fast.rms_norm(e.astype(mx.float32), self.n_e, self.eps) @ self.fc_e.astype(mx.float32).T
        h = mx.fast.rms_norm(streams.astype(mx.float32), self.n_h, self.eps)
        h = h.reshape(-1, self.hc, self.H) @ self.fc_h.astype(mx.float32).T
        if resid:
            h = h + e[:, None, :]
        return h.reshape(-1, self.hc * self.H).astype(mx.bfloat16)

    def qkv(self, x: mx.array, pos: mx.array):
        att, N = self.att, x.shape[0]
        q, gate = mx.split(att.q_proj(x).reshape(N, self.nh, -1), 2, axis=-1)
        q = rope_manual(att.q_norm(q), pos, self.rdims, self.rbase)
        k = rope_manual(att.k_norm(att.k_proj(x).reshape(N, self.nkv, -1)), pos, self.rdims, self.rbase)
        v = att.v_proj(x).reshape(N, self.nkv, -1).astype(mx.float32)
        return q, k, v, gate.reshape(N, -1)

    def atensi(self, q, gate, K1, V1, extra):
        """q [N, nh, d] di posisi t = baris; kunci: K1[0..t] (kausal) + entri ekstra di baris yang sama."""
        N, G = q.shape[0], self.nh // self.nkv
        qg = q.reshape(N, self.nkv, G, self.hd)
        s1 = mx.einsum("tkgd,skd->tkgs", qg, K1) * self.att.scale            # [N, kv, G, N]
        causal = mx.arange(N)[None, :] <= mx.arange(N)[:, None]
        s1 = mx.where(causal[:, None, None, :], s1, -mx.inf)
        se = [mx.einsum("tkgd,tkd->tkg", qg, Ke)[..., None] * self.att.scale for Ke, _ in extra]
        s = mx.concatenate([s1] + se, axis=-1)
        p = mx.softmax(s, axis=-1)
        out = mx.einsum("tkgs,skd->tkgd", p[..., :N], V1)
        for j, (_, Ve) in enumerate(extra):
            out = out + p[..., N + j][..., None] * Ve[:, :, None, :]
        out = out.reshape(N, -1).astype(mx.bfloat16)
        return self.att.o_proj(out * mx.sigmoid(gate))

    def lapis(self, h: mx.array, pos: mx.array, K1=None, V1=None, extra=()):
        """Satu kedalaman MTP. Tanpa K1: entri ini sendiri yang menjadi cache kausal (kedalaman 1)."""
        from mlx_lm.models.qwen4_exp.layers import _inject
        L = self.layer
        x, inj = L.attn_hyper_connection(h)
        q, k, v, gate = self.qkv(x, pos)
        if K1 is None:
            K1, V1 = k, v
            a = self.atensi(q, gate, K1, V1, ())
        else:
            a = self.atensi(q, gate, K1, V1, list(extra) + [(k, v)])
        h = _inject(h, a, inj)
        x, inj = L.mlp_hyper_connection(h)
        h = _inject(h, L.mlp(x), inj)
        logits = self.model.lm_head(self.mixer(h)) if not self.model.args.text.tie_word_embeddings \
            else self.model.model.embed_tokens.as_linear(self.mixer(h))
        return h, logits, k, v


def stream_penuh(model, ids: mx.array):
    """Forward tanpa cache: stream hyper-connection [S, hc·H] sebelum mixer, dan logit model utama [S, V]."""
    from mlx_lm.layers.attention import create_attention_mask
    from mlx_lm.layers.recurrent import create_ssm_mask
    mm = model.model
    x = ids[None]
    h = mm.embed_tokens(x)
    mask = create_attention_mask(h, cache=None)
    conv_mask = create_ssm_mask(h, cache=None)
    h = mx.tile(h, (1, 1, mm.hc))
    for layer in mm.layers:
        h = layer(h, mask=mask, conv_mask=conv_mask, cache=None, ids=x, positions=None)
    out = mm.hyper_connection_mixer(h)
    logits = model.lm_head(out) if not model.args.text.tie_word_embeddings else mm.embed_tokens.as_linear(out)
    return h[0], logits[0]


def greedy(model, ids: list[int], n: int, eos: set[int]) -> list[int]:
    cache = model.make_cache()
    lg = model(mx.array(ids)[None], cache=cache)[:, -1, :]
    out = []
    for _ in range(n):
        t = int(mx.argmax(lg.astype(mx.float32), axis=-1).item())
        out.append(t)
        if t in eos:
            break
        lg = model(mx.array([[t]]), cache=cache)[:, -1, :]
    return out


def main() -> int:
    args = sys.argv[1:]
    n, D = 128, 3
    biaya, cdraft, varian = [1.45, 1.8, 2.15], 0.09, "--varian" in args
    args = [a for a in args if a != "--varian"]
    if "--biaya" in args:
        i = args.index("--biaya"); biaya = [float(x) for x in args[i + 1].split(",")]; del args[i:i + 2]
    if "--draft" in args:
        i = args.index("--draft"); cdraft = float(args[i + 1]); del args[i:i + 2]
    if "--n" in args:
        i = args.index("--n"); n = int(args[i + 1]); del args[i:i + 2]
    if "--kedalaman" in args:
        i = args.index("--kedalaman"); D = int(args[i + 1]); del args[i:i + 2]
    if not args:
        print(__doc__)
        return 2
    mdir = Path(args[0]).expanduser()
    from mlx_lm import load
    model, tok = load(str(mdir))
    mtp = MTP(model, mdir)
    eos = set(getattr(tok, "eos_token_ids", None) or [tok.eos_token_id])

    data = []
    for nama, teks in PROMPTS.items():
        p = tok.apply_chat_template([{"role": "user", "content": teks}], add_generation_prompt=True,
                                    tokenize=True, enable_thinking=False)
        p = list(p if isinstance(p, list) else p["input_ids"])
        g = greedy(model, p, n, eos)
        ids = mx.array(p + g)
        H, lg = stream_penuh(model, ids)
        target = mx.argmax(lg.astype(mx.float32), axis=-1)             # target[t] = token t+1 menurut model
        mx.eval(H, target)
        sama = int((target[len(p) - 1:len(p) - 1 + len(g)] == mx.array(g)).sum())
        print(f"[{nama}] prompt {len(p)} + keluaran {len(g)} token | forward penuh = greedy ber-cache: {sama}/{len(g)}")
        print(f"   {tok.decode(g)[:160]!r}")
        data.append((nama, p, g, ids, H, target))

    def kedalaman1(ids, H, target, P, shift, resid):
        S = ids.shape[0]
        t = mx.arange(S - 1)
        h0 = mtp.masuk(H[:-1], ids[1:], resid)
        h1, lg1, K1, V1 = mtp.lapis(h0, t + shift)
        pr = mx.softmax(lg1.astype(mx.float32), axis=-1)
        d1 = mx.argmax(pr, axis=-1)                                    # draft untuk x[t+2]
        conf = mx.max(pr, axis=-1)                                     # keyakinan draft (untuk gating)
        kedalaman1.conf = conf
        ok = d1[: S - 1] == target[1:S]                                # target[t+1] = x[t+2]; t = 0..S-2
        lo = P - 1                                                     # mulai di token keluaran pertama
        return h1, d1, K1, V1, ok, lo

    # varian di kedalaman 1
    print("\nkedalaman 1 per varian (posisi RoPE entri MTP, e ditambahkan ke stream):")
    best, best_acc = (1, True), -1.0
    for shift in ((1, 0) if varian else ()):
        for resid in (True, False):
            tot = acc = 0
            for nama, p, g, ids, H, target in data:
                _, _, _, _, ok, lo = kedalaman1(ids, H, target, len(p), shift, resid)
                seg = ok[lo:]
                mx.eval(seg)
                acc += int(seg.sum()); tot += seg.shape[0]
            r = acc / max(tot, 1)
            print(f"   posisi t+{shift}, residual e {'ya' if resid else 'tidak'}: {100 * r:.1f}% ({acc}/{tot})")
            if r > best_acc:
                best, best_acc = (shift, resid), r
    shift, resid = best
    print(f"→ dipakai: posisi t+{shift}, residual e {'ya' if resid else 'tidak'}"
          + ("" if varian else "  (tanpa --varian: langsung struktur yang terbukti)"))

    print(f"\nrantai draft (diterima = semua draft 1..j benar), kedalaman sampai {D}:")
    ringkas = []
    for nama, p, g, ids, H, target in data:
        S = ids.shape[0]
        h, d, K1, V1, ok, lo = kedalaman1(ids, H, target, len(p), shift, resid)
        rantai = ok                       # draft kedalaman j di t dinilai terhadap target[t+j], t = 0..S-1-j
        acc = [rantai[lo:]]
        extra = []
        t = mx.arange(S - 1)
        for j in range(2, D + 1):
            hj = mtp.masuk(h, d, resid)                                # multi_hidden + draft sebelumnya
            h, lgj, kj, vj = mtp.lapis(hj, t + shift + (j - 1), K1, V1, extra)
            extra.append((kj, vj))
            d = mx.argmax(lgj.astype(mx.float32), axis=-1)             # draft untuk x[t+j+1]
            okj = d[: S - j] == target[j:S]                            # target[t+j] = x[t+j+1]
            rantai = rantai[: S - j] & okj
            acc.append(rantai[lo:])
        mx.eval(*acc)
        conf1 = kedalaman1.conf[: S - 1][lo:]
        mx.eval(conf1)
        frac = [float(a.sum()) / max(a.shape[0], 1) for a in acc]
        ringkas.append((nama, frac, acc[0].shape[0]))
        cond = [frac[0]] + [frac[j] / frac[j - 1] if frac[j - 1] > 0 else 0.0 for j in range(1, len(frac))]
        exp = [1 + sum(frac[:k]) for k in range(1, len(frac) + 1)]
        ringkas[-1] = (nama, frac, acc[0].shape[0], acc, conf1)
        print(f"   [{nama}] P(1..j benar): " + ", ".join(f"j{j + 1} {100 * f:.1f}%" for j, f in enumerate(frac))
              + " | bersyarat: " + ", ".join(f"{100 * c:.0f}%" for c in cond)
              + " | token per langkah k=1..: " + ", ".join(f"{e:.2f}" for e in exp))
    # ── perkiraan kecepatan dengan model biaya, termasuk gating keyakinan ──
    # Tanpa gating, k draft: waktu = biaya[k-1] + k·draft, token = 1 + Σ P(1..j).
    # Gating k=1 (draft 1 dihitung selalu, diverifikasi hanya bila keyakinan ≥ τ):
    #   waktu = 1 + draft + f·(biaya[0] − 1), token = 1 + f·a  (f = porsi yang diverifikasi, a = terima di antaranya)
    print(f"\nperkiraan kecepatan relatif decode biasa (biaya verifikasi 2/3/4 baris = {biaya}, draft = {cdraft}):")
    for nama, frac, ntok, acc, conf1 in ringkas:
        row = []
        for k in range(1, min(len(frac), len(biaya)) + 1):
            tokens = 1 + sum(frac[:k])
            row.append(f"k={k} {tokens / (biaya[k - 1] + k * cdraft):.2f}×")
        a1 = acc[0].astype(mx.float32)
        gate = []
        for tau in (0.3, 0.5, 0.7, 0.8, 0.9):
            sel = (conf1 >= tau).astype(mx.float32)
            f = float(sel.mean())
            a = float((sel * a1).sum()) / max(float(sel.sum()), 1.0)
            sp = (1 + f * a) / (1 + cdraft + f * (biaya[0] - 1))
            gate.append(f"τ{tau}: {sp:.2f}× (verif {100 * f:.0f}%, terima {100 * a:.0f}%)")
        print(f"   [{nama}] tanpa gating: " + ", ".join(row))
        print(f"   [{nama}] gating k=1: " + " | ".join(gate))
    print("\n1.00× = sama dengan decode biasa. Model biaya ini perkiraan; angka pasti datang dari engine.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
