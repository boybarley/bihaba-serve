#!/usr/bin/env python3
"""Dump acuan Inkling 2 Mini dari mlx-vlm untuk membangun engine lapis demi lapis.

  ~/ink-env/bin/python scripts/dump_inkling.py ~/models/Inkling-2-Mini-MLX-4bit [--prompt prosa] [--lapis 1,2,3]

Satu forward penuh (prefill tanpa cache) atas input_ids prompt dari acuan.json (scripts/acuan_inkling.py). Disimpan
di ~/bihaba-acuan/inkling/<model>/dump_<prompt>.npz, semua f32:
  ids [T]                 token masukan
  visit [49, T, D]        keadaan x yang MASUK ke tiap kunjungan lapis 0..47 (urutan 0-5, 6-17 ×3, 18-23), dan
                          indeks 48 = keluaran akhir sesudah norm (sebelum lm_head)
  logits [T, V]           logit setelah softcap (V = unpadded_vocab_size)
  lapis<i>_* (opsional --lapis i, kunjungan pertama lapis i): masukan attention, q/k/v/r setelah persiapan, keluaran
                          attention, residual setelah attn_sconv, masukan dan keluaran MoE, top-k expert dan bobotnya
Engine Bihaba dibandingkan dengan dump ini per kunjungan; satu langkah decode di posisi t harus memberi baris t yang
sama (forward kausal).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_vlm import load


def f32(a) -> np.ndarray:
    return np.array(a.astype(mx.float32))


def main() -> int:
    args = sys.argv[1:]
    d = Path(args[0]).expanduser()
    nama = args[args.index("--prompt") + 1] if "--prompt" in args else "prosa"
    lapis_list = [int(v) for v in args[args.index("--lapis") + 1].split(",")] if "--lapis" in args else []
    acuan = Path.home() / "bihaba-acuan" / "inkling" / d.name
    ids = json.loads((acuan / "acuan.json").read_text())["prompt"][nama]["input_ids"]
    model, _ = load(str(d))
    lm = model.language_model
    tm = lm.model
    keluar: dict[str, np.ndarray] = {"ids": np.array(ids, np.int32)}

    rekam: dict[int, dict[str, np.ndarray]] = {}
    if lapis_list:   # rekam bagian dalam kunjungan pertama tiap lapis yang diminta
        from mlx_vlm.models.inkling2.language import _route
        L0 = tm.layers[lapis_list[0]]
        # __call__ modul MLX diambil dari kelasnya, jadi tambalan dipasang di kelas sekali; modul dikenali lewat id
        asli_attn, asli_moe = type(L0.self_attn).__call__, type(L0.mlp).__call__
        asli_sconv = type(L0.attn_sconv).__call__
        per_attn = {id(tm.layers[i].self_attn): i for i in lapis_list}
        per_moe = {id(tm.layers[i].mlp): i for i in lapis_list}
        per_sc = {id(tm.layers[i].attn_sconv): i for i in lapis_list}
        sudah: set[tuple[str, int]] = set()

        def simpan(jenis, i, isi):
            if (jenis, i) in sudah:
                return
            sudah.add((jenis, i))
            rekam.setdefault(i, {}).update({f"lapis{i}_{k}": v for k, v in isi.items()})

        def rekam_attn(self, x, key_input=None, value_input=None, cache=None, conv_mask=None):
            out = asli_attn(self, x, key_input, value_input, cache, conv_mask)
            if id(self) in per_attn:
                simpan("attn", per_attn[id(self)], {"attn_q_in": f32(x)[0], "attn_out": f32(out)[0]})
            return out

        def buat_prep(i, asli):
            def rekam_prep(x, k, v):
                q, k2, v2, r = asli(x, k, v)
                simpan("prep", i, {"q": f32(q)[0], "k": f32(k2)[0], "v": f32(v2)[0], "r": f32(r)[0]})
                return q, k2, v2, r
            return rekam_prep

        def rekam_moe(self, x, speculative_verify=False):
            out = asli_moe(self, x, speculative_verify)
            if id(self) in per_moe:
                idx, w = _route(x, self.gate_weight, self.e_score_correction_bias, self.top_k, self.route_scale)
                # jarak skor pemilihan (sigmoid + bias) antara expert ke-k dan ke-(k+1): kecil = hampir seri
                gw = self.gate_weight
                lg = x @ (gw.T if gw.shape[-1] == x.shape[-1] else gw)
                s = mx.sigmoid(lg.astype(mx.float32)) + self.e_score_correction_bias
                s = mx.sort(s, axis=-1)
                gap = s[..., -self.top_k] - s[..., -self.top_k - 1]
                simpan("moe", per_moe[id(self)], {"moe_in": f32(x)[0], "moe_out": f32(out)[0],
                                                 "moe_idx": np.array(idx)[0].astype(np.int32),
                                                 "moe_w": f32(w)[0], "moe_gap": f32(gap)[0]})
            return out

        def rekam_sconv(self, x, cache=None, mask=None, residual=None, output_dtype=None):
            out = asli_sconv(self, x, cache, mask, residual, output_dtype)
            if id(self) in per_sc:
                simpan("sconv", per_sc[id(self)], {"residual": f32(out)[0]})
            return out

        type(L0.self_attn).__call__ = rekam_attn
        type(L0.mlp).__call__ = rekam_moe
        type(L0.attn_sconv).__call__ = rekam_sconv
        for i in lapis_list:
            at = tm.layers[i].self_attn
            at._prepare_heads = buat_prep(i, at._prepare_heads)

    x = mx.array([ids])
    n = len(tm.layer_indices)
    out = lm(x, capture_layer_ids=list(range(n + 1)))
    mx.eval(out.logits, out.hidden_states)
    keluar["visit"] = np.stack([f32(h)[0] for h in out.hidden_states])
    keluar["logits"] = f32(out.logits)[0]
    top = keluar["logits"][-1].argsort()[::-1][:5]
    print(f"▸ {nama}: {len(ids)} token, {n} kunjungan; token berikut teratas {top.tolist()}")
    if not lapis_list:
        tujuan = acuan / f"dump_{nama}.npz"
        np.savez(tujuan, **keluar)
        print(f"▸ disimpan di {tujuan}")
    for i in lapis_list:   # satu berkas per lapis: dump_<prompt>_l<i>.npz
        tujuan = acuan / f"dump_{nama}_l{i}.npz"
        np.savez(tujuan, **keluar, **rekam.get(i, {}))
        print(f"▸ lapis {i}: {len(rekam.get(i, {}))} bagian dalam, disimpan di {tujuan}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
