#!/usr/bin/env python3
"""Dump acuan Inkling 2 Mini dari mlx-vlm untuk membangun engine lapis demi lapis.

  ~/ink-env/bin/python scripts/dump_inkling.py ~/models/Inkling-2-Mini-MLX-4bit [--prompt prosa] [--lapis 2]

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
    lapis = int(args[args.index("--lapis") + 1]) if "--lapis" in args else None
    acuan = Path.home() / "bihaba-acuan" / "inkling" / d.name
    ids = json.loads((acuan / "acuan.json").read_text())["prompt"][nama]["input_ids"]
    model, _ = load(str(d))
    lm = model.language_model
    tm = lm.model
    keluar: dict[str, np.ndarray] = {"ids": np.array(ids, np.int32)}

    if lapis is not None:   # rekam bagian dalam kunjungan pertama lapis itu
        layer = tm.layers[lapis]
        attn, moe = layer.self_attn, layer.mlp
        # __call__ modul MLX diambil dari kelasnya, jadi tambalan dipasang di kelas dan hanya merekam bila self adalah
        # modul lapis yang diminta (kelas yang sama dipakai semua lapis)
        sc = layer.attn_sconv
        asli_attn, asli_moe, asli_sconv = type(attn).__call__, type(moe).__call__, type(sc).__call__
        asli_prep = attn._prepare_heads
        sudah = {"attn": False, "prep": False, "moe": False, "sconv": False}

        def rekam_attn(self, x, key_input=None, value_input=None, cache=None, conv_mask=None):
            out = asli_attn(self, x, key_input, value_input, cache, conv_mask)
            if self is attn and not sudah["attn"]:
                sudah["attn"] = True
                keluar[f"lapis{lapis}_attn_q_in"] = f32(x)[0]
                keluar[f"lapis{lapis}_attn_k_in"] = f32(x if key_input is None else key_input)[0]
                keluar[f"lapis{lapis}_attn_v_in"] = f32(x if value_input is None else value_input)[0]
                keluar[f"lapis{lapis}_attn_out"] = f32(out)[0]
            return out

        def rekam_prep(x, k, v):
            q, k2, v2, r = asli_prep(x, k, v)
            if not sudah["prep"]:
                sudah["prep"] = True
                for n_, a in (("q", q), ("k", k2), ("v", v2), ("r", r)):
                    keluar[f"lapis{lapis}_{n_}"] = f32(a)[0]
            return q, k2, v2, r

        def rekam_moe(self, x, speculative_verify=False):
            from mlx_vlm.models.inkling2.language import _route
            out = asli_moe(self, x, speculative_verify)
            if self is moe and not sudah["moe"]:
                sudah["moe"] = True
                idx, w = _route(x, moe.gate_weight, moe.e_score_correction_bias, moe.top_k, moe.route_scale)
                keluar[f"lapis{lapis}_moe_in"] = f32(x)[0]
                keluar[f"lapis{lapis}_moe_out"] = f32(out)[0]
                keluar[f"lapis{lapis}_moe_idx"] = np.array(idx)[0].astype(np.int32)
                keluar[f"lapis{lapis}_moe_w"] = f32(w)[0]
            return out

        def rekam_sconv(self, x, cache=None, mask=None, residual=None, output_dtype=None):
            out = asli_sconv(self, x, cache, mask, residual, output_dtype)
            if self is sc and not sudah["sconv"]:
                sudah["sconv"] = True
                keluar[f"lapis{lapis}_residual"] = f32(out)[0]
            return out

        type(attn).__call__ = rekam_attn
        attn._prepare_heads = rekam_prep
        type(moe).__call__ = rekam_moe
        type(sc).__call__ = rekam_sconv

    x = mx.array([ids])
    n = len(tm.layer_indices)
    out = lm(x, capture_layer_ids=list(range(n + 1)))
    mx.eval(out.logits, out.hidden_states)
    keluar["visit"] = np.stack([f32(h)[0] for h in out.hidden_states])
    keluar["logits"] = f32(out.logits)[0]
    tujuan = acuan / f"dump_{nama}.npz"
    np.savez(tujuan, **keluar)
    top = keluar["logits"][-1].argsort()[::-1][:5]
    print(f"▸ {nama}: {len(ids)} token, {n} kunjungan; token berikut teratas {top.tolist()}")
    for k in sorted(keluar):
        print(f"  {k:24s} {keluar[k].shape} {keluar[k].dtype}")
    print(f"▸ disimpan di {tujuan}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
