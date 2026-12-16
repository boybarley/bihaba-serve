#!/usr/bin/env python3
"""
Shape check for a planned KISI / Qwen3.5-style hybrid model against the Bihaba Metal engine (engines/bihaba),
BEFORE training: a shape the fast kernels cannot run means retraining later.

  python3 scripts/cek_bentuk_kisi.py RANCANGAN.json     # HF config.json (text_config is read) or the keys below
  python3 scripts/cek_bentuk_kisi.py --contoh           # prints an example (Qwen3.5-0.8B) and checks it

Keys (KISI profile names; HF names in brackets): n_layers [num_hidden_layers], attn_every [full_attention_interval],
dim [hidden_size], heads [num_attention_heads], kv_heads [num_key_value_heads], head_dim, rot_dim
[head_dim × partial_rotary_factor], nk/nv [linear_num_key_heads / linear_num_value_heads], dk/dv
[linear_key_head_dim / linear_value_head_dim], conv_k [linear_conv_kernel_dim], ffn [intermediate_size], vocab
[vocab_size], tie [tie_word_embeddings], experts/top_k/moe_ffn/shared_ffn [num_experts, num_experts_per_tok,
moe_intermediate_size, shared_expert_intermediate_size]; quantisation (not in HF config): bits, group,
quant_ab (also quantise the small DeltaNet a/b projections).

Levels: WAJIB = the engine refuses or computes wrongly; CEPAT = runs, but misses a fast kernel path.
Every rule cites the engine code it comes from. Estimates are marked as estimates. Standard library only.
"""
from __future__ import annotations

import json
import sys

CONTOH = {"n_layers": 24, "attn_every": 4, "dim": 1024, "heads": 8, "kv_heads": 2, "head_dim": 256, "rot_dim": 64,
          "nk": 16, "nv": 16, "dk": 128, "dv": 128, "conv_k": 4, "ffn": 3584, "vocab": 248320, "tie": True,
          "bits": 4, "group": 64, "quant_ab": False}


def from_hf(c: dict) -> dict:
    t = c.get("text_config", c)
    hd = int(t.get("head_dim", 0) or 0)
    rp = t.get("rope_parameters") or t.get("rope_scaling") or {}
    prf = float(rp.get("partial_rotary_factor", t.get("partial_rotary_factor", 1.0)) or 1.0)
    lt = t.get("layer_types") or []
    every = int(t.get("full_attention_interval", 0) or 0)
    if not every and lt:
        n_attn = sum(1 for x in lt if "full" in str(x))
        every = round(len(lt) / n_attn) if n_attn else 0
    return {"n_layers": int(t.get("num_hidden_layers", 0)), "attn_every": every, "dim": int(t.get("hidden_size", 0)),
            "heads": int(t.get("num_attention_heads", 0)), "kv_heads": int(t.get("num_key_value_heads", 0)),
            "head_dim": hd, "rot_dim": int(round(hd * prf)), "nk": int(t.get("linear_num_key_heads", 0)),
            "nv": int(t.get("linear_num_value_heads", 0)), "dk": int(t.get("linear_key_head_dim", 0)),
            "dv": int(t.get("linear_value_head_dim", 0)), "conv_k": int(t.get("linear_conv_kernel_dim", 0)),
            "ffn": int(t.get("intermediate_size", 0) or 0), "vocab": int(t.get("vocab_size", 0)),
            "tie": bool(c.get("tie_word_embeddings", t.get("tie_word_embeddings", False))),
            "experts": int(t.get("num_experts", 0) or 0), "top_k": int(t.get("num_experts_per_tok", 0) or 0),
            "moe_ffn": int(t.get("moe_intermediate_size", 0) or 0),
            "shared_ffn": int(t.get("shared_expert_intermediate_size", 0) or 0),
            "bits": int(c.get("bits", 4)), "group": int(c.get("group", 64)), "quant_ab": bool(c.get("quant_ab", False))}


def check(m: dict):
    out = []

    def rule(ok, level, msg, src):
        if not ok:
            out.append((level, msg, src))

    L, D = m["n_layers"], m["dim"]
    n_attn = (L // m["attn_every"]) if m.get("attn_every") else L
    n_dn = L - n_attn
    bits, g = m["bits"], m["group"]
    rule(D > 0 and D % 16 == 0, "WAJIB", f"dim {D} harus kelipatan 16", "validate_arch")
    rule(bits in (2, 3, 4, 8), "WAJIB", f"bits {bits}: kernel ada untuk 2/3/4/8 (QPACK 5/6 = tidak didukung)", "qt_from_kisi")
    rule(g in (32, 64), "WAJIB", f"group {g}: kernel ada untuk 32/64 (128 = tidak didukung)", "check_qtensor")
    for name, k in (("dim", D), ("ffn", m.get("ffn", 0)), ("moe_ffn", m.get("moe_ffn", 0)), ("shared_ffn", m.get("shared_ffn", 0)),
                    ("heads·head_dim", m["heads"] * m["head_dim"]), ("nv·dv", m["nv"] * m["dv"])):
        if k:
            rule(k % g == 0 and k % (32 if bits == 3 else 16) == 0, "WAJIB",
                 f"{name} {k} (K sebuah matriks) harus kelipatan group {g} dan 16 (32 untuk 3-bit)", "check_qtensor")
    if n_attn:
        rule(m["head_dim"] == 256, "WAJIB", f"head_dim {m['head_dim']}: kernel attention hanya hd 256", "gqa_attention_256_gated, attn_pf_flash256")
        rule(m["rot_dim"] == 64, "WAJIB", f"rot_dim {m['rot_dim']}: RoPE parsial hanya 64", "validate_arch")
        rule(m["kv_heads"] > 0 and m["heads"] % m["kv_heads"] == 0, "WAJIB", "heads harus kelipatan kv_heads", "validate_arch")
        if m["kv_heads"] > 0 and m["heads"] % m["kv_heads"] == 0:
            rule((m["heads"] // m["kv_heads"]) % 2 == 0, "CEPAT",
                 f"rasio GQA {m['heads'] // m['kv_heads']} ganjil: attention split-G (decode konteks panjang) tidak dipakai", "pso_attn_split_g")
    if n_dn:
        rule(m["dk"] == 128, "WAJIB", f"dk {m['dk']}: kepala key DeltaNet hanya 128", "validate_arch")
        rule(1 <= m["dv"] <= 128, "WAJIB", f"dv {m['dv']}: kepala value DeltaNet 1…128", "validate_arch")
        rule(m["nk"] > 0 and m["nv"] % m["nk"] == 0, "WAJIB", "nv harus kelipatan nk", "validate_arch")
        rule(m["conv_k"] == 4, "WAJIB", f"conv_k {m['conv_k']}: konvolusi kausal hanya 4", "validate_arch")
        rule(D % 64 == 0, "CEPAT", f"dim {D} bukan kelipatan 64: proyeksi masuk DeltaNet tanpa MMA (prefill lebih lambat)", "enc_dn_inproj")
        rule(bits == 4, "CEPAT", f"{bits}-bit: proyeksi masuk DeltaNet terfusi (qkv+z+a+b satu kernel) hanya ada untuk 4-bit", "enc_dn_inproj")
        rule(bits != 4 or m.get("quant_ab", False), "CEPAT",
             "a/b DeltaNet tidak dikuantisasi: jalur terfusi 4-bit butuh qkv, z, a dan b semua 4-bit grup sama", "enc_dn_inproj")
    if n_attn:
        rule(bits == 4, "CEPAT", f"{bits}-bit: proyeksi q/k/v terfusi hanya ada untuk 4-bit", "pso_full_qkv4_m1w")
    for name in ("ffn", "moe_ffn"):
        k = m.get(name, 0)
        if k:
            rule(k % 64 == 0, "CEPAT", f"{name} {k} bukan kelipatan 64: GEMM prefill tanpa MMA", "enc_swiglu (mma_ok)")
    if m.get("experts"):
        e, tk = m["experts"], m["top_k"]
        rule(e <= 256 and 1 <= tk <= min(16, e), "WAJIB", f"MoE: experts ≤ 256 dan 1 ≤ top_k ≤ 16 (ini {e}, {tk})", "validate_arch")
        rule(bits in (2, 3, 4), "WAJIB", f"MoE: expert hanya 2/3/4-bit (ini {bits})", "validate_arch")
    rule(m.get("tie", False), "CEPAT", "tie = 0: kepala output terpisah menambah satu matriks vocab × dim", "berkas/memori")
    return out, n_attn, n_dn


def estimate(m: dict, n_attn: int, n_dn: int):
    """Bytes read per decoded token and session state; ESTIMATES, not measurements."""
    D, b, g = m["dim"], m["bits"], m["group"]
    per_w = b / 8 + 4 / g                                    # weight + f16 scale + f16 bias per group
    attn = D * (m["heads"] * m["head_dim"] * 2 + 2 * m["kv_heads"] * m["head_dim"]) + m["heads"] * m["head_dim"] * D
    qkv = (2 * m["nk"] * m["dk"] + m["nv"] * m["dv"]) * D
    dn = qkv + 2 * m["nv"] * m["dv"] * D                     # qkv, z, out
    ab = 2 * m["nv"] * D
    if m.get("experts"):
        ffn = 3 * D * (m["top_k"] * m["moe_ffn"] + m.get("shared_ffn", 0)) + m["experts"] * D
    else:
        ffn = 3 * D * m["ffn"]
    head = m["vocab"] * D
    q_bytes = (n_attn * attn + n_dn * dn + m["n_layers"] * ffn + head) * per_w
    ab_bytes = n_dn * ab * (per_w if m.get("quant_ab") else 2)
    tot = q_bytes + ab_bytes
    kv_tok = n_attn * 2 * m["kv_heads"] * m["head_dim"] * 2   # K and V, f16
    dn_state = n_dn * (m["nv"] * m["dk"] * m["dv"] * 4 + (m["conv_k"] - 1) * qkv // D * 2)
    return {"decode_bytes_GB": tot / 1e9, "head_share": head * per_w / tot, "kv_per_token_KB": kv_tok / 1024,
            "deltanet_state_MB": dn_state / 2**20, "layers": m["n_layers"]}


def main(argv):
    if len(argv) > 1 and argv[1] == "--contoh":
        m = dict(CONTOH)
        print("contoh (Qwen3.5-0.8B, QPACK 4-bit grup 64 seperti konverter KISI 0.2):")
        print(json.dumps(m))
    elif len(argv) > 1:
        c = json.load(open(argv[1]))
        m = from_hf(c) if ("hidden_size" in c or "text_config" in c) else {**CONTOH, **c}
    else:
        print(__doc__)
        return 2
    issues, n_attn, n_dn = check(m)
    print(f"▸ {m['n_layers']} lapis ({n_dn} DeltaNet, {n_attn} attention), dim {m['dim']}, {m['bits']}-bit grup {m['group']}")
    for lv, msg, src in sorted(issues, key=lambda x: x[0] != "WAJIB"):
        print(f"  {lv:5}  {msg}   [{src}]")
    e = estimate(m, n_attn, n_dn)
    print(f"  perkiraan: {e['decode_bytes_GB']:.2f} GB dibaca per token decode (kepala output {e['head_share'] * 100:.0f}%), "
          f"KV {e['kv_per_token_KB']:.1f} KB/token, state DeltaNet tetap {e['deltanet_state_MB']:.1f} MB")
    wajib = sum(1 for x in issues if x[0] == "WAJIB")
    print("TIDAK BISA JALAN di engine Bihaba" if wajib else
          ("BISA JALAN, jalur cepat lengkap" if not issues else f"BISA JALAN, {len(issues)} catatan kecepatan"))
    return 1 if wajib else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
