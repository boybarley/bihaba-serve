#!/usr/bin/env python3
"""Ambil lapisan MTP Qwen4 dari checkpoint asli Qwen, kuantisasi seperti model MLX 4-bit, simpan di subfolder model.

  ~/q4-env/bin/python scripts/ambil_mtp_q4.py ~/models/Qwen4-src ~/models/Qwen4-35B-A3B-4bit [--cek-saja]

Konversi MLX membuang semua tensor `mtp.*` (config tetap menyebut mtp_num_hidden_layers 1). Checkpoint asli
`Qwen/Qwen4-35B-A3B` menyimpannya di tiga shard terakhir; cukup unduh shard itu (lihat CHANGELOG).

Tidak ada transformasi yang ditebak. Shard asli juga berisi lapisan backbone terakhir yang ada di model MLX, jadi
skrip ini MENGKALIBRASI dulu: tiap tensor backbone di shard dibandingkan dengan pasangannya di model MLX
(didekuantisasi bila perlu) untuk menemukan aturannya — identik, +1 (norma), urutan gate/up pada expert gabungan,
transpose — dan bit/group size kuantisasi per jenis tensor. Aturan yang sama lalu dipakai untuk tensor MTP.
Tensor MTP tanpa pasangan backbone (fc_embedding, fc_hidden, pre_fc_norm_*) disimpan bf16 apa adanya, dan
info.json mencatat konvensinya (pre_fc_norm_* = GemmaRMSNorm: bobot dipakai sebagai 1 + w).

Keluaran: <model>/mtp/mtp.safetensors (nama gaya MLX di bawah awalan "mtp.") + <model>/mtp/info.json.
Struktur forward (dari implementasi vLLM qwen4_exp, untuk tahap engine):
  e = fc_embedding(gemma_norm_e(embed(t+1)));  hs = fc_hidden(gemma_norm_h(multi_hidden_t).view(hc, H))
  layer qwen_sparse_attention(hs, prev_block_output = e, prev_injection = None) → mixer.combine_and_mix
  → (sample_hidden [T, H] → lm_head bersama, multi_hidden [T, hc·H] → langkah draft berikutnya)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mlx.core as mx


def muat_index(d: Path) -> dict:
    p = d / "model.safetensors.index.json"
    if p.exists():
        return json.loads(p.read_text())["weight_map"]
    return {k: f.name for f in sorted(d.glob("*.safetensors")) for k in mx.load(str(f)).keys()}


class Toko:
    """Pembaca tensor lintas shard dengan cache per file (mx.load lazy)."""

    def __init__(self, d: Path):
        self.d, self.idx, self.cache = d, muat_index(d), {}

    def ada(self, k: str) -> bool:
        return k in self.idx

    def get(self, k: str) -> mx.array:
        f = self.idx[k]
        if f not in self.cache:
            self.cache[f] = mx.load(str(self.d / f))
        return self.cache[f][k]


def cos(a: mx.array, b: mx.array) -> float:
    if a.shape != b.shape:
        print(f"   ! bentuk beda {a.shape} vs {b.shape}")
        return float("nan")
    a, b = a.astype(mx.float32).reshape(-1), b.astype(mx.float32).reshape(-1)
    return float((a * b).sum() / (mx.sqrt((a * a).sum() * (b * b).sum()) + 1e-12))


def main() -> int:
    args = sys.argv[1:]
    cek_saja = "--cek-saja" in args
    args = [a for a in args if a != "--cek-saja"]
    if len(args) != 2:
        print(__doc__)
        return 2
    src, dst = Path(args[0]).expanduser(), Path(args[1]).expanduser()
    S, M = Toko(src), Toko(dst)
    cfg = json.loads((dst / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    H, I = tc["hidden_size"], tc.get("moe_intermediate_size")
    E = tc.get("num_experts") or tc.get("n_routed_experts")
    hc = tc.get("hc_count", 4)

    # awalan MLX: kunci "...model.embed_tokens.weight" → awalan sebelum "model."
    emb = next(k for k in M.idx if k.endswith("model.embed_tokens.weight"))
    pm = emb[: -len("model.embed_tokens.weight")]
    mtp_keys = sorted(k for k in S.idx if k.startswith("mtp.") and (src / S.idx[k]).exists())
    print(f"MLX awalan '{pm}' | H {H}, I {I}, E {E}, hc {hc} | tensor MTP di sumber: {len(mtp_keys)}")
    if not mtp_keys:
        print("✗ tidak ada tensor mtp.* di folder sumber (shard MTP belum diunduh?)")
        return 1

    def hf2mlx(k: str) -> str | None:   # nama backbone asli → nama MLX
        for a in ("model.language_model.", "language_model.model.", "model."):
            if k.startswith(a):
                return pm + "model." + k[len(a):]
        return None

    def pecah_gu(w: mx.array, urutan: str) -> tuple[mx.array, mx.array]:
        """gate_up_proj gabungan → (gate, up), masing-masing [E, I, H]."""
        if w.shape[1] == 2 * I and w.shape[2] == H:
            a, b = w[:, :I, :], w[:, I:, :]
        elif w.shape[1] == H and w.shape[2] == 2 * I:
            a, b = mx.swapaxes(w[:, :, :I], 1, 2), mx.swapaxes(w[:, :, I:], 1, 2)
        else:
            raise ValueError(f"bentuk gate_up_proj tak dikenal {w.shape}")
        return (a, b) if urutan == "gate_up" else (b, a)

    def tegakkan_down(w: mx.array) -> mx.array:   # → [E, H, I]
        if w.shape[1] == H and w.shape[2] == I:
            return w
        if w.shape[1] == I and w.shape[2] == H:
            return mx.swapaxes(w, 1, 2)
        raise ValueError(f"bentuk down_proj tak dikenal {w.shape}")

    def gabung_inject(w: mx.array, inj: mx.array) -> mx.array:
        """input_mix_weight_down [lr, hc·H] + block_inject_weight → [lr + hc, hc·H] (urutan engine: low-rank lalu inject)."""
        if inj.ndim == 2 and inj.shape[1] == w.shape[1]:
            return mx.concatenate([w, inj.astype(w.dtype)], axis=0)
        if inj.ndim == 2 and inj.shape[0] == w.shape[1]:
            return mx.concatenate([w, mx.swapaxes(inj, 0, 1).astype(w.dtype)], axis=0)
        raise ValueError(f"bentuk block_inject_weight tak dikenal {inj.shape} untuk down {w.shape}")

    def dequant(k_mlx_w: str) -> tuple[mx.array, int, int] | None:
        base = k_mlx_w[: -len(".weight")]
        if not M.ada(base + ".scales"):
            return None
        w, s, b = M.get(k_mlx_w), M.get(base + ".scales"), M.get(base + ".biases")
        gs_guess = None
        for bits in (4, 8, 6, 5, 3, 2):
            ind = w.shape[-1] * 32 // bits
            if ind % s.shape[-1] == 0:
                gs = ind // s.shape[-1]
                if gs in (32, 64, 128):
                    gs_guess = (bits, gs)
                    break
        if gs_guess is None:
            raise ValueError(f"bit/group tak terbaca untuk {base}")
        bits, gs = gs_guess
        return mx.dequantize(w, s, b, group_size=gs, bits=bits), bits, gs

    # ── kalibrasi dari tensor backbone yang ada di shard sumber ──
    aturan: dict[str, dict] = {}   # akhiran nama (setelah layers.N.) → {"geser": 0/1, "bits", "gs", "sdt"}
    urutan_gu = None
    ada_file = {f for f in set(S.idx.values()) if (src / f).exists()}
    backbone = [k for k in S.idx if not k.startswith("mtp.") and ".layers." in k and "visual" not in k
                and S.idx[k] in ada_file]
    sufiks_mtp = {k.split("layers.0.", 1)[1] if "layers.0." in k else k[len("mtp."):] for k in mtp_keys}
    dicek = 0
    for k in sorted(backbone):
        suf = k.split(".layers.", 1)[1].split(".", 1)[1]
        if suf not in sufiks_mtp or suf in aturan:
            continue
        km = hf2mlx(k)
        if km is None:
            continue
        w = S.get(k)
        if suf == "mlp.experts.gate_up_proj":
            kg = km.replace("mlp.experts.gate_up_proj", "mlp.switch_mlp.gate_proj.weight")
            if not M.ada(kg):
                continue
            dg = dequant(kg)
            for ur in ("gate_up", "up_gate"):
                g, _ = pecah_gu(w, ur)
                c = cos(g, dg[0])
                print(f"   kalibrasi {suf} urutan {ur}: cos {c:.5f}")
                if c > 0.99:
                    urutan_gu = ur
            aturan[suf] = {"bits": dg[1], "gs": dg[2], "sdt": str(M.get(kg[:-7] + ".scales").dtype)}
            dicek += 1
            continue
        if suf == "mlp.experts.down_proj":
            kd = km.replace("mlp.experts.down_proj", "mlp.switch_mlp.down_proj.weight")
            if not M.ada(kd):
                continue
            dd = dequant(kd)
            c = cos(tegakkan_down(w), dd[0])
            print(f"   kalibrasi {suf}: cos {c:.5f}")
            aturan[suf] = {"bits": dd[1], "gs": dd[2], "sdt": str(M.get(kd[:-7] + ".scales").dtype), "cos": c}
            dicek += 1
            continue
        kw = km if km.endswith(".weight") else km + ".weight"
        if not M.ada(kw):
            continue
        dq = dequant(kw)
        if dq is None:   # tidak dikuantisasi: cari identik atau +1
            m = M.get(kw)
            if m.shape != w.shape:
                print(f"   ! {suf}: bentuk beda {w.shape} vs MLX {m.shape}")
                continue
            d0 = float(mx.abs(m.astype(mx.float32) - w.astype(mx.float32)).max())
            d1 = float(mx.abs(m.astype(mx.float32) - (w.astype(mx.float32) + 1.0)).max())
            geser = 1 if d1 < d0 else 0
            aturan[suf] = {"geser": geser, "dtype": str(m.dtype)}
            print(f"   kalibrasi {suf}: {'+1' if geser else 'identik'} (maks |Δ| {min(d0, d1):.2e}), dtype {m.dtype}")
        else:
            gab = False
            if dq[0].shape != w.shape and suf.endswith("input_mix_weight_down.weight"):
                ki = k.replace("input_mix_weight_down.weight", "block_inject_weight.weight")
                if S.ada(ki) and S.idx[ki] in ada_file:
                    w = gabung_inject(w, S.get(ki))
                    gab = True
                    aturan[suf.replace("input_mix_weight_down.weight", "block_inject_weight.weight")] = {"digabung_ke": suf}
            if dq[0].shape != w.shape:
                print(f"   ! {suf}: bentuk beda {w.shape} vs MLX {dq[0].shape} — dilewati")
                continue
            c = cos(w, dq[0])
            aturan[suf] = {"bits": dq[1], "gs": dq[2], "sdt": str(M.get(kw[:-7] + ".scales").dtype), "cos": c}
            if gab:
                aturan[suf]["gabung_inject"] = True
                ni = w.shape[0] - S.get(k).shape[0]
                c_inj = cos(w[-ni:], dq[0][-ni:])
                aturan[suf]["cos_inject"] = c_inj
            print(f"   kalibrasi {suf}: kuantisasi {dq[1]}-bit gs {dq[2]}, cos {c:.5f}"
                  + (f" (block_inject digabung di akhir, cos baris inject {aturan[suf]['cos_inject']:.5f})" if gab else ""))
        dicek += 1
    # mixer akhir backbone ↔ mixer MTP
    for k in sorted(S.idx):
        if k.startswith(("model.language_model.hyper_connection_mixer.", "model.hyper_connection_mixer.")):
            suf = "hyper_connection_mixer." + k.split("hyper_connection_mixer.", 1)[1]
            km = pm + "model." + suf
            kw = km if km.endswith(".weight") else km + ".weight"
            if M.ada(kw):
                dq = dequant(kw)
                if dq is None:
                    m, w = M.get(kw), S.get(k)
                    d0 = float(mx.abs(m.astype(mx.float32) - w.astype(mx.float32)).max())
                    d1 = float(mx.abs(m.astype(mx.float32) - (w.astype(mx.float32) + 1.0)).max())
                    aturan[suf] = {"geser": 1 if d1 < d0 else 0, "dtype": str(m.dtype)}
                else:
                    aturan[suf] = {"bits": dq[1], "gs": dq[2], "sdt": str(M.get(kw[:-7] + ".scales").dtype),
                                   "cos": cos(S.get(k), dq[0])}
                print(f"   kalibrasi {suf}: {aturan[suf]}")
    print(f"kalibrasi: {dicek} jenis tensor backbone dicocokkan | urutan gate/up: {urutan_gu}")

    kurang = [s for s in sufiks_mtp if s not in aturan and not s.startswith(("fc_", "pre_fc_norm"))]
    if kurang:
        print("✗ tensor MTP tanpa aturan terkalibrasi:", kurang)
        perlu = set()
        for suf in kurang:   # shard yang memuat pasangan backbone (lapisan tertinggi) untuk tiap akhiran
            cand = sorted((int(k.split(".layers.", 1)[1].split(".", 1)[0]) if ".layers." in k else -1, v)
                          for k, v in S.idx.items() if not k.startswith("mtp.") and k.endswith("." + suf))
            if cand:
                perlu.add(cand[-1][1])
        print("  unduh juga:", " ".join(sorted(perlu)) or "?")
        return 1
    if any(s.startswith("mlp.experts.gate_up") for s in sufiks_mtp) and urutan_gu is None:
        print("✗ urutan gate/up expert tidak terkalibrasi (cos < 0.99 untuk kedua urutan)")
        return 1
    if cek_saja:
        print("✓ kalibrasi lengkap (--cek-saja: tidak menulis)")
        return 0

    # ── konversi tensor MTP ──
    dt = {"mlx.core.bfloat16": mx.bfloat16, "mlx.core.float16": mx.float16, "mlx.core.float32": mx.float32,
          "bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}

    def tulis_q(out: dict, nama: str, w: mx.array, a: dict):
        wq, s, b = mx.quantize(w.astype(mx.float32), group_size=a["gs"], bits=a["bits"])
        sd = dt.get(a["sdt"], mx.bfloat16)
        out[nama + ".weight"], out[nama + ".scales"], out[nama + ".biases"] = wq, s.astype(sd), b.astype(sd)

    out: dict[str, mx.array] = {}
    for k in mtp_keys:
        suf = k.split("layers.0.", 1)[1] if "layers.0." in k else k[len("mtp."):]
        w = S.get(k)
        base = "mtp." + ("layers.0." if "layers.0." in k else "")
        if suf == "mlp.experts.gate_up_proj":
            g, u = pecah_gu(w, urutan_gu)
            tulis_q(out, base + "mlp.switch_mlp.gate_proj", g, aturan[suf])
            tulis_q(out, base + "mlp.switch_mlp.up_proj", u, aturan[suf])
        elif suf == "mlp.experts.down_proj":
            tulis_q(out, base + "mlp.switch_mlp.down_proj", tegakkan_down(w), aturan[suf])
        elif suf.startswith(("fc_", "pre_fc_norm")):
            out[k] = w.astype(mx.bfloat16)   # tanpa pasangan backbone: apa adanya (lihat info.json)
        elif "digabung_ke" in aturan.get(suf, {}):
            continue   # sudah ikut di input_mix_weight_down
        else:
            if aturan[suf].get("gabung_inject"):
                w = gabung_inject(w, S.get(k.replace("input_mix_weight_down.weight", "block_inject_weight.weight")))
            a = aturan[suf]
            nama = base + suf[: -len(".weight")] if suf.endswith(".weight") else base + suf
            if "bits" in a:
                tulis_q(out, nama, w, a)
            else:
                v = w.astype(mx.float32) + (1.0 if a.get("geser") else 0.0)
                out[nama + ".weight"] = v.astype(dt.get(a["dtype"], mx.bfloat16))
    od = dst / "mtp"
    od.mkdir(exist_ok=True)
    mx.save_safetensors(str(od / "mtp.safetensors"), out, metadata={"format": "mlx"})
    info = {"sumber": str(src), "awalan_mlx": pm, "urutan_gate_up": urutan_gu, "aturan": aturan,
            "pre_fc_norm": "GemmaRMSNorm, bobot mentah: dipakai sebagai (1 + w); pre_fc_norm_hidden berdimensi hc·H",
            "fc": "bf16 apa adanya: fc_embedding [H,H] pada embedding token t+1, fc_hidden [H,H] dibagi ke tiap stream",
            "mixer": "hyper_connection_mixer tanpa block_inject (use_combine=False di vLLM)",
            "n_tensor": len(out)}
    (od / "info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    nbytes = sum(v.nbytes for v in out.values())
    print(f"✓ {len(out)} tensor ({nbytes / 2**30:.2f} GiB) → {od / 'mtp.safetensors'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
