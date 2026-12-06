#!/usr/bin/env python3
"""Acuan VISION Qwen4 dari mlx-lm PR #2141 (qwen4_exp) — format sama dengan scripts/acuan_vision.py (mlx-vlm, Qwen3.5),
sehingga scripts/cek_vision_gen.py dan scripts/cek_vision.py dipakai tanpa perubahan.

  ~/q4-env/bin/python scripts/acuan_vision_q4.py ~/models/Qwen4-35B-A3B-4bit [--f32] [--n 48] [--bench]
    --bench: bf16 hangat, 3 percobaan (ViT / prefill / decode terpisah) untuk banding kecepatan; tidak menulis acuan
    --f32: skala/bias & aktivasi float32 (rujukan presisi tinggi; mlx-lm bf16 menyimpang dari f32 sesudah ±8 token)
    --panjang N: gambar di awal, lalu dokumen catatan ±N token, lalu pertanyaan tentang gambar → indexer QSA (> 2048)
                 harus memilih blok token gambar dengan posisi MRoPE. Acuan ke ~/bihaba-acuan/vision/<model>-panjang<N>/
    --paksa "ID ID ...": teacher forcing — token keluaran bihaba diumpankan ke mlx-lm; tiap langkah dicek apakah token
                 bihaba = argmax mlx-lm dan berapa selisih logitnya (beda karena hampir seri vs beda karena salah).
                 Tidak menulis acuan. Pakai bersama --f32 (dan --panjang N bila acuan panjang).

Keluaran di ~/bihaba-acuan/vision/<nama-model>/: ref.json (input_ids dengan token pad gambar sudah diperluas, grid_thw,
greedy_text/ids), vit_out.f32 (keluaran vision tower + merger, float32). Gambar uji: ~/bihaba-acuan/vision/uji.png
(dibuat oleh acuan_vision.make_image bila belum ada; 448×448 = kelipatan 32 → tanpa resize).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np


def main() -> int:
    args = sys.argv[1:]
    f32 = "--f32" in args
    bench = "--bench" in args
    args = [a for a in args if a != "--bench"]
    n = 48
    panjang = 0
    paksa = None
    if "--paksa" in args:
        i = args.index("--paksa"); paksa = [int(x) for x in args[i + 1].split()]; del args[i:i + 2]
    if "--panjang" in args:
        i = args.index("--panjang"); panjang = int(args[i + 1]); del args[i:i + 2]
    if "--n" in args:
        i = args.index("--n"); n = int(args[i + 1]); del args[i:i + 2]
    args = [a for a in args if a != "--f32"]
    if not args:
        print(__doc__)
        return 1
    mdir = Path(args[0]).expanduser()
    out = Path.home() / "bihaba-acuan" / "vision" / (mdir.name + (f"-panjang{panjang}" if panjang else ""))
    out.mkdir(parents=True, exist_ok=True)
    img_path = Path.home() / "bihaba-acuan" / "vision" / "uji.png"
    if not img_path.exists():
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from acuan_vision import make_image
        make_image(img_path)

    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.models.qwen4_exp.processor import Processor
    from PIL import Image

    model, tok = load(str(mdir))
    if f32:
        model.set_dtype(mx.float32)
    cfg = json.loads((mdir / "config.json").read_text())
    proc = Processor.from_config(cfg)
    question = "Describe this image in one short paragraph."
    content = "<|vision_start|>" + Processor.image_token + "<|vision_end|>" + question
    if panjang:   # dokumen pengisi (generator sama dengan cek_qwen4.py --panjang), pertanyaan gambar di akhir
        import random
        rng = random.Random(7)
        suku = ["ka", "ri", "mo", "ta", "lu", "se", "pa", "no", "di", "ga", "ve", "zu"]
        kota = ["Ambon", "Medan", "Kupang", "Sorong", "Padang", "Manado", "Jambi", "Palu", "Tegal", "Bima"]
        bagian, i = [], 0
        while len(tok.encode(" ".join(bagian))) < panjang:
            kode = "".join(rng.choice(suku) for _ in range(3)) + str(rng.randint(10, 99))
            bagian.append(f"Catatan {i + 1}: tim di {rng.choice(kota)} menyimpan arsip nomor {rng.randint(100, 999)} "
                          f"dengan kode akses {kode}; arsip ini diperiksa setiap {rng.randint(2, 9)} minggu sekali.")
            i += 1
        question = ("Ignore the notes above. Describe the image at the very beginning of this message in one short "
                    "paragraph, including any text written in it.")
        content = ("<|vision_start|>" + Processor.image_token + "<|vision_end|>\n\n" + " ".join(bagian)
                   + "\n\n" + question)
    msgs = [{"role": "user", "content": content}]
    try:
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    img = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
    text2, inputs = proc(text, images=[img])
    ids = tok.encode(text2, add_special_tokens=False)
    pv = inputs["pixel_values"][0]
    unit = proc.patch_size
    grid = [[1, int(pv.shape[1]) // unit, int(pv.shape[2]) // unit]]

    tower = model.model.vision_tower
    vit = tower(pv.astype(mx.float32) if f32 else pv)
    mx.eval(vit)
    if not bench:
        np.asarray(vit.astype(mx.float32)).tofile(out / "vit_out.f32")
    print("vit_out", vit.shape, "| grid_thw", grid, "| prompt", len(ids), "token")

    if bench:
        eos = set(getattr(tok, "eos_token_ids", None) or [tok.eos_token_id])
        for trial in range(4):  # percobaan 0 = pemanasan (page-in bobot, kompilasi kernel)
            ta = time.perf_counter()
            v = tower(pv); mx.eval(v)
            tb = time.perf_counter()
            h = model.embed_inputs(mx.array(ids)[None], pixel_values=[pv]); mx.eval(h)
            tc = time.perf_counter()
            cache = make_prompt_cache(model)
            lg = model(mx.array(ids)[None], cache=cache, input_embeddings=h)[:, -1, :]; mx.eval(lg)
            td = time.perf_counter()
            k = 0
            for _ in range(n - 1):
                t = int(mx.argmax(lg.astype(mx.float32), axis=-1).item())
                if t in eos:
                    break
                lg = model(mx.array([[t]]), cache=cache)[:, -1, :]; mx.eval(lg); k += 1
            te = time.perf_counter()
            tag = "pemanasan" if trial == 0 else f"percobaan {trial}"
            print(f"mlx-lm bf16 {tag}: ViT {1e3 * (tb - ta):.0f} ms | embed_inputs (ViT+embed) {1e3 * (tc - tb):.0f} ms | "
                  f"prefill LLM {1e3 * (td - tc):.0f} ms ({len(ids) / (td - tc):.0f} tok/s) | decode {k / max(te - td, 1e-9):.1f} tok/s")
        return 0

    if paksa:
        h = model.embed_inputs(mx.array(ids)[None], pixel_values=[pv])
        cache = make_prompt_cache(model)
        lg = model(mx.array(ids)[None], cache=cache, input_embeddings=h)[:, -1, :]
        setuju, beda = 0, []
        for k, t in enumerate(paksa):
            v = lg.astype(mx.float32)[0]
            o = mx.argsort(-v)[:2]; mx.eval(o, v)
            a0, a1 = int(o[0]), int(o[1])
            if t == a0:
                setuju += 1
            else:
                gap = float(v[a0]) - float(v[t])
                rank = int(mx.sum(v > v[t]).item())
                beda.append(gap)
                print(f"  langkah {k:2d}: bihaba {t} {tok.decode([t])!r} (peringkat {rank + 1}) vs mlx {a0} {tok.decode([a0])!r} "
                      f"| selisih logit {gap:.3f} (top1−top2 mlx {float(v[a0]) - float(v[a1]):.3f})")
            lg = model(mx.array([[t]]), cache=cache)[:, -1, :]
        print(f"teacher forcing: {setuju}/{len(paksa)} token bihaba = argmax mlx-lm{' f32' if f32 else ''}"
              + (f" | selisih logit di langkah beda: maks {max(beda):.3f}, rata-rata {sum(beda) / len(beda):.3f}" if beda else ""))
        return 0

    t0 = time.perf_counter()
    h = model.embed_inputs(mx.array(ids)[None], pixel_values=[pv])
    cache = make_prompt_cache(model)
    lg = model(mx.array(ids)[None], cache=cache, input_embeddings=h)[:, -1, :]
    mx.eval(lg)
    t_pf = time.perf_counter() - t0
    eos = set(getattr(tok, "eos_token_ids", None) or [tok.eos_token_id])
    outs = []
    for _ in range(n):
        t = int(mx.argmax(lg.astype(mx.float32), axis=-1).item())
        outs.append(t)
        if t in eos:
            break
        lg = model(mx.array([[t]]), cache=cache)[:, -1, :]
    text_out = tok.decode(outs)
    print(f"prefill {t_pf * 1e3:.0f} ms | greedy: {text_out!r}")
    import mlx_lm
    ref = {
        "model": mdir.name, "engine_ref": "mlx-lm qwen4_exp" + (" float32" if f32 else " bf16"),
        "mlx_lm": getattr(mlx_lm, "__version__", "?"), "mlx": mx.__version__,
        "question": question, "prompt": text,
        "input_ids": [int(x) for x in ids],
        "grid_thw": grid, "pixel_values_shape": list(pv.shape), "vit_out_shape": list(vit.shape),
        "greedy_text": text_out, "greedy_ids": outs,
    }
    (out / "ref.json").write_text(json.dumps(ref, indent=1, ensure_ascii=False))
    print("✓ acuan vision Qwen4 disimpan di", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
