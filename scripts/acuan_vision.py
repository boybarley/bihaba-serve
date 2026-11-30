#!/usr/bin/env python3
"""Acuan emas VISION dari mlx-vlm (Qwen3.5 / Qwen3.5-MoE) — dipakai untuk memverifikasi implementasi bihaba tahap demi tahap.

Jalankan di lingkungan mlx-vlm TERPISAH (agar mlx-lm untuk banding_mlx tidak ikut berubah versi):
  ~/mlx-env/bin/python -m venv ~/vlm-env && ~/vlm-env/bin/pip install -U mlx-vlm
  ~/vlm-env/bin/python scripts/acuan_vision.py ~/models/Qwythos-9B-Claude

Keluaran di ~/bihaba-acuan/vision/<nama-model>/:
  uji.png            gambar uji sintetis deterministik (448×448: gradien + bentuk + teks), dibuat sekali
  ref.json           grid_thw, bentuk tensor, input_ids prompt, token & teks greedy 48 token, versi pustaka
  pixel_values.f32   masukan ViT setelah preprocessing (float32 mentah, urutan C)
  vit_out.f32        keluaran vision tower + merger (embedding gambar untuk decoder, float32 mentah)
"""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np


def make_image(path: Path) -> None:
    from PIL import Image, ImageDraw
    W = H = 448
    img = Image.new("RGB", (W, H))
    px = img.load()
    for y in range(H):
        for x in range(W):
            px[x, y] = (int(255 * x / (W - 1)), int(255 * y / (H - 1)), 128)
    d = ImageDraw.Draw(img)
    d.ellipse((60, 60, 200, 200), fill=(220, 30, 30))          # lingkaran merah
    d.rectangle((250, 80, 400, 180), fill=(30, 60, 220))         # persegi panjang biru
    d.polygon([(120, 400), (220, 250), (320, 400)], fill=(250, 220, 40))   # segitiga kuning
    d.text((260, 300), "BIHABA 42", fill=(0, 0, 0))
    img.save(path)


def to_np(a) -> np.ndarray:
    return np.array(a.astype(mx.float32))


def main() -> int:
    mdir = Path(sys.argv[1]).expanduser()
    out = Path.home() / "bihaba-acuan" / "vision" / mdir.name
    out.mkdir(parents=True, exist_ok=True)
    img_path = Path.home() / "bihaba-acuan" / "vision" / "uji.png"
    if not img_path.exists():
        make_image(img_path)

    import mlx_vlm
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config, prepare_inputs

    model, processor = load(str(mdir))
    config = load_config(str(mdir))
    question = "Describe this image in one short paragraph."
    prompt = apply_chat_template(processor, config, question, num_images=1)

    # ── masukan model (API prepare_inputs berbeda antar versi → panggil sesuai tanda tangan) ──
    sig = inspect.signature(prepare_inputs).parameters
    kw = {}
    if "image_token_index" in sig:
        kw["image_token_index"] = config.get("image_token_id") or config.get("image_token_index")
    try:
        inputs = prepare_inputs(processor, images=[str(img_path)], prompts=[prompt], **kw)
    except TypeError:
        inputs = prepare_inputs(processor, [str(img_path)], [prompt], **kw)
    if not isinstance(inputs, dict):
        inputs = dict(inputs)
    print("kunci masukan:", sorted(inputs.keys()))
    pv = inputs["pixel_values"]
    grid = inputs.get("image_grid_thw")
    ids = inputs["input_ids"]
    print("pixel_values", pv.shape, pv.dtype, "| grid_thw", None if grid is None else np.array(grid).tolist(),
          "| input_ids", ids.shape)

    # ── vision tower (nama atribut dicoba berurutan) ──
    vt = None
    for nm in ("vision_tower", "visual", "vision_model"):
        if hasattr(model, nm):
            vt = getattr(model, nm); vt_name = nm; break
    if vt is None:
        print("vision tower tidak ditemukan; atribut model:", [a for a in dir(model) if not a.startswith("_")][:60])
        return 1
    vsig = inspect.signature(vt.__call__).parameters
    print(f"model.{vt_name}(...) parameter:", list(vsig.keys()))
    res = vt(pv, grid) if len(vsig) >= 2 else vt(pv)
    if isinstance(res, (tuple, list)):
        print("keluaran vision tower berupa tuple, panjang", len(res), "→ elemen 0 dipakai")
        res = res[0]
    mx.eval(res)
    print("vit_out", res.shape, res.dtype)
    to_np(pv).tofile(out / "pixel_values.f32")
    to_np(res).tofile(out / "vit_out.f32")

    # ── greedy 48 token ──
    gkw = dict(max_tokens=48, verbose=False)
    gsig = inspect.signature(generate).parameters
    if "temperature" in gsig: gkw["temperature"] = 0.0
    elif "temp" in gsig: gkw["temp"] = 0.0
    r = generate(model, processor, prompt, image=[str(img_path)], **gkw)
    text = getattr(r, "text", r)
    print("greedy:", text)

    ref = {
        "model": mdir.name,
        "mlx_vlm": getattr(mlx_vlm, "__version__", "?"), "mlx": mx.__version__,
        "question": question, "prompt": prompt,
        "input_ids": np.array(ids).reshape(-1).tolist(),
        "grid_thw": None if grid is None else np.array(grid).tolist(),
        "pixel_values_shape": list(pv.shape), "vit_out_shape": list(res.shape),
        "vit_out_stats": {"mean": float(to_np(res).mean()), "std": float(to_np(res).std()),
                          "first8": to_np(res).reshape(-1)[:8].tolist()},
        "greedy_text": text,
    }
    (out / "ref.json").write_text(json.dumps(ref, indent=1, ensure_ascii=False))
    print("✓ acuan vision disimpan di", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
