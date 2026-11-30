#!/usr/bin/env python3
"""Adu vision bihaba vs mlx-vlm di mesin yang sama: ViT, waktu sampai token pertama (ViT + prefill), decode.

  python3 scripts/banding_vision.py ~/models/Qwythos-9B-Claude [--vlm-python ~/vlm-env/bin/python]

Gambar: ~/bihaba-acuan/vision/uji.png (448×448 → 784 patch) dan uji_1024x768.png (dibuat sekali → 3072 patch).
- ViT: waktu terbaik dari 3 (bihaba: waktu GPU `--vision-vit`; mlx-vlm: vision_tower + mx.eval).
- TTFT: bihaba = vit_ms + prefill_ms dari daemon (giliran pertama, ViT belum di-cache);
        mlx-vlm = prompt_tokens / prompt_tps dari generate() (sudah termasuk encoder gambar).
- decode: tok/s 64 token greedy.
"""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
VDIR = Path.home() / "bihaba-acuan" / "vision"
QUESTION = "Describe this image."

MLX_CODE = r'''
import inspect, json, sys, time
import mlx.core as mx
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config, prepare_inputs
mdir, q, imgs = sys.argv[1], sys.argv[2], sys.argv[3:]
from pathlib import Path
big = Path(imgs[-1])
if not big.exists():
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (1024, 768)); px = im.load()
    for y in range(768):
        for x in range(1024):
            px[x, y] = (int(255 * x / 1023), int(255 * y / 767), 90)
    d = ImageDraw.Draw(im)
    d.ellipse((100, 100, 380, 380), fill=(230, 40, 40)); d.rectangle((560, 140, 900, 360), fill=(40, 80, 230))
    d.polygon([(250, 720), (450, 430), (650, 720)], fill=(250, 220, 40)); d.text((620, 520), "BIHABA 1024", fill=(0, 0, 0))
    im.save(big)
model, proc = load(mdir); cfg = load_config(mdir)
vt = model.vision_tower
res = {}
for img in imgs:
    prompt = apply_chat_template(proc, cfg, q, num_images=1)
    kw = {}
    if "image_token_index" in inspect.signature(prepare_inputs).parameters:
        kw["image_token_index"] = cfg.get("image_token_id")
    try:
        inp = prepare_inputs(proc, images=[img], prompts=[prompt], **kw)
    except TypeError:
        inp = prepare_inputs(proc, [img], [prompt], **kw)
    pv, grid = inp["pixel_values"], inp["image_grid_thw"]
    pv = pv.astype(vt.patch_embed.proj.weight.dtype)
    ts = []
    for _ in range(4):
        t = time.perf_counter(); o = vt(pv, grid); o = o[0] if isinstance(o, (tuple, list)) else o; mx.eval(o)
        ts.append(time.perf_counter() - t)
    gk = dict(max_tokens=64, verbose=False)
    gp = inspect.signature(generate).parameters
    if "temperature" in gp: gk["temperature"] = 0.0
    elif "temp" in gp: gk["temp"] = 0.0
    generate(model, proc, prompt, image=[img], **gk)          # pemanasan
    r = generate(model, proc, prompt, image=[img], **gk)
    res[img] = {"patches": int(pv.shape[0]), "vit_ms": 1000 * min(ts[1:]),
                "prompt_tokens": getattr(r, "prompt_tokens", None), "prompt_tps": getattr(r, "prompt_tps", None),
                "gen_tps": getattr(r, "generation_tps", None)}
print("JSON:" + json.dumps(res))
'''


def bihaba_vit(model: Path, img: Path) -> float | None:
    env = dict(os.environ, BIHABA_SHADER_DIR=str(REPO / "build"))
    best = None
    for _ in range(3):
        r = subprocess.run([str(REPO / "build" / "bihaba-qwen35"), str(model), "--vision-vit", str(img), "/tmp/bihaba_bv.f32"],
                           capture_output=True, text=True, env=env)
        m = re.search(r"ViT GPU ([\d.]+) ms", r.stdout)
        if m:
            best = min(best or 1e9, float(m.group(1)))
    return best


def main() -> int:
    args = sys.argv[1:]
    vlm_py = str(Path.home() / "vlm-env/bin/python")
    if "--vlm-python" in args:
        i = args.index("--vlm-python"); vlm_py = args[i + 1]; del args[i:i + 2]
    model = Path(args[0]).expanduser()
    imgs = [VDIR / "uji.png", VDIR / "uji_1024x768.png"]

    print("▸ mlx-vlm …", flush=True)
    r = subprocess.run([vlm_py, "-c", MLX_CODE, str(model), QUESTION, *map(str, imgs)], capture_output=True, text=True)
    line = next((l for l in r.stdout.splitlines() if l.startswith("JSON:")), None)
    if not line:
        print("✗ mlx-vlm gagal:\n" + "\n".join((r.stdout + r.stderr).splitlines()[-20:]))
        return 1
    mlx = json.loads(line[5:])

    print("▸ bihaba ViT …", flush=True)
    vit = {str(i): bihaba_vit(model, i) for i in imgs}

    print("▸ bihaba daemon …", flush=True)
    from bihaba_serve.daemon import EngineDaemon
    from bihaba_serve.detector import detect_model
    d = EngineDaemon(detect_model(model), REPO)
    full = {}
    try:
        for _ in d.stream_tokens([{"role": "user", "content": "Halo"}], max_tokens=8, temperature=0.0):
            pass                                                     # pemanasan: bobot model masuk memori
        for img in imgs:
            url = "data:image/png;base64," + base64.b64encode(img.read_bytes()).decode()
            msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": QUESTION}]}]
            st = {}
            for ev in d.stream_tokens(msgs, max_tokens=64, temperature=0.0):
                if ev.get("done"):
                    st = ev["stats"]
                if "error" in ev:
                    print("✗", ev["error"]); return 1
            full[str(img)] = st
    finally:
        d.close()

    print(f"\n{'gambar':<22}{'patch':>7}  {'ViT ms bihaba / mlx':>22}  {'TTFT ms bihaba / mlx':>22}  {'decode tok/s bihaba / mlx':>26}")
    for img in imgs:
        k = str(img); m = mlx.get(k, {}); f = full.get(k, {})
        ttft_b = (f.get("vit_ms") or 0) + (f.get("prefill_ms") or 0)
        ttft_m = 1000.0 * m["prompt_tokens"] / m["prompt_tps"] if m.get("prompt_tokens") and m.get("prompt_tps") else None
        fmt = lambda a, b: f"{a:.0f} / {b:.0f}" if a and b else f"{a or 0:.0f} / -"
        print(f"{img.name:<22}{m.get('patches', 0):>7}  {fmt(vit.get(k), m.get('vit_ms')):>22}  {fmt(ttft_b, ttft_m):>22}  "
              f"{fmt(f.get('tps'), m.get('gen_tps')):>26}")
    print("\nCatatan: TTFT mlx-vlm dihitung dari prompt_tps (termasuk encoder gambar); prompt bihaba memakai templat bihaba.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
