#!/usr/bin/env python3
"""Vision from a .kisi4: the same image and prompt give the same tokens as from the MLX folder it was converted from.

  python3 scripts/cek_kisi_vision.py --folder ~/models/Qwen4-35B-A3B-4bit --kisi ~/models/Qwen4-35B-A3B-kisi-4bit.kisi4 \
      [--ref NAMA] [--n 48]

Both run on build/bihaba-kisi with --vision-gen (greedy, no speculation). The prompt comes from
~/bihaba-acuan/vision/<NAMA>/ref.json (input_ids with the image pad tokens, made by scripts/acuan_vision.py; default:
the folder name) and the image is ~/bihaba-acuan/vision/uji.png. Pass when every generated token matches.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def run(model: Path, img: Path, ids_file: Path, n: int, extra: list[str]) -> tuple[list[int] | None, str, str]:
    env = dict(os.environ, BIHABA_SHADER_DIR=str(REPO / "build"))
    r = subprocess.run([str(REPO / "build" / "bihaba-kisi"), str(model), "--vision-gen", str(img), str(ids_file), str(n),
                        *extra], capture_output=True, text=True, env=env)
    out = r.stdout + r.stderr
    line = next((x for x in out.splitlines() if x.startswith("▸ vision-gen ids:")), None)
    info = next((x for x in out.splitlines() if x.startswith("▸ vision-gen:")), "")
    if line is None:
        return None, info, "\n".join(out.splitlines()[-15:])
    return [int(t) for t in line.split(":", 1)[1].split()], info, ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--kisi", required=True)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--n", type=int, default=48)
    a, extra = ap.parse_known_args()
    folder, kisi = Path(a.folder).expanduser(), Path(a.kisi).expanduser()
    vdir = Path.home() / "bihaba-acuan" / "vision"
    ref_path = vdir / (a.ref or folder.name) / "ref.json"
    if not ref_path.exists():
        print(f"✗ tidak ada acuan prompt bergambar: {ref_path}")
        return 1
    ref = json.loads(ref_path.read_text())
    ids_file = Path("/tmp/bihaba_kisi_vision_ids.txt")
    ids_file.write_text(" ".join(str(i) for i in ref["input_ids"]))
    if len(ref["input_ids"]) + a.n + 64 > 4096 and "--max-seq" not in extra:
        extra += ["--max-seq", str(len(ref["input_ids"]) + a.n + 256)]
    img = vdir / "uji.png"
    print(f"▸ {folder.name} (folder) vs {kisi.name} (.kisi4), bihaba-kisi --vision-gen, prompt {len(ref['input_ids'])} "
          f"token dari {ref_path.parent.name}, {a.n} token")
    res = {}
    for label, model in (("folder", folder), (".kisi4", kisi)):
        toks, info, err = run(model, img, ids_file, a.n, list(extra))
        if toks is None:
            print(f"✗ {label} gagal:\n{err}")
            return 1
        vit = re.search(r"ViT (\d+) ms", info)
        dec = re.search(r"decode ([\d.]+) tok/s", info)
        print(f"  {label:7s} {len(toks)} token; ViT {vit.group(1) if vit else '?'} ms, decode "
              f"{dec.group(1) if dec else '?'} tok/s")
        res[label] = toks
    a_, b_ = res["folder"], res[".kisi4"]
    same = 0
    while same < min(len(a_), len(b_)) and a_[same] == b_[same]:
        same += 1
    if a_ == b_:
        print(f"LULUS — the .kisi4 sees the image the same as its folder ({len(a_)}/{len(a_)} tokens identical)")
        return 0
    print(f"GAGAL — identical for {same} tokens, then folder {a_[same:same + 5]} vs .kisi4 {b_[same:same + 5]}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
