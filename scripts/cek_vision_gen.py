#!/usr/bin/env python3
"""Vision V3 end-to-end: gambar uji + prompt acuan mlx-vlm → greedy bihaba, dibandingkan dengan jawaban greedy mlx-vlm.

  python3 scripts/cek_vision_gen.py ~/models/Qwythos-9B-Claude [n_token]
Memakai ~/bihaba-acuan/vision/uji.png dan ~/bihaba-acuan/vision/<model>/ref.json (dibuat scripts/acuan_vision.py).
Butuh paket `tokenizers` (dependensi bihaba-serve) untuk men-decode token.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    mdir = Path(sys.argv[1]).expanduser()
    n = sys.argv[2] if len(sys.argv) > 2 else "48"
    vdir = Path.home() / "bihaba-acuan" / "vision"
    ref = json.loads((vdir / mdir.name / "ref.json").read_text())
    ids_file = Path("/tmp/bihaba_vision_ids.txt")
    ids_file.write_text(" ".join(str(i) for i in ref["input_ids"]))
    env = dict(os.environ, BIHABA_SHADER_DIR=str(REPO / "build"))
    r = subprocess.run([str(REPO / "build" / "bihaba-qwen35"), str(mdir), "--vision-gen", str(vdir / "uji.png"), str(ids_file), n],
                       capture_output=True, text=True, env=env)
    out = r.stdout + r.stderr
    line = next((l for l in out.splitlines() if l.startswith("▸ vision-gen ids:")), None)
    info = next((l for l in out.splitlines() if l.startswith("▸ vision-gen:")), "")
    if not line:
        print("✗ engine gagal:\n" + "\n".join(out.splitlines()[-20:]))
        return 1
    print(info)
    print(line.replace("▸ vision-gen ids:", "▸ token bihaba:"))   # dipakai uji_semua sebagai acuan regresi bihaba sendiri
    toks = [int(x) for x in line.split(":", 1)[1].split()]
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(mdir / "tokenizer.json"))
    ours = tk.decode(toks, skip_special_tokens=True)
    theirs = ref["greedy_text"]
    a, b = ours.strip(), theirs.strip()
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    print("── bihaba ──\n" + ours + "\n── mlx-vlm ──\n" + theirs)
    if a == b:
        print(f"✓ IDENTIK ({len(toks)} token)")
    elif b.startswith(a) or a.startswith(b):
        print(f"✓ identik sepanjang yang dibandingkan ({k} karakter; panjang berbeda karena batas token)")
    else:
        print(f"≠ sama {k} karakter pertama, lalu berbeda: bihaba «{a[k:k + 40]}» vs mlx-vlm «{b[k:k + 40]}»")
    return 0


if __name__ == "__main__":
    sys.exit(main())
