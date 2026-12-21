#!/usr/bin/env python3
"""Bandingkan engine bihaba-inkling dengan acuan mlx-vlm.

  python3 scripts/cek_inkling.py ~/models/Inkling-2-Mini-MLX-4bit [--prompt prosa] [--n 64]

1. Keadaan per kunjungan: engine dijalankan dengan --dump atas input_ids prompt (token satu per satu) dan
   dibandingkan dengan ~/bihaba-acuan/inkling/<model>/dump_<prompt>.npz (scripts/dump_inkling.py): kosinus dan
   selisih relatif per kunjungan, untuk tiap posisi. Kunjungan pertama yang menyimpang ditunjukkan.
2. Greedy: token engine dibandingkan dengan token mlx-vlm di acuan.json (scripts/acuan_inkling.py), dan kecepatan
   decode dengan decode median mlx-vlm.
3. --dalam V (V = kunjungan 0-17 atau 42-47): bagian dalam kunjungan itu dibandingkan dengan kunci lapis<i>_* dump
   (dump_<prompt>_l<lapis>.npz, dibuat dump_inkling.py --lapis): masukan attention, q/k/v/r, keluaran attention,
   residual, masukan dan keluaran MoE, expert terpilih dan bobotnya. Posisi dengan set expert berbeda dinilai dari
   jarak skor expert ke-8 dan ke-9 di acuan: < 1e-3 = hampir seri (selisih pembulatan wajar), selain itu salah.
Butuh numpy (pakai ~/ink-env/bin/python).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def banding_dalam(dump: Path, acuan_dir: Path, nama: str, v: int, awalan: int | None = None) -> bool:
    # kunjungan 0-17 = kunjungan pertama lapis 0-17; 42-47 = lapis 18-23; ulangan loop tidak punya acuan dalam
    lapis = v if v < 18 else (v - 24 if v >= 42 else None)
    berkas = acuan_dir / f"dump_{nama}_l{lapis}.npz"
    if lapis == 5 and not berkas.exists():
        berkas = acuan_dir / f"dump_{nama}.npz"   # nama lama
    if lapis is None or not berkas.exists():
        print(f"(tidak ada acuan bagian dalam untuk kunjungan {v})")
        return True
    z = np.load(berkas)
    if f"lapis{lapis}_q" not in z:
        print(f"({berkas.name} tidak berisi lapis{lapis}_*)")
        return True
    D = z[f"lapis{lapis}_moe_in"].shape[-1]
    H, KV, R = z[f"lapis{lapis}_q"].shape[1], z[f"lapis{lapis}_k"].shape[1], z[f"lapis{lapis}_r"].shape[-1]
    K = z[f"lapis{lapis}_moe_idx"].shape[-1]
    bagian = [("attn_q_in", D), ("q", H * 128), ("k", KV * 128), ("v", KV * 128), ("r", H * R), ("attn_out", D),
              ("residual", D), ("moe_in", D), ("moe_out", D), ("moe_idx", K), ("moe_w", K)]
    per = sum(n for _, n in bagian)
    raw = np.fromfile(str(dump) + ".inner", np.float32)
    T = raw.size // per
    raw = raw.reshape(T, per)
    print(f"▸ bagian dalam kunjungan {v} (lapis {lapis}), {T} posisi: kosinus minimum, posisi terburuk")
    o, ok = 0, True
    for nama_b, n in bagian:
        e = raw[:, o:o + n].astype(np.float64)
        rf = z[f"lapis{lapis}_{nama_b}"].reshape(T, -1).astype(np.float64)
        o += n
        if nama_b == "moe_idx":
            pos = [t for t in range(T) if set(e[t].astype(int)) != set(rf[t].astype(int))]
            print(f"  {nama_b:10s} set expert berbeda di {len(pos)}/{T} posisi")
            gk = f"lapis{lapis}_moe_gap"
            if pos and gk in z:   # jarak skor expert ke-8 dan ke-9 di acuan; < 1e-3 = hampir seri (ambang ditetapkan dulu)
                gap = z[gk].reshape(T)
                for t in pos:
                    print(f"             posisi {t}: jarak skor {gap[t]:.3g} -> {'hampir seri' if gap[t] < 1e-3 else 'BUKAN seri'}")
                ok &= all(gap[t] < 1e-3 for t in pos)
            else:
                ok &= not pos
            continue
        if nama_b == "moe_w":   # urutan expert bisa berbeda: bandingkan bobot terurut
            e, rf = np.sort(e, -1), np.sort(rf, -1)
        cos = (e * rf).sum(-1) / (np.linalg.norm(e, axis=-1) * np.linalg.norm(rf, axis=-1) + 1e-30)
        rel = np.abs(e - rf).max(-1) / (np.abs(rf).max(-1) + 1e-30)
        aw = f"  | posisi 0-{awalan - 1}: {cos[:awalan].min():.6f} (posisi {int(cos[:awalan].argmin())})" if awalan else ""
        print(f"  {nama_b:10s} kos min {cos.min():.6f} (posisi {int(cos.argmin())}), rel maks {rel.max():.3g}{aw}")
    return ok


def main() -> int:
    a = sys.argv[1:]
    model = Path(a[0]).expanduser()
    nama = a[a.index("--prompt") + 1] if "--prompt" in a else "prosa"
    n = int(a[a.index("--n") + 1]) if "--n" in a else 64
    dalam = int(a[a.index("--dalam") + 1]) if "--dalam" in a else None
    # --awalan N: nilai juga posisi < N saja, yaitu posisi sebelum pilihan expert pertama yang seri. Posisi sesudahnya
    # ikut berubah lewat attention kausal, jadi tidak bisa membedakan kernel salah dari seri yang diwariskan.
    awalan = int(a[a.index("--awalan") + 1]) if "--awalan" in a else None
    acuan_dir = Path.home() / "bihaba-acuan" / "inkling" / model.name
    acuan = json.loads((acuan_dir / "acuan.json").read_text())
    ids = acuan["prompt"][nama]["input_ids"]
    ref_tok = acuan["prompt"][nama]["token"]
    dump = Path("/tmp/inkling_engine_dump.bin")
    cmd = [str(REPO / "build" / "bihaba-inkling"), str(model), "--ids", " ".join(map(str, ids)), "--n", str(n),
           "--dump", str(dump)]
    env = {"BIHABA_SHADER_DIR": str(REPO / "build"), "PATH": "/usr/bin:/bin"}
    if dalam is not None:
        env["BIHABA_INK_DUMP_VISIT"] = str(dalam)
    for k in ("BIHABA_INK_LAMA", "BIHABA_INK_MOED", "BIHABA_INK_QK", "BIHABA_INK_MOE", "BIHABA_INK_MOEP"):   # kernel-variant switches
        if os.environ.get(k):
            env[k] = os.environ[k]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    print(r.stderr.strip())
    if r.returncode != 0:
        print(r.stdout)
        return 1
    m = re.search(r"▸ inkling ids:(.*)", r.stdout)
    toks = [int(x) for x in m.group(1).split()]

    npz = acuan_dir / f"dump_{nama}.npz"
    ok = True
    if npz.exists():
        ref = np.load(npz)["visit"]                       # [49, T, D]
        nv, T, D = ref.shape
        eng = np.fromfile(dump, np.float32).reshape(T, nv, D).transpose(1, 0, 2)
        print(f"▸ keadaan per kunjungan ({T} posisi): kosinus minimum per kunjungan, selisih relatif maks")
        first_bad = None
        aw_min, aw_v, aw_list = 1.0, -1, []
        for v in range(nv):
            e, rf = eng[v].astype(np.float64), ref[v].astype(np.float64)
            cos = (e * rf).sum(-1) / (np.linalg.norm(e, axis=-1) * np.linalg.norm(rf, axis=-1) + 1e-30)
            rel = np.abs(e - rf).max(-1) / (np.abs(rf).max(-1) + 1e-30)
            worst = int(cos.argmin())
            if awalan:
                c = float(cos[:awalan].min())
                aw_list.append((c, int(cos[:awalan].argmin())))
                if c < aw_min:
                    aw_min, aw_v = c, v
            tanda = "" if cos.min() > 0.999 else "  <-- menyimpang"
            if tanda and first_bad is None:
                first_bad = v
            if v < 8 or v % 6 == 0 or v == nv - 1 or tanda:
                print(f"  kunjungan {v:2d}: kos min {cos.min():.6f} (posisi {worst}), rel maks {rel.max():.3g}{tanda}")
        if awalan:
            # ambang ditetapkan sebelum diukur: >= 0.9999 lulus, < 0.999 kernel salah, di antaranya ragu
            print("▸ posisi 0-%d per kunjungan (kos min/posisi):" % (awalan - 1))
            for i in range(0, nv, 7):
                print("   " + "  ".join(f"{v:2d}:{c:.5f}/{t}" for v, (c, t) in enumerate(aw_list) if i <= v < i + 7))
            hasil = "lulus" if aw_min >= 0.9999 else ("SALAH" if aw_min < 0.999 else "RAGU")
            print(f"▸ posisi 0-{awalan - 1}, semua {nv} kunjungan: kos min {aw_min:.6f} (kunjungan {aw_v}) -> {hasil}")
            ok = aw_min >= 0.9999
        elif first_bad is not None:
            print(f"✗ menyimpang pertama di kunjungan {first_bad}")
            ok = False
    else:
        print(f"(tidak ada {npz}, lewati banding per kunjungan)")

    if dalam is not None:
        ok &= banding_dalam(dump, acuan_dir, nama, dalam, awalan)
    same = 0
    while same < min(len(toks), len(ref_tok)) and toks[same] == ref_tok[same]:
        same += 1
    print(f"▸ greedy: {same}/{min(len(toks), len(ref_tok))} token sama dengan mlx-vlm")
    if same < min(len(toks), len(ref_tok)):
        print(f"  engine {toks[same:same + 6]} vs mlx-vlm {ref_tok[same:same + 6]}")
        ok = False
    dm = re.search(r"decode \d+ token, ([\d.]+) tok/s", r.stderr)
    ref_dec = sorted(v["decode_tps"] for v in acuan["prompt"].values())[1]
    if dm:
        print(f"▸ decode {dm.group(1)} tok/s vs mlx-vlm {ref_dec} tok/s (median acuan)")
    print("LULUS" if ok else "BELUM")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
