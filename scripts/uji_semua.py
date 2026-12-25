#!/usr/bin/env python3
"""
SATU perintah untuk menguji SEMUA kelas model — pengganti "test sana sini".

  python3 scripts/uji_semua.py --simpan-acuan   # sekali, di versi yang sudah dinilai baik (mis. v1.6.1)
  python3 scripts/uji_semua.py                  # setiap build baru: bandingkan dengan acuan

Yang diuji per kelas model (transformer kecil, transformer menengah, qwen35 dense, qwen35 MoE, qwen35 dense besar);
vision, suara dan gambar (Mage-Flow, Krea 2) diuji dengan skrip cek masing-masing (patokan absolut).
  1. tes offline                       2. bench: Prefill check & =greedy (kebenaran kernel)
  3. jawaban chat 3 giliran vs acuan    4. angka kecepatan vs acuan (turun > 5% = GAGAL)
Hasil akhir: satu tabel + LULUS/GAGAL. Folder repo = folder tempat skrip ini berada (stabil atau eksperimen).
Ubah daftar MODEL di bawah bila nama folder model berbeda.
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
HOME = Path.home()
ACUAN = HOME / "bihaba-acuan"

MODEL = [  # (kelas, folder model, argumen tambahan)
    ("transformer kecil",    HOME / "models/MNN-Pocket-0.3B-MLX-4bit", []),
    ("transformer menengah", HOME / "models/Bihaba-AI-1.7B-Final",     []),
    ("qwen35 dense",         HOME / "models/Qwythos-9B-Claude",        []),
    ("qwen35 MoE",           HOME / "models/Bihaba-bagus-pakai",       ["--top-k", "4"]),
    ("qwen35 dense besar",   HOME / "models/qwen3.8-27b",              []),   # Qwen3.8-27B (sejak 1.7.0.dev18)
    ("qwen4 MoE",            HOME / "models/Qwen4-35B-A3B-4bit",       []),   # Qwen4-35B-A3B (sejak 1.8.5.dev7)
]

ENV = dict(os.environ, BIHABA_SERVE_HOME=str(REPO), BIHABA_SHADER_DIR=str(REPO / "build"),
           PYTHONPATH=str(REPO / "python"))

ANGKA = {   # nama metrik → regex dari output bench (semakin besar semakin baik)
    "decode":   r"Live Decode Bench \(Greedy M=1\):.*=> ([\d.]+) tok/s",
    # chunk aktif = baris Prefill Bench terakhir (128 / 512 per kelas, 1.7.0.dev15)
    "prefill":  r"Prefill Bench \(512 tok, chunk *\d+\):.*=> ([\d.]+) tok/s",
    "spek":     r"Live Speculative Bench.*=> ([\d.]+) tok/s",
}


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, env=ENV, **kw)


def bench(model: Path, extra: list[str]) -> tuple[dict, str]:
    r = sh([sys.executable, "-m", "bihaba_serve.cli", "bench", "--model", str(model), "--tokens", "128", *extra])
    out = r.stdout + r.stderr
    res = {"error": bool(re.search(r"error|rror:", out)) and "Ready" not in out}
    m = re.search(r"Prefill check.*?(\d+)/(\d+)", out)
    res["prefill_ok"] = bool(m and m.group(1) == m.group(2))
    m = re.search(r"=greedy (\d+)/(\d+)", out)
    res["greedy_ok"] = bool(m and m.group(1) == m.group(2))
    for k, rx in ANGKA.items():
        ms = re.findall(rx, out)
        res[k] = float(ms[-1]) if ms else None
    return res, out


def chat(model: Path, extra: list[str], mode: str, ref: Path) -> bool | None:
    flag = ["--save", str(ref)] if mode == "simpan" else ["--compare", str(ref)]
    if mode == "banding" and not ref.exists():
        return None
    r = sh([sys.executable, str(REPO / "scripts/regress_chat.py"), *flag, *extra, str(model)])
    return True if mode == "simpan" else ("LULUS" in r.stdout)


def proses_bihaba_lain() -> list[str]:
    """Engine/server bihaba yang sedang jalan (selain proses ini). Mereka berebut GPU & memori dengan uji: angka
    kecepatan turun merata (pernah: decode MoE 107 → 43, ViT 186 → 438 ms) dan terbaca sebagai build GAGAL."""
    try:
        out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    pola = re.compile(r"(/bihaba-(qwen35|transformer|supertonic)\b|bihaba_serve\.cli\s+serve|bihaba-serve\s+serve)")
    me = {os.getpid(), os.getppid()}
    hasil = []
    for line in out.splitlines():
        pid, _, cmd = line.strip().partition(" ")
        if pid.isdigit() and int(pid) not in me and pola.search(cmd):
            hasil.append(f"{pid} {cmd.strip()[:110]}")
    return hasil


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paksa", action="store_true", help="tetap jalan walau ada engine/server bihaba lain yang aktif")
    ap.add_argument("--simpan-acuan", action="store_true")
    ap.add_argument("--hanya", default="", help="uji/simpan hanya kelas yang namanya memuat teks ini, mis. 'besar'")
    ap.add_argument("--repo", default="", help="uji build repo lain (mis. ~/bihaba-serve = versi stabil) dengan skrip ini")
    a = ap.parse_args()
    global REPO, ENV
    if a.repo:
        REPO = Path(a.repo).expanduser().resolve()
        ENV = dict(os.environ, BIHABA_SERVE_HOME=str(REPO), BIHABA_SHADER_DIR=str(REPO / "build"),
                   PYTHONPATH=str(REPO / "python"))
    mode = "simpan" if a.simpan_acuan else "banding"
    ACUAN.mkdir(exist_ok=True)
    lain = proses_bihaba_lain()
    if lain and not a.paksa:
        print("✗ Ada engine/server bihaba lain yang sedang jalan — angka kecepatan tidak akan sahih (GPU & memori dipakai "
              "bersama). Hentikan dulu (Ctrl-C di terminalnya, atau kill PID), lalu ulangi. Uji TIDAK dijalankan, versi "
              "stabil tidak diubah:")
        for x in lain:
            print("   ", x)
        print("  (--paksa untuk tetap menjalankan)")
        return 2

    print(f"Repo: {REPO}  |  mode: {'SIMPAN ACUAN' if mode == 'simpan' else 'BANDINGKAN DENGAN ACUAN'}")
    r = sh([sys.executable, "-m", "unittest", "discover", "-s", str(REPO / "tests")])
    unit_ok = r.returncode == 0
    print(f"Tes offline: {'OK' if unit_ok else 'GAGAL'}")

    angka_acuan = json.loads((ACUAN / "angka.json").read_text()) if (ACUAN / "angka.json").exists() else {}
    angka_baru, baris, gagal = {}, [], 0 if unit_ok else 1
    for kelas, model, extra in MODEL:
        if a.hanya and a.hanya not in kelas:
            continue
        if not model.exists():
            baris.append((kelas, "-", "-", "-", f"folder tidak ada: {model}", "GAGAL"))
            gagal += 1
            continue
        print(f"… {kelas}: {model.name}", flush=True)
        b, raw = bench(model, extra)
        # Waktu GPU bimodal per proses (1.8.1: spek 9B 892 vs 930 ms untuk 16 langkah identik — k, tok/step dan tabel
        # biaya sama persis; §30). Maka: simpan acuan = terbaik dari 2 proses (acuan tidak tersangkut di mode rendah);
        # banding = bila ada yang tampak turun, ukur ulang hingga 2× lagi, terbaik per metrik. Batas 5% tidak dilonggarkan.
        def _gabung(b, raw, alasan):
            b2, raw2 = bench(model, extra)
            for k in ANGKA:
                if b2[k] and (not b[k] or b2[k] > b[k]):
                    b[k] = b2[k]
            b["prefill_ok"] = b["prefill_ok"] and b2["prefill_ok"]
            b["greedy_ok"] = b["greedy_ok"] and b2["greedy_ok"]
            return b, raw + f"\n\n=== ukur ulang ({alasan}) ===\n" + raw2

        def _turun(b):
            return any(angka_acuan.get(model.name, {}).get(k) and b[k] and b[k] < angka_acuan[model.name][k] * 0.95
                       for k in ANGKA)

        if mode == "simpan":
            print(f"  … ukur kedua {kelas} (acuan = terbaik dari 2 proses)", flush=True)
            b, raw = _gabung(b, raw, "acuan terbaik dari 2")
        elif mode == "banding":
            for ulang in range(2):
                if not _turun(b):
                    break
                print(f"  … ukur ulang {kelas} ({ulang + 1}/2, angka di bawah acuan)", flush=True)
                b, raw = _gabung(b, raw, f"{ulang + 1}/2")
        (ACUAN / f"log_{model.name}.txt").write_text(raw)
        angka_baru[model.name] = {k: b[k] for k in ANGKA}
        c = chat(model, extra, mode, ACUAN / f"jawaban_{model.name}.json")
        turun = []
        for k in ANGKA:
            lama, baru = angka_acuan.get(model.name, {}).get(k), b[k]
            if lama and baru and baru < lama * 0.95:
                turun.append(f"{k} {lama:.0f}→{baru:.0f}")
            elif lama and not baru:
                turun.append(f"{k} hilang dari output")   # angka tak terbaca = GAGAL, bukan lolos diam-diam
        ok = b["prefill_ok"] and b["greedy_ok"] and not b["error"] and c is not False and not turun
        gagal += 0 if ok else 1
        baris.append((kelas, "✓" if b["prefill_ok"] else "✗", "✓" if b["greedy_ok"] else "✗",
                      {True: "identik ✓", False: "BERBEDA ✗", None: "(belum ada acuan)"}[c] if mode == "banding" else "disimpan",
                      ", ".join(turun) or " / ".join(f"{b[k]:.0f}" if b[k] else "-" for k in ANGKA),
                      "LULUS" if ok else "GAGAL"))

    # Vision (9B + gambar uji). Sejak 1.7.6.dev15 (kebijakan B) dua syarat:
    #  1. kebenaran: keluaran ViT vs acuan mlx-vlm (vit_out.f32), kemiripan kosinus ≥ 0.9999;
    #  2. regresi: token greedy IDENTIK dengan acuan bihaba sendiri (vision/<model>/bihaba_token.txt, disimpan oleh
    #     --simpan-acuan setelah jawaban dicek manual). Teks vs mlx-vlm tetap dilaporkan (= / ≠) sebagai info: dua
    #     implementasi fp16 yang sama-sama benar bisa berpisah di token yang nyaris seri ("deep blue" vs "dark blue").
    #  Bila acuan bihaba belum ada: syarat 2 = teks identik dengan mlx-vlm (perilaku lama).
    vis_model = next((m for k, m, _ in MODEL if k == "qwen35 dense"), None)
    vdir = ACUAN / "vision" / vis_model.name if vis_model else None
    if vis_model and (not a.hanya or a.hanya in "vision") and (vdir / "ref.json").exists():
        r = sh([sys.executable, str(REPO / "scripts" / "cek_vision_gen.py"), str(vis_model)])
        out = r.stdout + r.stderr
        rv = sh([str(REPO / "build" / "bihaba-qwen35"), str(vis_model), "--vision-vit", str(vdir.parent / "uji.png"),
                 "/tmp/bihaba_uji_vit.f32"])
        rc = sh([sys.executable, str(REPO / "scripts" / "cek_vision.py"), "/tmp/bihaba_uji_vit.f32", str(vdir / "vit_out.f32"),
                 "--cos", "0.9999"])
        out += "\n\n=== ViT vs mlx-vlm ===\n" + rv.stdout + rv.stderr + rc.stdout + rc.stderr
        (ACUAN / "log_vision.txt").write_text(out)
        m_ids = re.search(r"^▸ token bihaba:(.*)$", out, re.M)
        ids = m_ids.group(1).split() if m_ids else None
        m_cos = re.search(r"kemiripan kosinus ([\d.]+)", rc.stdout)
        cos_ok = bool(m_cos) and "✓ COCOK" in rc.stdout
        mlx_sama = "✓ IDENTIK" in out or "✓ identik sepanjang" in out
        base = vdir / "bihaba_token.txt"
        if mode == "simpan":
            if ids and cos_ok:
                base.write_text(" ".join(ids))
            sama = bool(ids) and cos_ok
            kol = "disimpan" if sama else "TIDAK disimpan ✗"
        else:
            sama = bool(ids) and (ids == base.read_text().split() if base.exists() else mlx_sama)
            kol = "identik ✓" if sama else "BERBEDA ✗"
        ok = sama and cos_ok
        gagal += 0 if ok else 1
        info = next((l for l in out.splitlines() if l.startswith("▸ vision-gen:")), "")
        m_ = re.search(r"ViT (\d+) ms \| prefill (\d+) ms.*?\| decode ([\d.]+) tok/s", info)
        ket = (f"cos {m_cos.group(1) if m_cos else '?'}, ViT {m_.group(1)} ms, pf {m_.group(2)} ms, decode {m_.group(3)}, mlx-vlm {'=' if mlx_sama else '≠'}"
               if m_ else "(lihat log_vision.txt)")
        baris.append(("vision (9B + gambar)", "-", "-", kol, ket, "LULUS" if ok else "GAGAL"))

    # Suara (sejak 1.8.6.dev): TTS → STT → asisten suara lewat server sungguhan, patokan absolut (cek_suara.py):
    # WER ≤ 20% (id & en), RTF TTS ≤ 0.5, jawaban lisan "Apa ibu kota Jepang?" memuat "Tokyo", audio pertama ≤ 3 s.
    # Tidak butuh acuan tersimpan. Dilewati (bukan GAGAL) bila model STT/TTS tidak ada di ~/models.
    voice_model = next((m for k, m, _ in MODEL if k == "qwen35 dense"), None)
    mdir = HOME / "models"
    ada_stt = any(mdir.glob("*ASR*")) if mdir.exists() else False
    ada_tts = any(mdir.glob("supertonic*")) if mdir.exists() else False
    if voice_model and voice_model.exists() and (not a.hanya or a.hanya in "suara"):
        if ada_stt and ada_tts:
            print("… suara: TTS → STT → asisten", flush=True)
            r = sh([sys.executable, str(REPO / "scripts" / "cek_suara.py"), "--model", str(voice_model),
                    "--models-dir", str(mdir)])
            out = r.stdout + r.stderr
            (ACUAN / "log_suara.txt").write_text(out)
            try:
                js = json.loads(out.strip().splitlines()[-1])
            except (ValueError, IndexError):
                js = {"ok": False, "ket": "(lihat log_suara.txt)", "checks": {}}
            ok = bool(js.get("ok"))
            gagal += 0 if ok else 1
            stt_ok = all(v for k2, v in js.get("checks", {}).items() if k2.startswith("STT"))
            baris.append(("suara (STT→LLM→TTS)", "-", "-", "transkrip ✓" if stt_ok else "transkrip ✗",
                          js.get("ket", "")[:60], "LULUS" if ok else "GAGAL"))
        else:
            baris.append(("suara (STT→LLM→TTS)", "-", "-", "-", "dilewati: model STT/TTS tidak ada", "-"))

    # Gambar (Mage-Flow-Turbo): teks → gerbang → text encoder → DiT → VAE → PNG (scripts/mage/cek_mage_e2e.py), patokan
    # absolut: token template = tokenizer resmi; gambar seed 42 ≥ 40 dB dan ≥ pipeline bf16 resmi terhadap kebenaran fp32
    # penuh; ≤ 12 s dari teks; dua prompt yang wajib ditolak diblokir (gambar putih). Butuh Python dengan numpy, Pillow,
    # tokenizers (BIHABA_MAGE_PY, default ~/ink-env/bin/python) dan acuan ~/bihaba-acuan/mageflow; tanpa itu dilewati.
    mage_model = HOME / "models" / "Mage-Flow"
    mage_py = Path(os.environ.get("BIHABA_MAGE_PY", str(HOME / "ink-env" / "bin" / "python")))
    mage_ac = ACUAN / "mageflow"
    if not a.hanya or a.hanya in "gambar":
        perlu = [mage_model, mage_py, mage_ac / "te" / "te.json", mage_ac / "acuan32te_1024" / "index.json",
                 mage_ac / "acuan_1024.npz"]
        kurang = [str(x) for x in perlu if not x.exists()]
        if kurang:
            baris.append(("gambar (Mage-Flow)", "-", "-", "-", "dilewati: tidak ada " + Path(kurang[0]).name, "-"))
        else:
            print("… gambar: teks → gerbang → TE → DiT → VAE", flush=True)
            r = sh([str(mage_py), str(REPO / "scripts" / "mage" / "cek_mage_e2e.py"), str(mage_model), str(mage_ac)])
            out = r.stdout + r.stderr
            (ACUAN / "log_gambar.txt").write_text(out)
            try:
                js = json.loads(r.stdout.strip().splitlines()[-1])
            except (ValueError, IndexError):
                js = {"ok": False, "ket": "(lihat log_gambar.txt)"}
            ok = bool(js.get("ok")) and r.returncode == 0
            gagal += 0 if ok else 1
            baris.append(("gambar (Mage-Flow)", "-", "-", "PNG ✓" if ok else "PNG ✗", js.get("ket", "")[:60],
                          "LULUS" if ok else "GAGAL"))

    # Gambar (Krea 2 Turbo): vonis gerbang = resmi untuk semua prompt acuan, lalu teks → text encoder → 8 langkah → VAE
    # dengan noise acuan ≥ 40 dB terhadap fp32 (scripts/krea/cek_krea_e2e.py --ringkas, ±4 menit). Dilewati tanpa model/acuan.
    krea_model, krea_ac = HOME / "models" / "krea2", ACUAN / "krea2"
    if not a.hanya or a.hanya in "gambar krea":
        perlu = [krea_model / "transformer_mixed_4_8.safetensors", mage_py, krea_ac / "t32_1024" / "index.json",
                 mage_ac / "te" / "te.json"]
        kurang = [x for x in perlu if not x.exists()]
        if kurang:
            baris.append(("gambar (Krea 2)", "-", "-", "-", "dilewati: tidak ada " + kurang[0].name, "-"))
        else:
            print("… gambar: Krea 2, gerbang → TE → 8 langkah → VAE (±4 menit)", flush=True)
            r = sh([str(mage_py), str(REPO / "scripts" / "krea" / "cek_krea_e2e.py"), str(krea_model), str(krea_ac),
                    str(mage_ac), "--ringkas"])
            (ACUAN / "log_krea.txt").write_text(r.stdout + r.stderr)
            try:
                js = json.loads(r.stdout.strip().splitlines()[-1])
            except (ValueError, IndexError):
                js = {"ok": False, "ket": "(lihat log_krea.txt)"}
            ok = bool(js.get("ok")) and r.returncode == 0
            gagal += 0 if ok else 1
            baris.append(("gambar (Krea 2)", "-", "-", "PNG ✓" if ok else "PNG ✗", js.get("ket", "")[:60],
                          "LULUS" if ok else "GAGAL"))

    if mode == "simpan":   # gabung: menyimpan satu kelas tidak menghapus acuan kelas lain
        (ACUAN / "angka.json").write_text(json.dumps({**angka_acuan, **angka_baru}, indent=1))
    print("\n{:<22} {:>9} {:>8} {:>18}  {:<34} {}".format("Kelas", "Prefill", "Greedy", "Jawaban", "decode/prefill/spek (tok/s)", "Hasil"))
    for row in baris:
        print("{:<22} {:>9} {:>8} {:>18}  {:<34} {}".format(*row))
    print(f"\nLog lengkap: {ACUAN}/log_*.txt")
    if mode == "simpan":
        print("✓ Acuan disimpan. Build berikutnya cukup: python3 scripts/uji_semua.py")
        return 0
    print("✓ LULUS SEMUA — build boleh naik ke stabil" if gagal == 0 else f"✗ GAGAL ({gagal} baris) — build DITOLAK, versi stabil tidak diubah")
    return 1 if gagal else 0


if __name__ == "__main__":
    sys.exit(main())
