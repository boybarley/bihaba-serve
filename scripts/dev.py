#!/usr/bin/env python3
"""Satu perintah untuk siklus dev: terapkan patch baru → build → uji → (opsional) naik ke stable.

  python3 scripts/dev.py            terapkan + build + uji cepat              (sedang)
  python3 scripts/dev.py --model    + uji model (Inkling: server, sesi, tools; decode KISI)  (berat)
  python3 scripts/dev.py --naik     + stable: fetch, merge, make, uji_semua, push (berat)

Patch: semua ~/Downloads/bihaba-serve-*.patch, urut waktu berkas; yang subjeknya sudah ada di git log dilewati.
Berhenti di langkah pertama yang gagal (git am yang macet dibatalkan dengan git am --abort).
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STABLE = Path.home() / "bihaba-serve"
MODELS = Path.home() / "models"
hasil: list = []


def jalan(judul: str, cmd, cwd: Path = REPO, tampil: bool = True) -> bool:
    print(f"\n━━ {judul}", flush=True)
    r = subprocess.run(cmd, cwd=str(cwd), shell=isinstance(cmd, str), text=True,
                       executable="/bin/bash" if isinstance(cmd, str) else None,
                       stdout=None if tampil else subprocess.PIPE, stderr=subprocess.STDOUT if not tampil else None)
    ok = r.returncode == 0
    if not ok and not tampil and r.stdout:
        print(r.stdout[-3000:])
    hasil.append((judul, ok))
    return ok


def subjek(p: Path) -> str:
    teks = p.read_text(errors="replace")
    m = re.search(r"^Subject: (?:\[PATCH[^\]]*\] )?(.*(?:\n [^\n]*)*)", teks, re.M)
    return re.sub(r"\s*\n\s*", " ", m.group(1)).strip() if m else ""


def terapkan() -> bool:
    log = subprocess.run(["git", "log", "--format=%s"], cwd=REPO, text=True, capture_output=True).stdout
    sudah = set(log.splitlines())
    baru = [p for p in sorted((Path.home() / "Downloads").glob("bihaba-serve-*.patch"), key=lambda p: p.stat().st_mtime)
            if subjek(p) not in sudah]
    print(f"\n━━ patch baru: {len(baru)}")
    for p in baru:
        print(f"   {p.name}")
        if subprocess.run(["git", "am", str(p)], cwd=REPO).returncode != 0:
            subprocess.run(["git", "am", "--abort"], cwd=REPO)
            hasil.append((f"git am {p.name}", False))
            return False
    hasil.append((f"terapkan {len(baru)} patch", True))
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="store_true", help="uji model (berat)")
    ap.add_argument("--naik", action="store_true", help="naik ke stable lewat uji_semua lalu push (berat)")
    a = ap.parse_args()
    ok = terapkan()
    ok = ok and jalan("build", "set -o pipefail; make 2>&1 | grep -E 'error|Built'")
    ok = ok and jalan("uji offline", [sys.executable, "-m", "unittest", "-q", "tests.test_offline"], tampil=False)
    if ok and a.model:
        ink = MODELS / "Inkling-2-Mini-MLX-4bit"
        if ink.exists():
            for judul, skrip in (("Inkling lewat server", "cek_inkling_server.py"), ("Inkling cache sesi", "cek_inkling_sesi.py"),
                                 ("Inkling tools", "cek_inkling_tools.py")):
                ok = ok and jalan(judul, [sys.executable, f"scripts/{skrip}", str(ink)])
        q4 = MODELS / "Qwen4-35B-A3B-kisi-4bit.kisi4"
        if ok and q4.exists():
            ok = jalan("decode KISI lewat server", [sys.executable, "scripts/prof_decode_server.py", str(q4), "--jeda", "30"]) and ok
    if ok and a.naik:
        ok = jalan("stable: merge + make + uji_semua + push",
                   f"set -e; git fetch {REPO} main && git merge --ff-only FETCH_HEAD && make && "
                   f"python3 scripts/uji_semua.py && git push", cwd=STABLE)
    print("\n━━ ringkasan")
    for j, o in hasil:
        print(f"   {'✓' if o else '✗'} {j}")
    print("✓ SEMUA LULUS" if ok else "✗ BERHENTI — lihat langkah ✗ di atas")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
