#!/usr/bin/env python3
"""Tanam state prompt sistem buatan engine Bihaba ke berkas KISI 4.3 (bagian 6, state.<nama>.*).

    ~/venv-mlx/bin/python3 scripts/tanam_state_kisi.py --paket ~/kisi_p5/paket_contoh_5 FOLDER_MLX PERSONA.json KELUAR.kisi4
        [--engine build/bihaba-kisi] [--mtp-dari FOLDER_HF] [--prefill-chunk N]

PERSONA.json: {"persona": [{"nama": "toko_buku", "sistem": "teks prompt sistem"}, ...]}

Langkah:
  1. Konverter paket (konverter/mlx_ke_kisi.py, profil versi 2) menulis berkas dasar tanpa state; value_root dibaca
     dengan ref/kisi_ref.py.
  2. Prompt sistem tiap persona ditokenisasi dengan templat chat model (bagian sistem saja, dan diperiksa bahwa ia
     awalan dari prompt chat lengkap, supaya server bisa mencocokkannya sebagai awalan).
  3. Engine Bihaba menghitung state-nya sendiri (--state-export: prefill jalur server, lalu token terakhir untuk cek).
  4. Konverter dijalankan ulang dengan tensor state.* dan objek kartu "state" (engine, presisi, value_root).
  5. Diperiksa: value_root berkas akhir sama dengan berkas dasar, dan states semua "ok".
Konverter dan pembaca acuan diambil dari paket contoh (--paket), tidak disalin ke repo ini.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile


def opsi(argv, nama, bawaan=None):
    if nama in argv:
        i = argv.index(nama)
        v = argv[i + 1]
        del argv[i:i + 2]
        return v
    return bawaan


def ids_sistem(folder, teks):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(folder)
    sys_msg = {"role": "system", "content": teks}
    penuh = tok.apply_chat_template([sys_msg, {"role": "user", "content": "Halo"}], tokenize=False,
                                    add_generation_prompt=True)
    k = penuh.find("<|im_start|>user")
    if k <= 0:
        raise SystemExit("templat chat tidak dikenali (tidak ada '<|im_start|>user')")
    ids = tok.encode(penuh[:k], add_special_tokens=False)
    ids_penuh = tok.encode(penuh, add_special_tokens=False)
    if ids_penuh[:len(ids)] != ids:
        raise SystemExit("bagian sistem bukan awalan token dari prompt chat lengkap")
    return ids


def main(argv):
    argv = list(argv)
    paket = opsi(argv, "--paket")
    engine = opsi(argv, "--engine", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "bihaba-kisi"))
    mtp = opsi(argv, "--mtp-dari")
    chunk = opsi(argv, "--prefill-chunk")
    if not paket or len(argv) != 4:
        print(__doc__)
        return 2
    folder, persona_f, keluar = (os.path.expanduser(x) for x in argv[1:])
    paket = os.path.expanduser(paket)
    sys.path.insert(0, os.path.join(paket, "konverter"))
    sys.path.insert(0, os.path.join(paket, "ref"))
    import kisi_ref
    import mlx_ke_kisi

    def konversi(path, tambah=None, kartu=None):
        asli = kisi_ref.write_kisi

        def tulis(p, **kw):
            if tambah:
                kw["tensors"] = list(kw["tensors"]) + tambah
            if kartu:
                kw["provenance"] = dict(kw["provenance"])
                kw["provenance"]["state"] = kartu
            return asli(p, **kw)
        kisi_ref.write_kisi = tulis
        try:
            mlx_ke_kisi.konversi(folder, path, selftest=None, mtp_dari=mtp, profil_versi=2)
        finally:
            kisi_ref.write_kisi = asli

    with open(persona_f, encoding="utf-8") as f:
        persona = json.load(f)["persona"]
    kerja = tempfile.mkdtemp(prefix="tanam_state_")
    dasar = os.path.join(kerja, "dasar.kisi4")
    print("▸ 1. berkas dasar (profil versi 2)")
    konversi(dasar)
    k = kisi_ref.Kisi(dasar, reader_minor=3)
    vr = k.value_root()
    k.close()
    print("  value_root", vr)

    tambah, kartu = [], {}
    for p in persona:
        nama = p["nama"]
        ids = ids_sistem(folder, p["sistem"])
        t = len(ids)
        f_ids = os.path.join(kerja, nama + ".i32")
        with open(f_ids, "wb") as f:
            f.write(b"".join(int(x).to_bytes(4, "little", signed=True) for x in ids))
        d = os.path.join(kerja, nama)
        cmd = [engine, dasar] + (["--prefill-chunk", chunk] if chunk else []) + ["--state-export", f_ids, d]
        print("▸ 2–3. %s: t = %d, engine menghitung state" % (nama, t))
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout + r.stderr)
            raise SystemExit("engine --state-export gagal")
        print("  " + r.stdout.strip().splitlines()[-1])
        with open(os.path.join(d, "state.json"), encoding="utf-8") as f:
            js = json.load(f)
        if js["ids"] != ids:
            raise SystemExit("ids engine tidak sama")
        pre = "state.%s." % nama
        i32 = lambda xs: b"".join(int(x).to_bytes(4, "little", signed=True) for x in xs)  # noqa: E731
        tambah += [(pre + "ids", "I32", [t], i32(ids), -1), (pre + "pos", "I32", [1], i32([t - 1]), -1),
                   (pre + "cek_ids", "I32", [8], i32(js["cek_ids"]), -1),
                   (pre + "cek", "F32", [8], b"".join(bytes.fromhex(h)[::-1] for h in js["cek_f32_hex"]), -1)]
        for b in js["parts"]:
            with open(os.path.join(d, b["part"] + ".bin"), "rb") as f:
                tambah.append((pre + b["part"], b["dtype"], b["shape"], f.read(), -1))
        kartu[nama] = {"engine": js["engine"], "precision": js["precision"], "value_root": vr}

    print("▸ 4. berkas akhir dengan state")
    konversi(keluar, tambah, kartu)
    k = kisi_ref.Kisi(keluar, reader_minor=3)
    k.verify_payload()
    v2, st = k.value_root(verify=True), k.states()
    k.close()
    print("▸ 5. value_root %s, states %s" % ("sama" if v2 == vr else "BEDA", st))
    os.remove(dasar)
    return 0 if v2 == vr and all(x == "ok" for x in st.values()) and len(st) == len(persona) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
