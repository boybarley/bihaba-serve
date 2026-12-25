"""Mengapa jawaban greedy bisa berbeda antara langkah satu token dan verifikasi beberapa token? Tanpa draft model.

    python3 scripts/dbagah/cek_nyaris_seri.py ~/models/qwen3.8-27b

Prompt dirender seperti di server. Engine menulis jawaban greedy satu token per langkah, lalu memutar ulang jawaban itu
dalam blok 2, 3, 4 dan 8 token (seperti draf yang selalu benar) dan membandingkan pilihan token di setiap posisi. Jalur
"8lama" memakai kernel sebelum DBagah.
Ambang, ditetapkan sebelum pengukuran: setiap pilihan yang berbalik harus nyaris seri di langkah satu token (selisih
logit <= 0.125, sama dengan engines/dbagah/uji.h). Yang lebih besar berarti ada kesalahan hitung, bukan pembulatan.
"""
import collections
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cek_dbagah import PROMPT, ROOT   # noqa: E402

BATAS = 0.125


def main():
    if len(sys.argv) != 2 or not os.path.isdir(os.path.expanduser(sys.argv[1])):
        sys.exit(__doc__)
    sys.path.insert(0, str(ROOT / "python"))
    from bihaba_serve.detector import detect_model
    from bihaba_serve.tokenizer import ResilientTokenizer
    info = detect_model(os.path.expanduser(sys.argv[1]))
    tk = ResilientTokenizer(str(info.path), template=info.template)
    ids = os.path.join(tempfile.mkdtemp(prefix="seri_"), "prompt.txt")
    Path(ids).write_text("".join("%s %s\n" % (n, " ".join(map(str, tk.format_chat_with_prefix(
        [{"role": "user", "content": p}])[0]))) for n, p in PROMPT.items()))
    env = {k: v for k, v in os.environ.items() if k != "BIHABA_DRAFT"}
    r = subprocess.run([str(ROOT / "build/bihaba-qwen35"), str(info.path), "--titik-seri", ids, "200"],
                       stdout=subprocess.PIPE, text=True, check=True, env=env)
    lapor(r.stdout, tk.decode)


def lapor(keluaran, decode):
    tok, seri, balik = {}, collections.defaultdict(list), collections.defaultdict(list)
    for b in keluaran.splitlines():
        k = b.split()
        if k[:1] == ["tok"]:
            tok[k[1]] = [int(x) for x in k[2:]]
        elif k[:1] == ["seri"]:
            seri[k[1]].append((int(k[2]), int(k[3]), int(k[4]), float(k[5])))
        elif k[:1] == ["balik"]:
            balik[k[1]].append((k[2], int(k[3]), int(k[4]), int(k[5]), float(k[6])))
    if not tok:
        sys.exit("✗ engine tidak menghasilkan data")

    def titik(n, i, a, b, d):
        t = decode(tok[n][:i])
        return "huruf %4d …%r → %r | %r  selisih %.4f" % (len(t), t[-28:], decode([a]), decode([b]), d)
    terbesar, jml = 0.0, collections.Counter()
    for n in tok:
        dekat = [s for s in seri[n] if s[3] <= BATAS]
        print("== %s: %d token, %d posisi nyaris seri (<= %.3f), %d posisi <= 0.5" % (
            n, len(tok[n]), len(dekat), BATAS, len(seri[n])))
        for s in dekat:
            print("   seri   ", titik(n, *s))
        for jalur, i, a, b, d in balik[n]:
            jml[jalur] += 1
            terbesar = max(terbesar, abs(d))
            print("   balik M=%-5s" % jalur, titik(n, i, a, b, d), "" if abs(d) <= BATAS else "✗")
    print("pilihan berbalik per jalur:", ", ".join("%s: %d" % (j, jml[j]) for j in ("2", "3", "4", "8", "8lama")),
          "| selisih terbesar %.4f (ambang %.3f)" % (terbesar, BATAS))
    ok = terbesar <= BATAS
    print("▸ nyaris-seri:", "LULUS" if ok else "GAGAL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
