"""Kebijakan lebar draf DBagah, disimulasikan dengan biaya langkah terukur (27B, M1 Max). Tanpa GPU dan tanpa model."""
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
SIM = r'''
#include "%s"
#include <cstdio>
#include <random>
// p: rerata peluang terima per posisi; sebar: seberapa beragam antar-ronde. Keyakinan = peluang sejati (+ derau).
static void sim(const char* nama, double p, double sebar) {
    const double cost[9] = {0, 51.8, 80.3, 106.9, 107.1, 107.6, 108.2, 108.6, 109.0}, td = 13.0;
    std::mt19937 r(5); std::uniform_real_distribution<double> u(0, 1); std::normal_distribution<double> g(0, 1);
    DbPolicy pol; long tok = 0, ronde = 0; double ms = 0;
    for (int req = 0; req < 40; ++req) {
        pol.begin(cost);
        for (int n = 0; n < 200;) {
            if (!pol.due()) { pol.token(1); ++n; ++tok; ms += cost[1]; continue; }
            float c[7]; bool y[7]; const double geser = sebar * g(r);
            for (int i = 0; i < 7; ++i) {
                const double q = std::min(0.99, std::max(0.02, p + geser + 0.1 * g(r)));
                c[i] = float(std::min(1.0, std::max(0.0, q + 0.05 * g(r)))); y[i] = u(r) < q;
            }
            ++ronde;
            const int k = pol.choose(c, 7, cost);
            int a = 0; while (a < k && y[a]) ++a;
            const double t = td + cost[1 + k];
            if (k) pol.observe(c, k, a);
            pol.after(1 + a, t, cost);
            n += 1 + a; tok += 1 + a; ms += t;
        }
    }
    printf("%%s %%.3f %%ld\n", nama, tok * cost[1] / ms, ronde);
}
int main() { sim("acak", 0.10, 0.05); sim("obrolan", 0.45, 0.20); sim("kode", 0.75, 0.15); sim("json", 0.90, 0.08); }
'''


class TestDbagah(unittest.TestCase):
    @unittest.skipUnless(shutil.which("clang++") or shutil.which("c++"), "butuh kompiler C++")
    def test_policy_never_much_slower_than_plain(self):
        cxx = shutil.which("clang++") or shutil.which("c++")
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "s.cpp"
            src.write_text(SIM % (ROOT / "engines/dbagah/kebijakan.h"))
            subprocess.run([cxx, "-O2", "-std=c++17", str(src), "-o", f"{d}/s"], check=True)
            out = subprocess.run([f"{d}/s"], capture_output=True, text=True, check=True).stdout
        r = {x.split()[0]: float(x.split()[1]) for x in out.splitlines()}
        self.assertGreaterEqual(r["acak"], 0.95, out)       # teks yang tidak bisa ditebak: hampir tanpa rugi
        self.assertGreaterEqual(r["obrolan"], 0.97, out)
        self.assertGreater(r["kode"], 1.2, out)
        self.assertGreater(r["json"], 1.8, out)

    def test_near_tie_exception_is_narrow(self):
        """Pengecualian nyaris seri hanya berlaku tepat di titik beda pertama, dengan dua token itu juga."""
        sys.path.insert(0, str(ROOT / "scripts/dbagah"))
        from cek_dbagah_server import cocok_seri
        kata = {1: "kayu", 2: " jati", 3: ",", 4: " dan", 5: " duduk", 6: " tua"}
        dec = lambda ids: "".join(kata[i] for i in ids)   # noqa: E731
        out = "tok x 1 2 3 5\nseri x 2 3 4 0.0000\nseri x 3 5 6 0.4000\n"
        self.assertEqual(cocok_seri(out, dec, "kayu jati, duduk", "kayu jati dan tua"), 0.0)
        self.assertEqual(cocok_seri(out, dec, "kayu jati dan tua", "kayu jati, duduk"), 0.0)
        self.assertEqual(cocok_seri(out, dec, "kayu jati, duduk", "kayu jati, tua"), 0.4)
        self.assertIsNone(cocok_seri(out, dec, "kayu jati, duduk", "kayu dan"))

    @unittest.skipUnless(shutil.which("clang++") or shutil.which("c++"), "butuh kompiler C++")
    def test_short_prefill_tail_covers_every_token(self):
        """prefill_range + pf_ekor (kode engine apa adanya): tiap token dibaca tepat sekali, berurutan, untuk semua panjang."""
        m = (ROOT / "engines/qwen35/main.mm").read_text()
        a, b = m.index("    bool pf_ekor_on = true;"), m.index("    int32_t prefill_incremental(")
        kode = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
struct RepRowsParams {}; struct StateSnapshot {};
struct E {
    bool vb8 = true, is_moe = false, q4 = false; struct { bool active = false; } vis; int prefill_chunk = 512, dim = 5120; enum { MAX_P = 2048 };
    std::vector<int32_t> cached_ids, dibaca; std::vector<int> langkah; int head = 0, cek = -1;
    void capture_snapshot(StateSnapshot&, std::vector<int32_t>, int p) { cek = p; } void ckpt_add(StateSnapshot&&) {}
    void run_step_m(const int32_t* x, int M, int pos, int32_t*, bool h, RepRowsParams, void*, bool, int32_t*, float*, bool, bool) {
        if (pos != int(dibaca.size())) printf("POS SALAH"); dibaca.insert(dibaca.end(), x, x + M); langkah.push_back(M); head += h; }
""" + m[a:b] + r"""};
int main() {
    for (int dim : {4096, 5120}) for (int moe = 0; moe < 2; ++moe) for (int n = 1; n < 1200; ++n) {
        E e; e.is_moe = moe; e.dim = dim; std::vector<int32_t> p(n); for (int i = 0; i < n; ++i) p[i] = i;
        int pos = 0; const int cap = n > 520 ? 512 : -1;
        e.prefill_range(p, 0, p.size(), pos, true, false, nullptr, nullptr, nullptr, cap);
        if (e.dibaca != p || e.cached_ids != p || pos != n || e.head != 1 || e.cek != cap) { printf("GAGAL n=%d", n); return 1; }
        if (moe && int(e.langkah.size()) != (n + 511) / 512) { printf("MoE berubah n=%d", n); return 1; }
        if (!moe && n == 26 && e.langkah != std::vector<int>{8, 8, 8, 2}) { printf("n=26 tidak dipecah"); return 1; }
        if (!moe && n == 56 && (e.langkah.size() == 1) != (dim == 4096)) { printf("n=56 salah tabel"); return 1; }
        if (!moe && n == 64 && e.langkah.size() != 1) { printf("n=64 dipecah"); return 1; }
    }
    printf("OK");
}"""
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "s.cpp").write_text(kode)
            subprocess.run([shutil.which("clang++") or shutil.which("c++"), "-std=c++17", "-w", f"{d}/s.cpp", "-o", f"{d}/s"], check=True)
            self.assertEqual(subprocess.run([f"{d}/s"], capture_output=True, text=True).stdout, "OK")

    def test_off_without_draft(self):
        """Tanpa --draft / BIHABA_DRAFT tidak ada penyadapan residual; kernel draf tidak masuk berkas kernel qwen35."""
        m = (ROOT / "engines/qwen35/main.mm").read_text()
        self.assertIn("if (tap_buf) enc_tap(e, M, pos, l);", m)
        self.assertIn('getenv("BIHABA_DRAFT")', m)
        self.assertNotIn("db_tap", (ROOT / "engines/qwen35/kernels.metal").read_text())
        self.assertNotIn("INFINITY", (ROOT / "engines/dbagah/draf.metal").read_text())
        for f in ("Makefile", "install.sh"):
            self.assertIn("dbagah_draf.metal", (ROOT / f).read_text())

    def test_resolve_draft(self):
        """--draft: folder lokal atau repo yang sudah ada di cache Hugging Face; tidak pernah mengunduh."""
        from unittest import mock
        from bihaba_serve.detector import resolve_draft
        with tempfile.TemporaryDirectory() as d:
            s = Path(d) / "models--org--nama" / "snapshots" / "abc"
            s.mkdir(parents=True)
            with mock.patch.dict("os.environ", {"HF_HUB_CACHE": d}):
                with self.assertRaises(ValueError) as e:
                    resolve_draft("org/nama")
                self.assertIn("hf download org/nama", str(e.exception))
                (s / "config.json").write_text("{}")
                (s / "model.safetensors").write_bytes(b"")
                (Path(d) / "models--org--nama" / "refs").mkdir()
                (Path(d) / "models--org--nama" / "refs" / "main").write_text("abc")
                self.assertEqual(resolve_draft("org/nama"), s)
                self.assertEqual(resolve_draft(str(s)), s.resolve())
                with self.assertRaises(ValueError):
                    resolve_draft(d)

    def test_port_checked_before_model_load(self):
        import socket
        from bihaba_serve.server import port_problem
        with socket.socket() as a:
            a.bind(("127.0.0.1", 0))
            a.listen()
            port = a.getsockname()[1]
            self.assertIn("sudah dipakai", port_problem("127.0.0.1", port))
        self.assertIsNone(port_problem("127.0.0.1", port))
        cli = (ROOT / "python/bihaba_serve/cli.py").read_text()
        self.assertLess(cli.index("port_problem(args.host"), cli.index("pool = ModelPool("))


if __name__ == "__main__":
    unittest.main()
