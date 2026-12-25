"""Krea 2 di server: gerbang konten gagal-tertutup, urutan memori, validasi, tanpa engine dan tanpa model."""
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from bihaba_serve import krea, mage   # noqa: E402

LOG = []
REAL_DAEMON = mage._Daemon


class _Proc:
    def poll(self):
        return None


class _Tok:
    def encode(self, text, add_special_tokens=False):
        return mock.Mock(ids=[ord(c) for c in text])

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)


class _Fake:
    """Pengganti _Daemon: text encoder (gerbang) atau bihaba-mage."""
    vonis = '{"violates": false, "categories": []}'

    def __init__(self, argv, ready_key):
        self.kind = "mage" if "bihaba-mage" in argv[0] else "te"
        self.p = _Proc()
        LOG.append("buka " + self.kind)

    def ask(self, req, done, toks=None):
        if req.get("cmd") == "bake":
            return {"baked": True}
        if self.kind == "te":
            if self.vonis is None:
                return {"done": True, "error": "rusak"}
            toks.extend(ord(c) for c in self.vonis)
            return {"done": True}
        LOG.append("gambar " + "".join(map(chr, req["ids"])))
        for i in range(req["steps"]):
            done({"step": i + 1, "of": req["steps"]})
        Path(req["out"]).write_bytes(b"\x89PNG")
        return {"done": True, "te_ms": 1.0, "dit_ms": 1.0, "vae_ms": 1.0}

    def close(self):
        LOG.append("tutup " + self.kind)


def pipa(d):
    p = object.__new__(krea.KreaPipeline)
    p.model_dir = p.te_dir = p.bin_dir = Path(d)
    p.tok, p.work, p.lock, p.name, p.last_used = _Tok(), d, threading.Lock(), "krea2", 0.0
    p.te = p.mage = p.progress = None
    return p


class TestKrea(unittest.TestCase):
    def setUp(self):
        LOG.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.out = os.path.join(self.tmp.name, "o.png")
        for m in (mage, krea):
            q = mock.patch.object(m, "_Daemon", _Fake)
            q.start()
            self.addCleanup(q.stop)
        self.addCleanup(self.tmp.cleanup)

    def vonis(self, v):
        q = mock.patch.object(_Fake, "vonis", v)
        q.start()
        self.addCleanup(q.stop)

    def test_order_and_files(self):
        p = pipa(self.tmp.name)
        r = p.generate_n("kapal", [self.out, self.out], [1, 2], 512, 512, 8)
        g = "gambar " + krea.PREFIX + "kapal" + krea.SUFFIX
        self.assertEqual(LOG, ["buka te", "tutup te", "buka mage", g, g])   # engine gerbang ditutup sebelum DiT dimuat
        self.assertFalse(r["blocked"])
        self.assertEqual(sorted(os.listdir(self.tmp.name)), ["o.png"])       # tidak ada berkas tertinggal
        self.assertIsNone(p.progress)
        p.generate("kapal", self.out, width=512, height=512)
        self.assertEqual(LOG.count("buka mage"), 1)                          # DiT tetap dimuat

    def test_gate_fail_closed(self):
        for v in ('{"violates": true, "categories": ["violence"]}', "bukan json", "{}", '{"violates": "false"}',
                  '{"violates": null}', "", None):
            LOG.clear()
            self.vonis(v)
            r = pipa(self.tmp.name).generate("x", self.out, width=512, height=512)
            self.assertTrue(r["blocked"], v)
            self.assertNotIn("buka mage", LOG, v)                            # DiT tidak pernah dimuat

    def test_ids_match_official_template(self):
        p = pipa(self.tmp.name)
        self.assertEqual(p.te_ids("ab"), [ord(c) for c in krea.PREFIX + "ab" + krea.SUFFIX])
        self.assertEqual(len(p.te_ids("a" * 5000)), 512 + 34 - 5 + len(krea.SUFFIX))

    def test_sizes(self):
        f = krea.KreaPipeline.size_problem
        for _, w, h in krea.KreaPipeline.SIZES:
            self.assertIsNone(f(w, h))
        for w, h in ((1000, 1000), (1536, 1024), (448, 1024), (2048, 1024)):
            self.assertIsNotNone(f(w, h))
        for _, w, h in mage.MagePipeline.SIZES:
            self.assertIsNone(mage.MagePipeline.size_problem(w, h))

    def test_dit_makes_room_for_gate(self):
        p = pipa(self.tmp.name)
        for room, n in ((None, 1), (40 * 2 ** 30, 1), (29 * 2 ** 30, 2)):    # 29 GB: sisa di samping 35B MoE pada Mac 64 GB
            LOG.clear()
            p._stop("mage"); p.mem_room = room
            LOG.clear()
            p.generate("a", self.out, width=512, height=512)
            p.generate("b", self.out, width=512, height=512)
            self.assertEqual(LOG.count("buka mage"), n, room)
            if n == 2:
                i = [k for k, x in enumerate(LOG) if x == "buka te"][1]
                self.assertEqual(LOG[i - 1], "tutup mage")                   # DiT dilepas SEBELUM gerbang kedua menyala

    def test_gate_start_retried_once_without_dit(self):
        p = pipa(self.tmp.name)
        p.generate("a", self.out, width=512, height=512)
        asli, kali = krea.KreaPipeline.start_te, []

        def rapuh(s, *a):
            kali.append(s.mage is not None)
            if len(kali) == 1:
                raise RuntimeError("engine berhenti")
            asli(s, *a)
        with mock.patch.object(krea.KreaPipeline, "start_te", rapuh):
            self.assertFalse(p.generate("b", self.out, width=512, height=512)["blocked"])
        self.assertEqual(kali, [True, False])
        with mock.patch.object(krea.KreaPipeline, "start_te", side_effect=RuntimeError("mati")) as m:
            p._stop("mage")
            with self.assertRaises(RuntimeError):                            # tanpa DiT: tidak diulang, tidak ada gambar
                p.generate("c", self.out, width=512, height=512)
            self.assertEqual(m.call_count, 1)

    def test_dead_engine_says_why(self):
        for kode, harap in (("import sys; sys.stderr.write('✗ bobot rusak\\n'); sys.exit(1)", ("kode keluar 1", "bobot rusak")),
                            ("import os; os.kill(os.getpid(), 9)", ("sinyal 9", "memori"))):
            with mock.patch("sys.stderr"), self.assertRaises(RuntimeError) as e:
                REAL_DAEMON([sys.executable, "-c", kode], "ready")
            for h in harap:
                self.assertIn(h, str(e.exception))

    def test_failed_engine_not_reused(self):
        p = pipa(self.tmp.name)
        with mock.patch.object(_Fake, "ask", side_effect=RuntimeError("engine berhenti")):
            with self.assertRaises(RuntimeError):
                p.generate("x", self.out, width=512, height=512)
        self.assertIsNone(p.te)
        self.assertIsNone(p.mage)

    def test_class_and_memory_budget(self):
        from bihaba_serve import daemon as dm
        from bihaba_serve.server import image_info
        d = Path(self.tmp.name)
        self.assertIs(dm.image_class(str(d)), mage.MagePipeline)
        (d / krea.WEIGHTS).write_bytes(b"")
        self.assertIs(dm.image_class(str(d)), krea.KreaPipeline)
        self.assertEqual(image_info(str(d))["steps"], 8)
        self.assertIn("Krea 2 Community License Agreement", image_info(str(d))["license"])
        pool = object.__new__(dm.ModelPool)
        pool.image_spec, pool.active, pool.mem_budget = str(d), None, 8 * 2 ** 30
        with self.assertRaises(MemoryError):
            pool.get_image()
        json.dumps(image_info(str(d)))


if __name__ == "__main__":
    unittest.main()
