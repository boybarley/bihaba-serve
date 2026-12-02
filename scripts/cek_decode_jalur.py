#!/usr/bin/env python3
"""Pisahkan sumber selisih decode bergambar: jalur daemon vs spekulasi vs MRoPE (1.8.4.dev1).

  python3 scripts/cek_decode_jalur.py ~/models/Qwythos-9B-Claude

banding_vision (daemon): decode bergambar 54 tok/s; uji_semua --vision-gen (engine, tanpa daemon, tanpa spekulasi):
56.4; bench teks engine: 57. Di sini, lewat daemon yang sama, 64 token greedy (seperti banding_vision):
  gambar × max_spec {7 (default), 0}  dan  teks saja × max_spec {7, 0}
dicetak tok/s decode engine (stats.tps), tok/step (penerimaan spekulasi) dan waktu dinding per token di Python.
"""
import base64
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from bihaba_serve.daemon import EngineDaemon  # noqa: E402
from bihaba_serve.detector import detect_model  # noqa: E402

TANYA = "Deskripsikan gambar ini secara rinci."


def run(d, msgs, n=64):
    t0 = time.perf_counter()
    first = None
    stats = {}
    for ev in d.stream_tokens(msgs, max_tokens=n, temperature=0.0):
        if "error" in ev:
            raise SystemExit(f"error: {ev['error']}")
        if "delta" in ev and first is None:
            first = time.perf_counter()
        if ev.get("done"):
            stats = ev["stats"]
    end = time.perf_counter()
    k = max(1, int(stats.get("tokens", n)) - 1)
    wall = (end - first) * 1000.0 / k if first else 0.0
    return stats, wall


def main() -> int:
    mdir = Path(sys.argv[1]).expanduser()
    info = detect_model(mdir)
    img = Path.home() / "bihaba-acuan" / "vision" / "uji.png"
    url = "data:image/png;base64," + base64.b64encode(img.read_bytes()).decode()
    m_img = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": TANYA}]}]
    m_txt = [{"role": "user", "content": "Ceritakan secara rinci tentang lingkaran merah, persegi biru, dan segitiga hijau."}]
    for spec in (7, 0):
        d = EngineDaemon(info, REPO, enable_thinking=False, max_spec=spec)
        try:
            run(d, [{"role": "user", "content": "Halo"}], 8)            # pemanasan
            for nama, msgs in (("gambar", m_img), ("teks  ", m_txt)):
                for r in range(3):
                    d.clear_state()
                    st, wall = run(d, msgs)
                    print(f"max_spec={spec} {nama} #{r + 1}: decode engine {st.get('tps', 0):5.1f} tok/s | "
                          f"tok/step {st.get('tok_per_step', 0):.2f} (draf {st.get('accepted', '?')}/{st.get('proposed', '?')}) | dinding Python {wall:5.2f} ms/token "
                          f"({1000.0 / wall if wall else 0:5.1f} tok/s) | {st.get('tokens')} token")
        finally:
            d.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
