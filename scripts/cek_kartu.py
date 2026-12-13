#!/usr/bin/env python3
"""Uji kartu Bihaba Modular terhadap golden (bihaba-golden/1). Tanpa server; engine dijalankan langsung.

  python3 scripts/cek_kartu.py [--modular ~/models/Bihaba-Modular-1-0.3B-preview-modular] [--mode base]

Tahap sekarang (P0/P1):
  1. Bank + kartu dibaca dan divalidasi (rank/layer/modul dari tensor), adapter mlx-lm dibaca sebagai pembanding.
  2. base_hash dihitung sesuai CARD_FORMAT §4 dan dibandingkan dengan meta.json (juga membuktikan definisi hash kita
     sama dengan milik trainer).
  3. Mode base: engine TANPA kartu, greedy 48 token untuk tiap prompt golden (token id dari golden, tanpa templat),
     dibandingkan dengan golden modes.base. Dijalankan dua kali: dengan spekulasi (bawaan server) dan tanpa.
Mode runtime/merged menyusul setelah kernel kartu ada di engine.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from bihaba_serve import cards as C              # noqa: E402
from bihaba_serve.daemon import EngineDaemon, engine_env, find_engine_binary   # noqa: E402
from bihaba_serve.detector import detect_model   # noqa: E402


def cut_at_stop(ids, stops):
    out = []
    for t in ids:
        out.append(t)
        if t in stops:
            break
    return out


def find_margins(entry):
    """top1_top2_margin per posisi greedy (golden v0.8.2+); cari di beberapa letak yang mungkin."""
    for k in ("top1_top2_margin", "margins"):
        v = entry.get(k)
        if isinstance(v, list):
            return v
        if isinstance(entry.get("logits"), dict) and isinstance(entry["logits"].get(k), list):
            return entry["logits"][k]
    return None


def compare(got, ref):
    n = 0
    while n < min(len(got), len(ref)) and got[n] == ref[n]:
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modular", default="~/models/Bihaba-Modular-1-0.3B-preview-modular")
    ap.add_argument("--golden", default=None, help="folder golden (bawaan: <modular>/golden/golden-<kartu>)")
    ap.add_argument("--kartu", default=None, help="kartu yang diuji (bawaan: dari nama folder golden, atau kartu pertama)")
    ap.add_argument("--toleransi", type=float, default=0.35,
                    help="beda token di posisi dengan selisih top1-top2 golden di bawah ini = nyaris seri (sah). "
                         "Acuan: runtime vs merged milik trainer sendiri berselisih logit 0,25–0,31")
    a = ap.parse_args()
    root = Path(a.modular).expanduser()
    ok = True

    # 1) bank + kartu
    bank = C.load_bank(root / "cards")
    print(f"▸ bank {bank.path}: format {bank.meta.get('format')}, kartu {list(bank.cards)}")
    for c in bank.cards.values():
        print(f"  ✓ {c.summary()}")
    for n in bank.notes:
        print(f"  ! {n}")
    for d in sorted((root / "cards-mlx").glob("*")) if (root / "cards-mlx").exists() else []:
        try:
            m = C.load_card(d)
            nat = bank.cards.get(m.name.split("-")[0])
            same = nat is not None and set(nat.modules) == set(m.modules) and nat.rank == m.rank
            print(f"  ✓ mlx-lm {m.summary()}" + (" — modul & rank sama dengan kartu native" if same else ""))
        except C.CardError as exc:
            print(f"  ✗ mlx-lm {d.name}: {exc}")
            ok = False

    # 2) base_hash
    base = root / "base"
    t0 = time.monotonic()
    got = C.base_hash(base, use_cache=False)
    dt = time.monotonic() - t0
    want = bank.meta.get("base_hash")
    match = got == want
    print(f"▸ base_hash {got[:23]}… ({dt:.1f} s) {'✓ cocok dengan meta.json' if match else '✗ BEDA dari ' + str(want)}")
    ok &= match
    for c in bank.cards.values():
        try:
            for w in C.check_card_for_base(c, base):
                print(f"  ! {w}")
        except C.CardError as exc:
            print(f"  ✗ {exc}")
            ok = False

    sel = a.kartu
    if not sel and a.golden:
        nm = Path(a.golden).name
        sel = nm[len("golden-"):] if nm.startswith("golden-") and nm[len("golden-"):] in bank.cards else None
    sel = sel or next(iter(bank.cards))
    if sel not in bank.cards:
        raise SystemExit(f"kartu {sel!r} tidak ada di bank ({', '.join(bank.cards)})")
    gdir = Path(a.golden).expanduser() if a.golden else root / "golden" / f"golden-{sel}"
    g = json.loads((gdir / "golden.json").read_text())

    # 3) engine memuat kartu (P1 sisi engine) — hasil harus sama dengan pembacaan Python
    import subprocess
    binp = find_engine_binary("transformer", ROOT)

    def engine(*extra):
        r = subprocess.run([str(binp), str(base), *extra], capture_output=True, text=True, env=engine_env(binp), timeout=300)
        rows = [json.loads(ln) for ln in r.stdout.splitlines() if ln.startswith("{")]
        return r.returncode, rows, r.stderr

    for c in bank.cards.values():
        rc, rows, err = engine("--card", f"{c.name}={c.path}", "--card-check")
        row = next((x for x in rows if x.get("card") == c.name), None)
        want = {"modules": len(c.modules), "rank": c.rank, "first": c.layers[0], "last": c.layers[-1]}
        got = {k: row.get(k) for k in want} if row else None
        same = rc == 0 and got == want and abs(row.get("scale", 0) - c.scale) < 1e-6
        print(f"▸ engine memuat kartu {c.name}: " + (f"✓ {got}, scale {row['scale']:g}" if same
              else f"✗ rc {rc}, engine {got}, python {want}\n{err[-600:]}"))
        ok &= same

    # 4) kernel kartu vs vektor golden (P2)
    kn = g.get("kernel") or {}
    gst = gdir / "golden.safetensors"
    if kn and gst.exists():
        mod = kn["module"]
        layer = int(mod.split("layers.")[1].split(".")[0])
        key = mod.rsplit(".", 1)[-1]
        mult = float(kn.get("scale", 1.0)) * float(kn.get("alpha", 1.0))
        rc, rows, err = engine("--lora-test", str(gst), "--lora-layer", str(layer), "--lora-key", key, "--lora-mult", str(mult))
        r = next((x for x in rows if x.get("lora_test")), None)
        if rc != 0 or not r:
            print(f"▸ kernel kartu: ✗ engine gagal (rc {rc})\n{err[-800:]}")
            ok = False
        else:
            # golden tersimpan bf16 (8 bit mantisa): 1 ulp di |y| maks = y_max·2^-7. Toleransi 2 ulp.
            tol = max(0.01, 2 * r["y_max"] * 2 ** -7)
            k_ok = r["err_delta"] <= tol and r["err_lora"] <= r["err_base"] + tol
            print(f"▸ kernel kartu {mod} (M={r['M']}, K={r['K']}, rank {r['R']}, N={r['N']}, mult {r['mult']:g}): "
                  f"{'✓' if k_ok else '✗'} galat suku kartu {r['err_delta']:.4f} (besar suku kartu maks {r['delta_max']:.3f}), "
                  f"y_base {r['err_base']:.4f}, y_lora {r['err_lora']:.4f}; toleransi {tol:.4f} (2 ulp bf16 di |y| {r['y_max']:.2f}); "
                  f"acuan trainer {kn.get('self_check_max_abs_err', '?')}")
            ok &= k_ok
    else:
        print("▸ kernel kartu: golden tanpa vektor kernel — dilewati")

    # 5) golden: base / runtime (bongkar pasang) / lebur
    stops = set(g["decoding"].get("stop_ids") or [])
    max_new = int(g["decoding"].get("max_new", 48))
    info = detect_model(base)
    card0 = bank.cards[sel]
    print(f"▸ golden {gdir.name}: {len(g['prompts'])} prompt, greedy {max_new}; engine {info.engine}, model_type {info.model_type}")
    speed = {}

    def check(d, p, mode, cards_req):
        """Satu generasi greedy, dibandingkan dengan golden modes[mode]; kembali (lulus, tok/s)."""
        entry = g["modes"][mode][p["id"]]
        ref, margins = entry["greedy"], find_margins(entry)
        raw, st = [], {}
        for ev in d.stream_prompt_ids(list(p["ids"]), max_tokens=max_new, temperature=0.0, seed=0, cards=cards_req):
            if ev.get("done"):
                raw, st = ev.get("raw_ids") or [], ev.get("stats") or {}
            elif "error" in ev:
                print(f"    ✗ {p['id']} ({mode}): {ev['error']}")
                return False, None
        got_ids = cut_at_stop(raw, stops)[:max_new]
        n = compare(got_ids, ref)
        same = got_ids == ref
        mg = margins[n] if (not same and margins and n < len(margins)) else None
        near = mg is not None and mg < a.toleransi
        tps = st.get("decode_tps") or st.get("tps")
        mark = "✓" if same else ("~" if near else "✗")
        line = f"    {mark} {p['id']:12} {mode:8} {n}/{len(ref)} token sama" + (f", decode {tps:.0f} tok/s" if tps else "")
        if not same:
            line += f" — beda di posisi {n}: kita {got_ids[n:n + 4]} vs golden {ref[n:n + 4]}"
            if mg is not None:
                line += f"; selisih top1-top2 golden {mg:.3f} " + ("< toleransi → nyaris seri, sah" if near else "≥ toleransi → BUG")
        print(line)
        if tps:
            speed.setdefault(mode, []).append(tps)
        return same or near, tps

    variants = [
        ("A. engine tanpa kartu", {}, [("base", None)]),
        (f"B. kartu {card0.name} termuat (bongkar pasang per request)", {"cards": [(card0.name, card0.path, None)]},
         [("base", None), ("runtime", {card0.name: 1.0}), ("base", None)]),
        (f"C. varian lebur {card0.name} (α 1)", {"cards": [(card0.name, card0.path, None)], "merge": {card0.name: 1.0}},
         [("merged", None)]),
        # P4: jalur kartu tidak terfusi (P3) sebagai pembanding ketepatan & kecepatan
        (f"B0. kartu {card0.name}, TANPA fusi (BIHABA_LORA_FUSE=0)", {"cards": [(card0.name, card0.path, None)],
                                                                      "_env": {"BIHABA_LORA_FUSE": "0"}},
         [("runtime", {card0.name: 1.0})]),
    ]
    for title, kw, seq in variants:
        kw = dict(kw)
        env_over = kw.pop("_env", {})
        if any(m not in g["modes"] for m, _ in seq):
            print(f"  ── {title}: golden tanpa mode {[m for m, _ in seq]} — dilewati")
            continue
        for spec in ((7,) if env_over else (7, 0)):
            print(f"  ── {title}, spekulasi {'aktif' if spec else 'mati'}")
            old = {k: os.environ.get(k) for k in env_over}
            os.environ.update(env_over)
            try:
                d = EngineDaemon(info, ROOT, max_spec=spec, session_cache=False, **kw)
            finally:
                for k, v in old.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
            mode_key = "runtime_tanpa_fusi" if env_over else None
            try:
                for p in g["prompts"]:
                    for mode, cards_req in seq:
                        good, tps = check(d, p, mode, cards_req)
                        ok &= good
                        if mode_key and tps:                       # pisahkan kecepatan tanpa fusi dari runtime terfusi
                            speed[mode].pop()
                            speed.setdefault(mode_key, []).append(tps)
            finally:
                d.close()
    # D. SEMUA kartu resident: ganti kartu per request tanpa reload; token kartu uji tetap = golden-nya; komposisi
    #    semua kartu α 1 = EKSPERIMENTAL (lab masih mengukur manfaatnya) → hanya dilaporkan, tanpa golden.
    others = [c for c in bank.cards.values() if c.name != card0.name]
    if others and "runtime" in g["modes"] and "base" in g["modes"]:
        allc = [(c.name, c.path, None) for c in bank.cards.values()]
        comp = {c.name: 1.0 for c in bank.cards.values()}
        print(f"  ── D. semua kartu resident ({', '.join(bank.cards)}), ganti per request; komposisi = EKSPERIMENTAL")
        d = EngineDaemon(info, ROOT, max_spec=7, session_cache=False, cards=allc)
        swap = {}
        try:
            for p in g["prompts"]:
                ok &= check(d, p, "base", None)[0]
                ok &= check(d, p, "runtime", {card0.name: 1.0})[0]
                for c in others + [None]:
                    req = comp if c is None else {c.name: 1.0}
                    lab = "komposisi" if c is None else c.name
                    raw, st = [], {}
                    for ev in d.stream_prompt_ids(list(p["ids"]), max_tokens=max_new, temperature=0.0, seed=0, cards=req):
                        if ev.get("done"):
                            st = ev.get("stats") or {}
                    swap.setdefault(lab, []).append((st.get("prefill_ms"), st.get("tps")))
                ok &= check(d, p, "runtime", {card0.name: 1.0})[0]   # kembali ke kartu uji: tetap = golden
                ok &= check(d, p, "base", None)[0]
        finally:
            d.close()
        for lab, rows in swap.items():
            pf = [r[0] for r in rows if r[0] is not None]
            tp = [r[1] for r in rows if r[1]]
            print(f"    • {lab}: prefill setelah ganti kartu median {sorted(pf)[len(pf) // 2] if pf else 0:.1f} ms, "
                  f"decode median {sorted(tp)[len(tp) // 2] if tp else 0:.0f} tok/s"
                  + (" (EKSPERIMENTAL, tanpa golden)" if lab == "komposisi" else " (tanpa golden kartu ini di sini)"))
    if speed:
        med = {m: sorted(v)[len(v) // 2] for m, v in speed.items()}
        line = ", ".join(f"{m} {v:.0f}" for m, v in med.items())
        print(f"▸ decode median (tok/s): {line}")
        if "runtime" in med and "merged" in med:
            ov = (1 - med["runtime"] / med["merged"]) * 100
            print(f"  overhead kartu runtime (terfusi) vs lebur: {ov:.1f}% (target P4 ≤ 10–15%)")
            if "runtime_tanpa_fusi" in med:
                print(f"  overhead tanpa fusi (P3): {(1 - med['runtime_tanpa_fusi'] / med['merged']) * 100:.1f}%")
    print("LULUS" if ok else "GAGAL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
