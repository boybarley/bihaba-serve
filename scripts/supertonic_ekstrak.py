#!/usr/bin/env python3
"""Bahan port Metal Supertonic 3: graf rinci, bobot safetensors, dan acuan masukan/keluaran tiap modul.

  ~/tts-env/bin/python scripts/supertonic_ekstrak.py ~/models/supertonic-3 [~/bihaba-acuan/supertonic]

Menulis ke folder keluaran:
  graph_<modul>.txt       semua node berurutan: op, masukan, keluaran, atribut (kernel, dilasi, pad, grup, perm,
                          axis, epsilon, …); konstanta kecil ditulis nilainya; daftar bobot + bentuk + dtype
  <modul>.safetensors     bobot (initializer) apa adanya, nama ONNX dipertahankan (penulis safetensors minimal,
                          tanpa paket tambahan)
  ref/<modul>_<n>.npz     masukan & keluaran setiap pemanggilan sesi ONNX selama SDK resmi mensintesis kalimat uji
                          (disadap di onnxruntime.InferenceSession.run: id teks, vektor gaya, tiap langkah flow, vocoder)
  ref/meta.json           urutan pemanggilan, kalimat, suara, bahasa, durasi
  sdk_src.txt             kode Python paket `supertonic` (preprocessing teks & gaya suara, untuk di-port)
"""
from __future__ import annotations

import inspect
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

KALIMAT = "Selamat malam. Pelabuhan Ulee Lheue menjadi titik penyeberangan utama menuju Pulau Weh."
ST_DT = {np.float32: "F32", np.float16: "F16", np.int64: "I64", np.int32: "I32", np.uint8: "U8", np.bool_: "BOOL",
         np.float64: "F64", np.int8: "I8"}


def tulis_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header, off, blobs = {}, 0, []
    for k, a in tensors.items():
        a = np.ascontiguousarray(a)
        dt = ST_DT.get(a.dtype.type)
        if dt is None:
            continue
        b = a.tobytes()
        header[k] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b); off += len(b)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h))); f.write(h)
        for b in blobs:
            f.write(b)


def dump_graph(onnx_path: Path, out: Path) -> dict[str, np.ndarray]:
    import onnx
    from onnx import helper, numpy_helper
    m = onnx.load(str(onnx_path))
    g = m.graph
    inits = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    sh = lambda v: [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]   # noqa: E731
    lines = [f"# {onnx_path.name}: {len(g.node)} node, {sum(a.size for a in inits.values()) / 1e6:.2f}M parameter",
             "## masukan"] + [f"  {i.name} {sh(i)}" for i in g.input if i.name not in inits] + \
            ["## keluaran"] + [f"  {o.name} {sh(o)}" for o in g.output] + ["## bobot"] + \
            [f"  {k} {list(a.shape)} {a.dtype}" for k, a in inits.items()] + ["## node"]
    for i, n in enumerate(g.node):
        attrs = []
        for a in n.attribute:
            v = helper.get_attribute_value(a)
            if a.type == onnx.AttributeProto.TENSOR:
                arr = numpy_helper.to_array(v)
                v = arr.tolist() if arr.size <= 16 else f"tensor{list(arr.shape)}"
            elif isinstance(v, bytes):
                v = v.decode(errors="replace")
            attrs.append(f"{a.name}={v}")
        lines.append(f"{i:4d} {n.op_type:<18} {list(n.input)} -> {list(n.output)}" + (f"  {' '.join(attrs)}" if attrs else ""))
    out.write_text("\n".join(lines) + "\n")
    return inits


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    mdir = Path(sys.argv[1]).expanduser()
    od = Path(sys.argv[2]).expanduser() if len(sys.argv) > 2 else Path.home() / "bihaba-acuan" / "supertonic"
    (od / "ref").mkdir(parents=True, exist_ok=True)

    # 1–2. graf & bobot
    for f in sorted((mdir / "onnx").glob("*.onnx")):
        inits = dump_graph(f, od / f"graph_{f.stem}.txt")
        tulis_safetensors(od / f"{f.stem}.safetensors", inits)
        print(f"✓ {f.stem}: {len(inits)} bobot → graph_{f.stem}.txt, {f.stem}.safetensors")

    # 3. acuan: sadap InferenceSession.run selama SDK mensintesis
    import onnxruntime as ort
    calls = []
    asli = ort.InferenceSession.run

    def sadap(self, output_names, input_feed, *a, **kw):
        out = asli(self, output_names, input_feed, *a, **kw)
        nama = Path(getattr(self, "_model_path", "") or "").stem or f"sesi{id(self) % 1000}"
        k = sum(1 for c in calls if c[0] == nama)
        names = [o.name for o in self.get_outputs()] if not output_names else list(output_names)
        arrs = {f"in_{n}": np.asarray(v) for n, v in input_feed.items()}
        arrs.update({f"out_{n}": np.asarray(v) for n, v in zip(names, out)})
        np.savez(od / "ref" / f"{nama}_{k}.npz", **arrs)
        calls.append((nama, k, {n: list(np.asarray(v).shape) for n, v in arrs.items()}))
        return out

    ort.InferenceSession.run = sadap
    from supertonic import TTS
    params = inspect.signature(TTS).parameters
    kw = next(({k: str(mdir)} for k in ("model_dir", "model_path", "assets_dir", "onnx_dir") if k in params),
              {"auto_download": True})
    tts = TTS(**kw)
    style = tts.get_voice_style(voice_name="F1")
    wav, dur = tts.synthesize(KALIMAT, voice_style=style, lang="id")
    a = np.asarray(wav, dtype=np.float32).reshape(-1)
    np.save(od / "ref" / "wav_akhir.npy", a)
    meta = {"kalimat": KALIMAT, "suara": "F1", "bahasa": "id", "durasi": float(np.asarray(dur).reshape(-1)[0]),
            "sampel": int(a.size), "panggilan": [{"modul": c[0], "ke": c[1], "bentuk": c[2]} for c in calls]}
    (od / "ref" / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(f"✓ acuan: {len(calls)} pemanggilan ONNX → ref/ (" +
          ", ".join(f"{m}×{sum(1 for c in calls if c[0] == m)}" for m in dict.fromkeys(c[0] for c in calls)) + ")")

    # 4. kode SDK
    import supertonic
    root = Path(supertonic.__file__).parent
    with open(od / "sdk_src.txt", "w") as f:
        for py in sorted(root.rglob("*.py")):
            f.write(f"===== {py.relative_to(root)}\n{py.read_text(errors='replace')}\n")
    for extra in sorted(mdir.glob("*.json")) + sorted((mdir / "voice_styles").glob("F1.json"))[:1]:
        with open(od / "sdk_src.txt", "a") as f:
            txt = extra.read_text(errors="replace")
            f.write(f"===== (aset) {extra.name} ({len(txt)} karakter)\n{txt[:3000]}\n")
    print(f"✓ kode SDK → sdk_src.txt ({(od / 'sdk_src.txt').stat().st_size // 1024} KB)")
    print(f"semua di {od}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
