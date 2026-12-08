"""Ratakan awal blok data shard .safetensors ke kelipatan 64 byte, agar engine bisa memetakan bobot langsung ke buffer
Metal (zero-copy) tanpa menyalin tensor yang tidak selaras.

Bukan mutasi di tempat. Setiap shard ditulis ulang sebagai salinan di folder yang sama (`<nama>.align_tmp`), lalu
salinan itu di-fsync dan menggantikan file asli lewat `os.replace` (rename atomik), dan foldernya ikut di-fsync:
- pembaca yang sudah membuka atau memetakan shard (mlx-lm, engine lain) tetap memegang file lama yang utuh sampai
  ditutup; pembaca baru mendapat file baru yang utuh. Tidak pernah ada file setengah jadi, jadi tidak perlu kunci.
- bila proses terhenti di tengah (Ctrl-C, error, listrik), file asli tidak tersentuh; salinan sementara dihapus saat
  keluar atau pada pemanggilan berikutnya.
- isi tensor tidak berubah: offset tensor dihitung dari awal blok data, jadi header JSON tetap sama byte demi byte;
  yang ditambah hanya spasi di ujung header (diizinkan spesifikasi safetensors).
Biaya: ruang kosong sementara ±1 shard. `verify=True` menghitung SHA-256 blok data sebelum (dari sumber) dan sesudah
(dari salinan yang sudah di-fsync) lalu membandingkannya sebelum mengganti file.

Shard berupa symlink (cache HuggingFace: blobs/<hash>) dilewati: menulis ulang blob membuat isinya tidak lagi cocok
dengan nama hash-nya, dan mengganti symlink dengan file nyata menggandakan pemakaian disk. Unduh dengan
`--local-dir` (file nyata) bila ingin menyelaraskan.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
from pathlib import Path

ALIGN = 64
TMP_SUFFIX = ".align_tmp"
COPY_CHUNK = 64 << 20


def _fsync_dir(d: Path) -> None:
    try:
        fd = os.open(str(d), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _copy(src, dst, n: int, h) -> None:
    """Salin tepat n byte dari src ke dst (h: hash opsional atas byte yang disalin)."""
    left = n
    while left > 0:
        buf = src.read(min(COPY_CHUNK, left))
        if not buf:
            raise IOError("file berakhir sebelum blok data selesai")
        if h is not None:
            h.update(buf)
        dst.write(buf)
        left -= len(buf)


def _hash_payload(path: Path, start: int) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        f.seek(start)
        while True:
            buf = f.read(COPY_CHUNK)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _read_header(fp: Path) -> tuple[int, bytes, int]:
    """(panjang header, header, panjang blok data) dengan validasi: JSON objek, offset tensor di dalam blok data."""
    size = fp.stat().st_size
    with fp.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError("bukan safetensors (terlalu pendek)")
        hlen = struct.unpack("<Q", raw)[0]
        if 8 + hlen > size:
            raise ValueError("panjang header melebihi ukuran file")
        hdr = f.read(hlen)
    meta = json.loads(hdr)
    if not isinstance(meta, dict):
        raise ValueError("header bukan objek JSON")
    payload = size - 8 - hlen
    for k, v in meta.items():
        if k == "__metadata__":
            continue
        try:
            a, b = v["data_offsets"]
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"tensor {k} tanpa data_offsets yang sah")
        if not (0 <= a <= b <= payload):
            raise ValueError(f"offset tensor {k} di luar blok data")
    return hlen, hdr, payload


def align_shard(fp: Path, verify: bool = False, check: bool = False, log=print) -> str:
    """Satu shard. Hasil: "aligned" (sudah selaras), "needs" (check), "done", "skipped"."""
    if fp.is_symlink():
        log(f"  ↷ {fp.name}: symlink (cache HuggingFace?) — dilewati agar blob cache tetap cocok dengan hash-nya")
        return "skipped"
    hlen, hdr, payload = _read_header(fp)
    data_off = 8 + hlen
    if data_off % ALIGN == 0:
        log(f"  ✓ {fp.name}: sudah selaras (data_off={data_off})")
        return "aligned"
    pad = ALIGN - data_off % ALIGN
    if check:
        log(f"  ✗ {fp.name}: data_off={data_off} — perlu +{pad} B")
        return "needs"
    size = fp.stat().st_size
    free = shutil.disk_usage(fp.parent).free
    if free < size + (64 << 20):
        raise OSError(f"ruang disk kurang ({free >> 30} GB bebas, butuh ±{(size >> 30) + 1} GB sementara)")
    tmp = fp.with_name(fp.name + TMP_SUFFIX)
    h_src = hashlib.sha256() if verify else None
    try:
        with fp.open("rb") as src, tmp.open("wb") as out:
            src.seek(data_off)
            out.write(struct.pack("<Q", hlen + pad))
            out.write(hdr)
            out.write(b" " * pad)
            _copy(src, out, payload, h_src)
            out.flush()
            os.fsync(out.fileno())
        if tmp.stat().st_size != size + pad:
            raise IOError(f"ukuran salinan {tmp.stat().st_size} ≠ {size + pad}")
        h2, hdr2, payload2 = _read_header(tmp)
        if hdr2.rstrip(b" ") != hdr.rstrip(b" ") or payload2 != payload or (8 + h2) % ALIGN:
            raise IOError("header salinan tidak sesuai")
        if verify:
            a, b = h_src.hexdigest(), _hash_payload(tmp, 8 + h2)
            if a != b:
                raise IOError(f"SHA-256 blok data berbeda ({a[:16]} ≠ {b[:16]})")
        shutil.copymode(fp, tmp)
        os.replace(tmp, fp)
        _fsync_dir(fp.parent)
    finally:
        if tmp.exists():
            tmp.unlink()
    log(f"  ✓ {fp.name}: +{pad} B → data_off={data_off + pad}" + (f" | SHA-256 data {h_src.hexdigest()} (sama)" if verify else ""))
    return "done"


def align_model_dir(model_dir: str | Path, verify: bool = False, check: bool = False, log=print) -> int:
    """Semua shard di folder. Hasil 0 bila semua selaras / berhasil, 1 bila ada yang gagal atau (check) perlu."""
    p = Path(model_dir).expanduser().resolve()
    shards = sorted(x for x in p.glob("*.safetensors"))
    if not shards:
        log(f"Tidak ada .safetensors di {p}")
        return 1
    for stale in p.glob("*.safetensors" + TMP_SUFFIX):   # sisa pemanggilan yang terhenti
        stale.unlink()
        log(f"  ⌫ {stale.name}: sisa salinan sementara dihapus")
    log(f"▸ {p.name} ({len(shards)} shard){' — hanya cek' if check else ''}")
    rc = 0
    for fp in shards:
        try:
            r = align_shard(fp, verify=verify, check=check, log=log)
            if r == "needs":
                rc = 1
        except (OSError, ValueError) as e:
            log(f"  ✗ {fp.name}: {e} — file asli tidak diubah")
            rc = 1
    return rc
