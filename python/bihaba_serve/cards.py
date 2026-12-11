"""Kartu Bihaba Modular (format `bihaba-card/1`): pembaca bank/kartu, validasi, dan sidik jari base. Stdlib saja.

Kontrak: CARD_FORMAT.md milik bihaba-trainer. Prinsip di sini:
- rank, layer, dan modul dibaca DARI TENSOR (bukan dari meta.json) — kartu berikutnya bisa rank 64 / layer lain;
  meta.json hanya dicek konsisten dan selisihnya dilaporkan.
- base_hash = sha256 atas semua *.safetensors base, urut nama; per file: nama file lalu seluruh byte-nya
  (CARD_FORMAT §4). Kartu dengan base_hash berbeda DITOLAK. Hasil hash di-cache per (path, ukuran, mtime) karena
  menghitung ulang 0,6 GB tiap start memakan ±1–2 s.
- Format mlx-lm (adapters.safetensors: `<path>.lora_a` / `.lora_b`, skala di adapter_config.json) juga dibaca,
  sebagai pembanding.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

FORMAT = "bihaba-card/1"
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


class CardError(Exception):
    pass


def st_header(path: str | Path) -> dict:
    """Header JSON sebuah file safetensors (tanpa membaca isi tensor)."""
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise CardError(f"{path}: bukan safetensors (terlalu pendek)")
        n = struct.unpack("<Q", raw)[0]
        if n <= 0 or n > 64 * 1024 * 1024:
            raise CardError(f"{path}: header safetensors tidak wajar ({n} byte)")
        try:
            return json.loads(f.read(n))
        except ValueError as exc:
            raise CardError(f"{path}: header safetensors rusak: {exc}") from None


def _meta_value(v: str):
    """Metadata safetensors selalu string; nilai non-string disimpan sebagai JSON (CARD_FORMAT §2)."""
    try:
        return json.loads(v)
    except (ValueError, TypeError):
        return v


@dataclass
class Module:
    path: str            # mis. model.layers.9.self_attn.q_proj
    layer: int
    key: str             # q_proj, k_proj, …
    din: int
    dout: int
    a: str               # nama tensor A (in, rank)
    b: str               # nama tensor B (rank, out)


@dataclass
class Card:
    name: str
    path: Path
    kind: str                    # "native" | "mlx"
    rank: int
    scale: float
    modules: dict[str, Module]
    base_hash: str | None = None
    version: str | None = None
    meta: dict = field(default_factory=dict)
    nbytes: int = 0

    @property
    def layers(self) -> list[int]:
        return sorted({m.layer for m in self.modules.values()})

    @property
    def keys(self) -> list[str]:
        return sorted({m.key for m in self.modules.values()})

    def summary(self) -> str:
        ls = self.layers
        span = f"{ls[0]}–{ls[-1]}" if ls and ls == list(range(ls[0], ls[-1] + 1)) else ",".join(map(str, ls))
        return (f"{self.name} ({self.kind}{', ' + self.version if self.version else ''}): rank {self.rank}, "
                f"scale {self.scale:g}, layer {span}, {len(self.modules)} modul [{' '.join(self.keys)}], "
                f"{self.nbytes / 1e6:.1f} MB")


def _modules_from_header(h: dict, sfx_a: str, sfx_b: str, path: Path) -> tuple[dict[str, Module], int]:
    names = [k for k in h if k != "__metadata__"]
    mods: dict[str, Module] = {}
    rank = None
    for k in names:
        if not k.endswith(sfx_a):
            continue
        mpath = k[: -len(sfx_a)]
        kb = mpath + sfx_b
        if kb not in h:
            raise CardError(f"{path.name}: {k} tanpa pasangan {kb}")
        ta, tb = h[k], h[kb]
        if ta.get("dtype") != "F32" or tb.get("dtype") != "F32":
            raise CardError(f"{path.name}: {mpath}: A/B harus F32 (dapat {ta.get('dtype')}/{tb.get('dtype')})")
        if len(ta["shape"]) != 2 or len(tb["shape"]) != 2:
            raise CardError(f"{path.name}: {mpath}: A/B harus 2 dimensi")
        din, r = ta["shape"]
        r2, dout = tb["shape"]
        if r != r2:
            raise CardError(f"{path.name}: {mpath}: rank A ({r}) ≠ rank B ({r2})")
        if rank is None:
            rank = r
        elif r != rank:
            raise CardError(f"{path.name}: rank tidak seragam ({rank} vs {r} di {mpath})")
        m = _LAYER.search(mpath)
        if not m:
            raise CardError(f"{path.name}: tidak menemukan nomor layer di {mpath}")
        mods[mpath] = Module(mpath, int(m.group(1)), mpath.rsplit(".", 1)[-1], din, dout, k, kb)
    orphans = [k for k in names if k.endswith(sfx_b) and k[: -len(sfx_b)] not in mods]
    if orphans:
        raise CardError(f"{path.name}: B tanpa A: {orphans[:3]}")
    if not mods:
        raise CardError(f"{path.name}: tidak ada tensor adapter (*{sfx_a})")
    return mods, int(rank)


def load_card(path: str | Path, name: str | None = None) -> Card:
    """Kartu native (`<domain>.safetensors`) atau folder/berkas adapter mlx-lm."""
    p = Path(path).expanduser()
    if p.is_dir():                                   # folder adapter mlx-lm
        st = p / "adapters.safetensors"
        if not st.exists():
            raise CardError(f"{p}: tidak ada adapters.safetensors")
        return _load_mlx(st, name or p.name)
    h = st_header(p)
    if any(k.endswith(".lora_a") for k in h):
        return _load_mlx(p, name or p.stem)
    meta = {k: _meta_value(v) for k, v in (h.get("__metadata__") or {}).items()}
    if meta.get("format") not in (None, FORMAT):
        raise CardError(f"{p.name}: format {meta.get('format')!r} tidak didukung (butuh {FORMAT})")
    mods, rank = _modules_from_header(h, ".a", ".b", p)
    if "scale" not in meta:
        raise CardError(f"{p.name}: metadata tanpa 'scale'")
    c = Card(name or str(meta.get("domain") or p.stem), p, "native", rank, float(meta["scale"]), mods,
             base_hash=meta.get("base_hash"), version=meta.get("version"), meta=meta, nbytes=p.stat().st_size)
    if meta.get("rank") is not None and int(meta["rank"]) != rank:
        raise CardError(f"{p.name}: metadata rank {meta['rank']} ≠ rank tensor {rank}")
    return c


def _load_mlx(st: Path, name: str) -> Card:
    h = st_header(st)
    mods, rank = _modules_from_header(h, ".lora_a", ".lora_b", st)
    cfg_p = st.parent / "adapter_config.json"
    scale = None
    if cfg_p.exists():
        cfg = json.loads(cfg_p.read_text())
        lp = cfg.get("lora_parameters") or {}
        scale = lp.get("scale", cfg.get("scale"))
    if scale is None:
        raise CardError(f"{st.parent.name}: adapter mlx-lm tanpa skala (adapter_config.json → lora_parameters.scale)")
    return Card(name, st, "mlx", rank, float(scale), mods, meta={"mlx": True}, nbytes=st.stat().st_size)


@dataclass
class Bank:
    path: Path
    meta: dict
    cards: dict[str, Card]
    notes: list[str]


def load_bank(path: str | Path) -> Bank:
    """Folder bank: meta.json + satu <domain>.safetensors per kartu. Selisih meta vs tensor dicatat di notes."""
    p = Path(path).expanduser()
    mp = p / "meta.json"
    if not mp.exists():
        raise CardError(f"{p}: tidak ada meta.json")
    meta = json.loads(mp.read_text())
    if meta.get("format") != FORMAT:
        raise CardError(f"{p}: format bank {meta.get('format')!r} tidak didukung (butuh {FORMAT})")
    cards, notes = {}, []
    for dom in meta.get("domains") or []:
        f = p / f"{dom}.safetensors"
        if not f.exists():
            raise CardError(f"{p}: kartu {dom!r} tercantum di meta.json tetapi {f.name} tidak ada")
        c = load_card(f, dom)
        if c.base_hash and meta.get("base_hash") and c.base_hash != meta["base_hash"]:
            raise CardError(f"{f.name}: base_hash kartu ≠ base_hash bank")
        c.base_hash = c.base_hash or meta.get("base_hash")
        if meta.get("rank") is not None and int(meta["rank"]) != c.rank:
            notes.append(f"{dom}: meta.json rank {meta['rank']}, tensor rank {c.rank} (yang dipakai: tensor)")
        cs = meta.get("crown_start")
        if cs is not None and c.layers and c.layers[0] != int(cs):
            notes.append(f"{dom}: meta.json crown_start {cs}, layer pertama di tensor {c.layers[0]} (yang dipakai: tensor)")
        if meta.get("keys") and sorted(meta["keys"]) != c.keys:
            notes.append(f"{dom}: meta.json keys {sorted(meta['keys'])}, tensor {c.keys} (yang dipakai: tensor)")
        cards[dom] = c
    if not cards:
        raise CardError(f"{p}: bank tanpa kartu (meta.json → domains kosong)")
    return Bank(p, meta, cards, notes)


# ── sidik jari base ────────────────────────────────────────────────────────────────────────────
def _cache_file() -> Path:
    return Path(os.environ.get("BIHABA_CACHE_DIR", "~/.cache/bihaba")).expanduser() / "base_hash.json"


def base_hash(base_dir: str | Path, use_cache: bool = True) -> str:
    """sha256 atas *.safetensors base, urut nama; per file: nama file (UTF-8) lalu seluruh byte (CARD_FORMAT §4)."""
    d = Path(base_dir).expanduser().resolve()
    files = sorted(d.glob("*.safetensors"), key=lambda q: q.name)
    if not files:
        raise CardError(f"{d}: tidak ada *.safetensors")
    sig = [[f.name, f.stat().st_size, f.stat().st_mtime_ns] for f in files]
    cf = _cache_file()
    cache = {}
    if use_cache and cf.exists():
        try:
            cache = json.loads(cf.read_text())
        except ValueError:
            cache = {}
        ent = cache.get(str(d))
        if ent and ent.get("sig") == sig:
            return ent["hash"]
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode("utf-8"))
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(8 << 20), b""):
                h.update(chunk)
    out = "sha256:" + h.hexdigest()
    if use_cache:
        cache[str(d)] = {"sig": sig, "hash": out}
        try:
            cf.parent.mkdir(parents=True, exist_ok=True)
            tmp = cf.with_suffix(".tmp")
            tmp.write_text(json.dumps(cache, indent=1))
            os.replace(tmp, cf)
        except OSError:
            pass
    return out


def base_bits(base_dir: str | Path) -> int | None:
    """Bit kuantisasi base dari config.json (None = tidak terkuantisasi, mis. bf16)."""
    try:
        cfg = json.loads((Path(base_dir).expanduser() / "config.json").read_text())
    except (OSError, ValueError):
        return None
    q = cfg.get("quantization") or cfg.get("quantization_config") or {}
    return int(q["bits"]) if isinstance(q, dict) and q.get("bits") else None


def check_card_for_base(card: Card, base_dir: str | Path, use_cache: bool = True) -> list[str]:
    """Wajib dipanggil sebelum memasang kartu. Melempar CardError bila base_hash beda; kembali: peringatan."""
    warns = []
    if card.base_hash:
        got = base_hash(base_dir, use_cache)
        if got != card.base_hash:
            raise CardError(f"kartu {card.name!r} dilatih untuk base {card.base_hash[:19]}…, base yang dimuat "
                            f"{got[:19]}… — ditolak (kartu di base lain menghasilkan keluaran rusak)")
    else:
        warns.append(f"kartu {card.name!r} tanpa base_hash (format mlx-lm): kecocokan base tidak bisa dicek")
    bits = base_bits(base_dir)
    if bits is not None and bits <= 4:
        warns.append(f"base {bits}-bit: model Bihaba Modular rusak di {bits}-bit kecuali kartunya dilatih di atas base "
                     f"{bits}-bit itu sendiri (base_hash berbeda)")
    return warns


NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def bank_card(root: str | Path, name: str) -> Card:
    """Kartu `name` dari bank di `root` untuk dimuat lewat API. Hanya nama (bukan path) yang diterima dari klien, dan
    berkas kartunya harus benar-benar berada di dalam `root` (symlink/'..' yang keluar dari folder ditolak)."""
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise CardError("nama kartu tidak valid (huruf, angka, _ . -; maks 64)")
    root_r = Path(root).expanduser().resolve()
    bank = load_bank(root_r)
    c = bank.cards.get(name)
    if c is None:
        raise CardError(f"kartu {name!r} tidak ada di bank (tersedia: {', '.join(bank.cards)})")
    if not c.path.resolve().is_relative_to(root_r):
        raise CardError(f"berkas kartu {name!r} berada di luar folder kartu yang diizinkan")
    return c
