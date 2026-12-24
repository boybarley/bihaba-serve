"""
Architecture detector & local model directory scanner.
Reads config.json to route models cleanly to the right isolated engine binary.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

# Qwen3.8 dibangun di atas arsitektur Qwen3.5 (DeltaNet + gated attention); engine memvalidasi dimensinya sendiri.
QWEN35_ARCHS = {"qwen3_5", "qwen3_5_moe", "qwen3_5_text", "qwen3_5_moe_text",
                "qwen3_8", "qwen3_8_moe", "qwen3_8_text", "qwen3_8_moe_text",
                "qwen4_moe", "qwen4_moe_text"}   # Qwen4: + hyper-connection, PLE & QSA (engine qwen35, teks)
TRANSFORMER_ARCHS = {"qwen2", "qwen3", "llama", "mistral"}
ASR_ARCHS = {"qwen3_asr"}
INKLING_ARCHS = {"inkling2", "inkling2_loop"}   # Inkling 2 Mini (looped MoE + ViT) → engine bihaba-inkling, template Jinja model   # 1.8.5.dev7: Qwen3-ASR (thinker Qwen3 + encoder audio) di engine transformer


def resolve_draft(ref: str) -> Path:
    """Folder draft model DBagah: folder lokal, atau "org/nama" yang SUDAH ada di cache Hugging Face (tidak mengunduh)."""
    p = Path(ref).expanduser()
    if (p / "config.json").is_file():
        return p.resolve()
    if ref.count("/") == 1 and not ref.startswith((".", "/", "~")):
        hub = Path(os.environ.get("HF_HUB_CACHE") or
                   Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "hub").expanduser()
        repo = hub / ("models--" + ref.replace("/", "--"))
        try:
            s = repo / "snapshots" / (repo / "refs" / "main").read_text().strip()
        except OSError:
            s = repo
        if (s / "config.json").is_file() and any(s.glob("*.safetensors")):
            return s
        raise ValueError(f"draft model {ref} belum ada di komputer ini; unduh dulu: hf download {ref}")
    raise ValueError(f"folder draft model tidak ada atau tanpa config.json: {ref}")


@dataclass
class ModelInfo:
    name: str
    path: Path
    model_type: str
    engine: str          # "qwen35", "transformer", "kisi" or "inkling" (KISI .kisi4 file → engine Bihaba, build/bihaba-kisi)
    template: str        # "qwen35", "chatml", or "llama3"
    is_moe: bool = False
    num_layers: int = 0
    hidden_size: int = 0
    vision: bool = False  # engine qwen35 + vision_config + bobot vision ada di model (1.7.6)
    asr: bool = False     # speech-to-text (Qwen3-ASR): dipakai /v1/audio/transcriptions, bukan chat (1.8.5.dev7)
    cards_dir: Path | None = None   # 1.8.6.dev2: bank kartu Bihaba Modular (<model>/cards/meta.json), bila ada
    modular: bool = False           # paket Bihaba Modular (base/ + cards/): default sampling + pengaman loop per model (P7)


def _modular_base(p: Path) -> Path | None:
    """Paket Bihaba Modular: <root>/base/config.json + <root>/cards/meta.json → folder base-nya."""
    b = p / "base"
    return b if (b / "config.json").exists() and (p / "cards" / "meta.json").exists() else None


def _detect_kisi(p: Path) -> ModelInfo:
    """KISI0004 file (spec 4.2) → engine Bihaba; profile family 4 (KISI 4.4) → engine Inkling. Only the header,
    the profile's first bytes and the tensor names are read here; the engine validates every
    rule before use and reports a valid-but-unsupported file itself. Tokenizer and chat template come from the
    file's folder, as for the engine (model_dir)."""
    import struct
    with open(p, "rb") as f:
        h = f.read(64)
    if len(h) < 64 or h[:8] != b"KISI0004":
        raise ValueError(f"{p.name}: not a KISI0004 file")
    n_layers, dim, heads, num_experts = struct.unpack_from("<4I", h, 16)
    if _kisi_family(p) == 4:      # KISI 4.4 family 4 (inkling2_loop) → engine bihaba-inkling, template from the file
        return ModelInfo(name=p.stem, path=p, model_type="inkling2_loop", engine="inkling", template="jinja",
                         is_moe=True, num_layers=int(n_layers), hidden_size=int(dim), vision=_kisi_has(p, "visual."))
    return ModelInfo(name=p.stem, path=p, model_type="qwen3_5", engine="kisi", template="qwen35",
                     is_moe=num_experts > 0, num_layers=int(n_layers), hidden_size=int(dim))


def _kisi_sections(p: Path) -> tuple[int, list]:
    """(format_minor, [(offset, bytes)] × 16) from the 16 KiB header; the engine validates the file itself."""
    import struct
    with open(p, "rb") as f:
        h = f.read(16384)
    if len(h) < 16384 or h[:8] != b"KISI0004":
        return -1, []
    return struct.unpack_from("<I", h, 12)[0], [struct.unpack_from("<QQ", h, 120 + 16 * i) for i in range(16)]


def _kisi_family(p: Path) -> int:
    """Profile family of a minor 4+ file (section 6), or 0. Family 4 exists only from minor 4 (KISI 4.4)."""
    import struct
    minor, sec = _kisi_sections(p)
    if minor < 4 or not sec or sec[6][1] < 8:
        return 0
    with open(p, "rb") as f:
        f.seek(sec[6][0])
        b = f.read(4)
    return struct.unpack("<I", b)[0] if len(b) == 4 else 0


def _kisi_has(p: Path, prefix: str) -> bool:
    """A tensor whose name starts with prefix (tensor section: 160-byte entries, name in the first 96 bytes)."""
    _, sec = _kisi_sections(p)
    if not sec or sec[0][1] > (64 << 20):
        return False
    with open(p, "rb") as f:
        f.seek(sec[0][0])
        b = f.read(sec[0][1])
    pre = prefix.encode()
    return any(b[i:i + len(pre)] == pre for i in range(0, len(b) - 159, 160))


def kisi_files(folder: Path) -> list[Path]:
    """.kisi4 files in a folder (shards are .kisi4s and are not listed)."""
    try:
        return sorted(x for x in folder.iterdir() if x.is_file() and x.suffix == ".kisi4")
    except OSError:
        return []


def detect_model(model_path: str | Path) -> ModelInfo:
    p = Path(model_path).expanduser().resolve()
    if p.is_file() and p.suffix == ".kisi4":
        return _detect_kisi(p)
    cfg_path = p / "config.json"
    mb = None if cfg_path.exists() else _modular_base(p)
    if mb is not None:            # paket modular: model = base, nama = folder paket, bank kartu = <root>/cards
        info = detect_model(mb)
        info.name, info.cards_dir, info.modular = p.name, p / "cards", True
        # Bihaba Modular: chat template Jinja milik base = sumber kebenaran (tanpa blok <think>; tools/role tool)
        from .templates import load_chat_template_source
        if load_chat_template_source(info.path):
            info.template = "jinja"
        return info
    if not cfg_path.exists():
        raise FileNotFoundError(f"No config.json found in {p}")

    cfg = json.loads(cfg_path.read_text())
    top_type = str(cfg.get("model_type") or "").lower()
    thinker = cfg.get("thinker_config") if isinstance(cfg.get("thinker_config"), dict) else None
    if top_type in ASR_ARCHS or (thinker and isinstance(thinker.get("audio_config"), dict)):
        tc = thinker.get("text_config", {}) if thinker else cfg.get("text_config", cfg)
        return ModelInfo(name=p.name, path=p, model_type=top_type or "qwen3_asr", engine="transformer",
                         template="chatml", num_layers=int(tc.get("num_hidden_layers", 0) or 0),
                         hidden_size=int(tc.get("hidden_size", 0) or 0), asr=True)
    tc = cfg.get("text_config", cfg)
    mtype = str(tc.get("model_type") or cfg.get("model_type") or "").lower()
    archs = [a.lower() for a in cfg.get("architectures", [])]
    if top_type in INKLING_ARCHS:
        return ModelInfo(name=p.name, path=p, model_type=top_type, engine="inkling", template="jinja", is_moe=True,
                         num_layers=int(tc.get("num_hidden_layers", 0) or 0),
                         hidden_size=int(tc.get("hidden_size", 0) or 0),
                         vision=isinstance(cfg.get("vision_config"), dict) and _has_weights(p, "vision_tower."))

    is_q35 = (mtype in QWEN35_ARCHS) or any("qwen3_5" in a or "qwen35" in a or "qwen3_8" in a for a in archs)
    is_tr = (mtype in TRANSFORMER_ARCHS)

    if is_q35:
        engine = "qwen35"
        template = "qwen35"
    elif is_tr:
        engine = "transformer"
        template = "llama3" if mtype == "llama" else ("qwen35" if mtype == "qwen3" else "chatml")
    else:
        raise ValueError(
            f"Unsupported model_type={mtype!r} in {p.name}. "
            f"Supported: Qwen3.5/MoE ({sorted(QWEN35_ARCHS)}) and Transformer ({sorted(TRANSFORMER_ARCHS)})."
        )

    return ModelInfo(
        cards_dir=(p / "cards") if (p / "cards" / "meta.json").exists() else None,
        name=p.name,
        path=p,
        model_type=mtype,
        engine=engine,
        template=template,
        is_moe=int(tc.get("num_experts", 0) or 0) > 0,
        num_layers=int(tc.get("num_hidden_layers", 0) or 0),
        hidden_size=int(tc.get("hidden_size", 0) or 0),
        vision=engine == "qwen35" and _has_vision_weights(p, cfg),
    )


def _has_vision_weights(p: Path, cfg: dict) -> bool:
    if not isinstance(cfg.get("vision_config"), dict):
        return False
    idx = p / "model.safetensors.index.json"
    try:
        keys = json.loads(idx.read_text()).get("weight_map", {}) if idx.exists() else {}
    except (OSError, ValueError):
        return False
    return any(k.endswith("patch_embed.proj.weight") for k in keys)


def _has_weights(p: Path, prefix: str) -> bool:
    try:
        keys = json.loads((p / "model.safetensors.index.json").read_text()).get("weight_map", {})
    except (OSError, ValueError):
        return False
    return any(k.startswith(prefix) for k in keys)


def scan_models_dir(models_dir: str | Path, engine_filter: str | None = None) -> dict[str, ModelInfo]:
    root = Path(models_dir).expanduser().resolve()
    found: dict[str, ModelInfo] = {}
    if not root.is_dir():
        return found
    for child in sorted(root.iterdir()):
        if child.is_file() and child.suffix == ".kisi4":
            kids = [child]
        elif child.is_dir():
            kids = kisi_files(child)
        else:
            kids = []
        for k in kids:                                   # every .kisi4 is its own model (BF16, Q8, QPACK4 … side by side)
            try:
                info = _detect_kisi(k)
            except Exception:
                continue
            if engine_filter and info.engine != engine_filter:
                continue
            if info.name in found:                       # same stem in two folders: qualify with the folder
                info.name = f"{k.parent.name}/{k.stem}"
            found[info.name] = info
        if not child.is_dir():
            continue
        wdir = child if (child / "config.json").exists() else _modular_base(child)
        if wdir is None or not list(wdir.glob("*.safetensors")):
            continue
        try:
            info = detect_model(child)
        except Exception:
            continue
        if engine_filter and info.engine != engine_filter:
            continue
        found[info.name] = info
    return found
