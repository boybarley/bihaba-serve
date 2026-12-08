"""Praproses teks Supertonic 3 untuk engine native (port langsung kode SDK resmi `supertonic`, core.py & utils.py;
stdlib saja). Hasilnya id karakter (unicode_indexer.json) yang dikirim ke `bihaba-supertonic --serve`.

Urutan sama dengan UnicodeProcessor._preprocess_text: NFKD → buang emoji → normalisasi simbol → buang simbol hias →
singkatan → spasi tanda baca → kutip ganda → spasi → titik akhir → <lang>…</lang>. Pemotongan teks panjang sama
dengan utils.chunk_text (paragraf, lalu kalimat; 300 karakter, 120 untuk Korea).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from unicodedata import normalize

LANGUAGES = ["en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hi", "hr", "hu", "id", "it",
             "lt", "lv", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi", "na"]
MAX_CHUNK = 300
MAX_CHUNK_KO = 120
STREAM_CHUNK = 150   # streaming: potongan lebih pendek → suara pertama lebih cepat (kalimat tetap utuh)
SILENCE_S = 0.3

_EMOJI = re.compile(
    "[\U0001f600-\U0001f64f"
    "\U0001f300-\U0001f5ff"
    "\U0001f680-\U0001f6ff"
    "\U0001f700-\U0001f77f"
    "\U0001f780-\U0001f7ff"
    "\U0001f800-\U0001f8ff"
    "\U0001f900-\U0001f9ff"
    "\U0001fa00-\U0001fa6f"
    "\U0001fa70-\U0001faff"
    "☀-⛿"
    "✀-➿"
    "\U0001f1e6-\U0001f1ff]+",
    flags=re.UNICODE,
)
_SYMBOLS = {
    "–": "-", "‑": "-", "—": "-", "¯": " ", "_": " ",
    "“": '"', "”": '"', "‘": "'", "’": "'", "´": "'", "`": "'",
    "[": " ", "]": " ", "|": " ", "/": " ", "#": " ", "→": " ", "←": " ",
}
_SPECIAL = re.compile(r"[♥☆♡©\\]")
_PUNCT = [(re.compile(r" ,"), ","), (re.compile(r" \."), "."), (re.compile(r" !"), "!"), (re.compile(r" \?"), "?"),
          (re.compile(r" ;"), ";"), (re.compile(r" :"), ":"), (re.compile(r" '"), "'")]
_DUP_QUOTES = re.compile(r'(["\'\`])\1+')
_WS = re.compile(r"\s+")
_ENDING = re.compile(r"[.!?;:,'\"')\]}…。」』】〉》›»]$")
_ABBREV = {"@": " at ", "e.g.,": "for example, ", "i.e.,": "that is, "}
_SENT_SPLIT = (r"(?<!Mr\.)(?<!Mrs\.)(?<!Ms\.)(?<!Dr\.)(?<!Prof\.)(?<!Sr\.)(?<!Jr\.)(?<!Ph\.D\.)(?<!etc\.)(?<!e\.g\.)"
               r"(?<!i\.e\.)(?<!vs\.)(?<!Inc\.)(?<!Ltd\.)(?<!Co\.)(?<!Corp\.)(?<!St\.)(?<!Ave\.)(?<!Blvd\.)"
               r"(?<!\b[A-Z]\.)(?<=[.!?])\s+")


def preprocess(text: str, lang: str | None) -> str:
    text = normalize("NFKD", text)
    text = _EMOJI.sub("", text)
    for a, b in _SYMBOLS.items():
        text = text.replace(a, b)
    text = _SPECIAL.sub("", text)
    for a, b in _ABBREV.items():
        text = text.replace(a, b)
    for pat, rep in _PUNCT:
        text = pat.sub(rep, text)
    text = _DUP_QUOTES.sub(r"\1", text)
    text = _WS.sub(" ", text).strip()
    if not _ENDING.search(text):
        text += "."
    if lang is not None:
        if lang not in LANGUAGES:
            raise ValueError(f"bahasa {lang!r} tidak didukung Supertonic 3")
        text = f"<{lang}>{text}</{lang}>"
    return text


def chunk_text(text: str, max_len: int = MAX_CHUNK) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
    chunks: list[str] = []
    for paragraph in paragraphs:
        cur = ""
        for sentence in re.split(_SENT_SPLIT, paragraph):
            s = sentence.strip()
            if not s:
                continue
            if len(cur) + len(s) + 1 <= max_len:
                cur += (" " if cur else "") + s
            else:
                if cur:
                    chunks.append(cur.strip())
                cur = s
        if cur and cur.strip():
            chunks.append(cur.strip())
    return chunks


class Indexer:
    """unicode_indexer.json: daftar; indeks = titik kode, nilai = id karakter (−1 = tidak didukung)."""

    def __init__(self, path: Path):
        idx = json.loads(Path(path).read_text())
        if not isinstance(idx, list) or not idx:
            raise ValueError(f"{path}: unicode indexer harus daftar tidak kosong")
        self.idx = idx

    def ids(self, text: str) -> list[int]:
        out, bad = [], []
        for ch in text:
            o = ord(ch)
            v = self.idx[o] if o < len(self.idx) else -1
            if v is None or v < 0:
                bad.append(ch)
            else:
                out.append(int(v))
        if bad:
            raise ValueError("karakter tidak didukung Supertonic: " + "".join(sorted(set(bad))))
        return out


def text_to_chunks(text: str, lang: str, indexer: Indexer, max_len: int | None = None) -> list[list[int]]:
    """Teks bebas → id per potongan (pemotongan, praproses, indexer), urutan sama dengan SDK."""
    if not text or not text.strip():
        raise ValueError("teks kosong")
    lang = (lang or "na").lower()
    if max_len is None:
        max_len = MAX_CHUNK_KO if lang == "ko" else MAX_CHUNK
    elif lang == "ko":
        max_len = min(max_len, MAX_CHUNK_KO)
    return [indexer.ids(preprocess(c, lang)) for c in chunk_text(text, max_len)]
