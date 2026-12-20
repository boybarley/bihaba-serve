"""
Resilient raw tokenizer.json wrapper (zero PyTorch / transformers required).
"""
from __future__ import annotations

from pathlib import Path
import json
import re

from .templates import JinjaChatTemplate, format_messages, jinja_messages, load_chat_template_source

_THINK_BLOCK = re.compile(r"^\s*<think>.*?</think>\s*", re.S)


TOOL_TAGS = ("<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")


class ResilientTokenizer:
    def __init__(self, model_dir: str | Path, template: str = "qwen35"):
        p = Path(model_dir).expanduser()
        self.template = template
        self.jinja = None
        self._keep_ids: set[int] = set()
        if template == "jinja":                 # paket modular: chat template milik model (sumber kebenaran)
            src = load_chat_template_source(p)
            try:
                self.jinja = JinjaChatTemplate(src, p) if src else None
            except ImportError:
                self.jinja = None
            if self.jinja is None:
                import sys
                print(f"⚠ {p.name}: chat template Jinja tidak bisa dipakai ({'jinja2 tidak terpasang' if src else 'tidak ada template'})"
                      " → ChatML bawaan (tools tidak tersedia). Pasang: pip3 install jinja2", file=sys.stderr)
                self.template = "chatml"
        self.eos_ids = {248046, 248044, 151645, 151643, 128009, 128001}
        tj = p / "tokenizer.json"

        if tj.exists():
            try:
                from tokenizers import Tokenizer
                self._tok = Tokenizer.from_file(str(tj))
                self._mode = "fast_raw"
                for tok_str in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
                    tid = self._tok.token_to_id(tok_str)
                    if tid is not None:
                        self.eos_ids.add(int(tid))
                # eos_token milik model (Inkling 2: <|content_model_end_sampling|>)
                for fn in ("special_tokens_map.json", "tokenizer_config.json"):
                    try:
                        v = json.loads((p / fn).read_text(encoding="utf-8")).get("eos_token") if (p / fn).exists() else None
                    except ValueError:
                        v = None
                    v = v.get("content") if isinstance(v, dict) else v
                    tid = self._tok.token_to_id(v) if isinstance(v, str) else None
                    if tid is not None:
                        self.eos_ids.add(int(tid))
                # Inkling 2: jawaban dalam kanal (<|content_thinking|>, <|content_text|> …); gambar tetap bagian pesan
                self.inkling = self.jinja is not None and self._tok.token_to_id("<|content_thinking|>") is not None
                if self.jinja is not None:       # tag tools ditandai 'special' di vocab → jangan dibuang saat decode
                    try:
                        dec = self._tok.get_added_tokens_decoder()
                        self._special_ids = {int(i) for i, t in dec.items() if getattr(t, "special", False)}
                        self._keep_ids = {int(i) for i, t in dec.items() if getattr(t, "special", False)
                                          and str(getattr(t, "content", "")) in TOOL_TAGS}
                    except Exception:
                        self._keep_ids = set()
                return
            except ImportError as e:
                raise ImportError(
                    "Missing `tokenizers` package. Install the only Python dependency with:\n"
                    "  pip3 install tokenizers"
                ) from e

        from transformers import AutoTokenizer
        self._tok = AutoTokenizer.from_pretrained(str(p))
        self._mode = "hf"
        if getattr(self._tok, "eos_token_id", None) is not None:
            self.eos_ids.add(int(self._tok.eos_token_id))

    def encode_raw(self, text: str) -> list[int]:
        if not text:
            return []
        if self._mode == "fast_raw":
            return self._tok.encode(text, add_special_tokens=False).ids
        return self._tok.encode(text, add_special_tokens=False)

    def format_chat_with_prefix(self, messages: list[dict], enable_thinking: bool = False,
                                vision: bool = False, tools=None) -> tuple[list[int], int]:
        if self.jinja is not None and getattr(self, "inkling", False):
            # tanpa thinking: effort 0 (blok pemikiran dibuang dari keluaran oleh daemon); riwayat asisten tanpa <think>
            msgs = jinja_messages(messages, keep_images=True)
            for m in msgs:
                if m.get("role") == "assistant" and isinstance(m.get("content"), str):
                    m["content"] = _THINK_BLOCK.sub("", m["content"], count=1)
                if m.get("role") == "assistant" and m.get("tool_calls"):
                    # template Inkling menuntut argumen sebagai objek (OpenAI mengirim string JSON)
                    calls = []
                    for tc in m["tool_calls"]:
                        tc = dict(tc)
                        fn = dict(tc.get("function") or {})
                        a = fn.get("arguments")
                        if isinstance(a, str):
                            try:
                                fn["arguments"] = json.loads(a) if a.strip() else {}
                            except ValueError:
                                raise ValueError(f"tool_calls: arguments {fn.get('name')!r} bukan JSON yang sah")
                        tc["function"] = fn
                        calls.append(tc)
                    m["tool_calls"] = calls
                    if not m.get("content"):
                        m["content"] = None
            full_str = self.jinja.render(msgs, tools=tools or None, add_generation_prompt=True,
                                         reasoning_effort=0.9 if enable_thinking else 0.0)
            if not enable_thinking and tools and getattr(self, "inkling_tools_empty_think", True):
                # dengan tools: blok pemikiran kosong ditutup, lalu model memilih sendiri pesan berikutnya (teks atau tool
                # call). Tanpa ini effort 0 tetap menulis ±80 token pemikiran tersembunyi (TTFT 3–4 s)
                full_str += "<|message_model|><|content_thinking|><|end_message|>"
            if not enable_thinking and not tools:
                # tanpa thinking: kanal jawaban dibuka langsung (effort 0 saja tetap menghasilkan ±100 token pemikiran
                # yang tersembunyi → TTFT detik-an); setara blok <think></think> kosong di qwen35. Dengan tools tidak:
                # kanal teks yang dipaksa membuat model enggan memanggil tool (tool call = pesan model tersendiri)
                full_str += "<|message_model|><|content_text|>"
            return self.encode_raw(full_str), 0
        if self.jinja is not None:
            full_str = self.jinja.render(jinja_messages(messages), tools=tools, add_generation_prompt=True,
                                         enable_thinking=enable_thinking)
            sys_str = ""
            if full_str.startswith("<|im_start|>system\n") and "<|im_end|>\n" in full_str:
                sys_str = full_str[:full_str.index("<|im_end|>\n") + len("<|im_end|>\n")]
            full_ids = self.encode_raw(full_str)
            sys_ids = self.encode_raw(sys_str) if sys_str else []
            ok = len(sys_ids) >= 16 and full_ids[:len(sys_ids)] == sys_ids
            return full_ids, (len(sys_ids) if ok else 0)
        if tools:
            raise ValueError("tools butuh chat template Jinja milik model (saat ini: paket Bihaba Modular)")
        sys_str, full_str = format_messages(messages, template=self.template, enable_thinking=enable_thinking,
                                            vision=vision)
        full_ids = self.encode_raw(full_str)
        sys_ids = self.encode_raw(sys_str) if sys_str else []
        prefix_len = len(sys_ids) if len(sys_ids) >= 16 else 0
        return full_ids, prefix_len

    def token_id(self, text: str) -> int | None:
        try:
            tid = self._tok.token_to_id(text) if self._mode == "fast_raw" else self._tok.convert_tokens_to_ids(text)
        except Exception:
            return None
        return int(tid) if tid is not None and tid >= 0 else None

    def decode(self, ids: list[int]) -> str:
        clean = [t for t in ids if t not in self.eos_ids]
        if self._keep_ids and any(t in self._keep_ids for t in clean):
            sp = getattr(self, "_special_ids", set()) - self._keep_ids
            return self._tok.decode([t for t in clean if t not in sp], skip_special_tokens=False)
        return self._tok.decode(clean, skip_special_tokens=True)
