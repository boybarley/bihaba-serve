"""
Resilient raw tokenizer.json wrapper (zero PyTorch / transformers required).
"""
from __future__ import annotations

from pathlib import Path
from .templates import JinjaChatTemplate, format_messages, jinja_messages, load_chat_template_source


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
