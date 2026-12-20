"""
Modular chat prompt template registry (isolated from engine & HTTP server).
"""
from __future__ import annotations


VISION_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
IMAGE_PART_TYPES = ("image_url", "image", "input_image")


def _flatten_content(content, vision: bool = False) -> str:
    if isinstance(content, list):
        has_img = vision and any(isinstance(p, dict) and p.get("type") in IMAGE_PART_TYPES for p in content)
        if not has_img:
            return "\n".join(
                p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
            )
        # Templat Qwen3-VL/Qwen3.5: bagian konten disambung tanpa pemisah, gambar → satu placeholder
        # (engine mengekspansi <|image_pad|> menjadi N/4 token sesuai ukuran gambar).
        out = []
        for p in content:
            if not isinstance(p, dict):
                continue
            if p.get("type") == "text":
                out.append(p.get("text", ""))
            elif p.get("type") in IMAGE_PART_TYPES:
                out.append(VISION_PLACEHOLDER)
        return "".join(out)
    return str(content or "")


def format_messages(messages: list[dict], template: str = "qwen35", enable_thinking: bool = False,
                    vision: bool = False) -> tuple[str, str]:
    """
    Returns (system_prefix_str, full_prompt_str).
    `system_prefix_str` is non-empty when messages[0] is a system message so the engine
    can auto-snapshot its GPU DeltaNet + KV state for 0ms multi-user TTFT!
    """
    sys_prefix = ""
    parts: list[str] = []

    if template == "llama3":
        parts.append("<|begin_of_text|>")
        for idx, m in enumerate(messages):
            role = m.get("role", "user")
            text = _flatten_content(m.get("content", ""))
            seg = f"<|start_header_id|>{role}<|end_header_id|>\n\n{text}<|eot_id|>"
            parts.append(seg)
            if idx == 0 and role == "system":
                sys_prefix = "".join(parts)
        parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return sys_prefix, "".join(parts)

    # ChatML / Qwen2.5 / Qwen3 / Qwen3.5
    for idx, m in enumerate(messages):
        role = m.get("role", "user")
        text = _flatten_content(m.get("content", ""), vision=vision)
        seg = f"<|im_start|>{role}\n{text}<|im_end|>\n"
        parts.append(seg)
        if idx == 0 and role == "system":
            sys_prefix = "".join(parts)

    if template == "qwen35":
        if enable_thinking:
            parts.append("<|im_start|>assistant\n<think>\n")
        else:
            parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    else:
        parts.append("<|im_start|>assistant\n")

    return sys_prefix, "".join(parts)


# ── Template Jinja milik model (sumber kebenaran = chat template di folder model) ──────────────────────────────────
# Dirender PERSIS seperti transformers `apply_chat_template` (4.4x–4.5x): lingkungan sandbox immutable, trim_blocks +
# lstrip_blocks, ekstensi loopcontrols, filter `tojson` versi HF (ensure_ascii=False; tanpa escape HTML), global
# raise_exception / strftime_now, token spesial dari tokenizer_config sebagai variabel.
def load_chat_template_source(model_dir) -> str | None:
    import json
    from pathlib import Path
    p = Path(model_dir)
    jf = p / "chat_template.jinja"
    if jf.exists():
        return jf.read_text(encoding="utf-8")
    tc = p / "tokenizer_config.json"
    if tc.exists():
        try:
            t = json.loads(tc.read_text(encoding="utf-8")).get("chat_template")
        except ValueError:
            return None
        if isinstance(t, list):                         # format bernama: [{"name": "default", "template": ...}]
            t = next((x.get("template") for x in t if isinstance(x, dict) and x.get("name") == "default"), None)
        return t if isinstance(t, str) and t.strip() else None
    return None


class JinjaChatTemplate:
    def __init__(self, source: str, model_dir=None):
        import json
        from datetime import datetime
        from jinja2 import nodes
        from jinja2.ext import Extension, loopcontrols
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from jinja2.exceptions import TemplateError

        class GenerationTag(Extension):
            """{% generation %}…{% endgeneration %} (transformers: penanda token asisten untuk pelatihan): saat
            merender prompt isinya diteruskan apa adanya, seperti di transformers."""
            tags = {"generation"}

            def parse(self, parser):
                lineno = next(parser.stream).lineno
                body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
                return nodes.Scope(body).set_lineno(lineno)

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        def raise_exception(message):
            raise TemplateError(message)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols, GenerationTag])
        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
        self.template = env.from_string(source)
        self.special = {}
        if model_dir is not None:                       # bos_token / eos_token / … seperti HF special_tokens_map
            from pathlib import Path
            for fn in ("special_tokens_map.json", "tokenizer_config.json"):
                f = Path(model_dir) / fn
                try:
                    d = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
                except ValueError:
                    d = {}
                for k in ("bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token"):
                    v = d.get(k)
                    v = v.get("content") if isinstance(v, dict) else v
                    if isinstance(v, str) and k not in self.special:
                        self.special[k] = v

    def render(self, messages: list[dict], tools=None, add_generation_prompt: bool = True, **kwargs) -> str:
        return self.template.render(messages=messages, tools=tools or None, documents=None,
                                    add_generation_prompt=add_generation_prompt, **self.special, **kwargs)


def jinja_messages(messages: list[dict], keep_images: bool = False) -> list[dict]:
    """Pesan untuk Jinja: field apa adanya (tool_calls, tool_call_id, name…) — HANYA konten list-of-parts teks yang
    diratakan (HF menyerahkan list mentah ke template; template Bihaba lalu memakai '' — tidak berguna).
    keep_images (Inkling 2): konten bergambar tetap list bagian {"type": "text"|"image"} untuk template model."""
    out = []
    for m in messages:
        m = dict(m)
        c = m.get("content")
        if isinstance(c, list):
            if keep_images and any(isinstance(x, dict) and x.get("type") in IMAGE_PART_TYPES for x in c):
                m["content"] = [{"type": "image"} if x.get("type") in IMAGE_PART_TYPES
                                else {"type": "text", "text": x.get("text", "")}
                                for x in c if isinstance(x, dict) and (x.get("type") in IMAGE_PART_TYPES
                                                                       or x.get("type") == "text")]
            else:
                m["content"] = _flatten_content(c)
        out.append(m)
    return out
