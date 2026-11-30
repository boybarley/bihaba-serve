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
