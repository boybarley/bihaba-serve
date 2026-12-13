"""
Function calling (OpenAI `tools` / `tool_choice`) for models whose Jinja chat template renders tools in the
Hermes/Qwen style: <tools>…</tools> in the system prompt, assistant calls <tool_call>{"name":…,"arguments":{…}}</tool_call>.

The rendering itself is done by the model's own Jinja template (templates.JinjaChatTemplate). This module only
validates the request, builds the forced prefix for tool_choice, and parses the model output.
Principle: never guess. Invalid JSON / unknown function / unclosed tag → raw text + error flag, no tool_calls.
"""
from __future__ import annotations

import json
import re
import secrets

_TC = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)


def validate_tools(tools, tool_choice):
    """→ (tools for the template | None, forced prefix str | None). ValueError → HTTP 400."""
    if tools is None:
        if tool_choice not in (None, "none", "auto"):
            raise ValueError("tool_choice butuh 'tools'")
        return None, None
    if not isinstance(tools, list) or not tools:
        raise ValueError("'tools' harus list tidak kosong")
    names = []
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) else None
        if not (isinstance(t, dict) and t.get("type") == "function" and isinstance(fn, dict)
                and isinstance(fn.get("name"), str) and fn["name"]):
            raise ValueError("setiap tool harus {\"type\": \"function\", \"function\": {\"name\": …, \"parameters\": …}}")
        names.append(fn["name"])
    if tool_choice in (None, "auto"):
        return tools, None
    if tool_choice == "none":
        return None, None                      # tools not rendered: the model never sees them
    if tool_choice == "required":
        return tools, '<tool_call>\n{"name": "'
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        name = (tool_choice.get("function") or {}).get("name")
        if name not in names:
            raise ValueError(f"tool_choice: fungsi {name!r} tidak ada di 'tools'")
        # identical to how the template renders an assistant tool call
        return tools, '<tool_call>\n{"name": "' + name + '", "arguments": '
    raise ValueError("tool_choice: 'auto' | 'none' | 'required' | {\"type\":\"function\",\"function\":{\"name\":…}}")


def parse_tool_calls(text: str, tools) -> tuple[str | None, list[dict], list[str]]:
    """→ (content, tool_calls, errors). If errors is non-empty, tool_calls is empty and content = raw text."""
    names = {t["function"]["name"] for t in tools or []}
    calls, errors, rest = [], [], []
    pos = 0
    for m in _TC.finditer(text):
        rest.append(text[pos:m.start()])
        pos = m.end()
        body = m.group(1).strip()
        try:
            obj = json.loads(body)
        except ValueError as exc:
            errors.append(f"JSON tool_call tidak valid: {exc}")
            continue
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not isinstance(obj.get("arguments"), dict):
            errors.append("tool_call harus {\"name\": str, \"arguments\": {…}}")
            continue
        if obj["name"] not in names:
            errors.append(f"fungsi tidak dikenal: {obj['name']!r}")
            continue
        calls.append({"id": "call_" + secrets.token_hex(12), "type": "function",
                      "function": {"name": obj["name"], "arguments": json.dumps(obj["arguments"], ensure_ascii=False)}})
    tail = text[pos:]
    if "<tool_call>" in tail:
        errors.append("tag <tool_call> tidak ditutup (max_tokens habis?)")
    rest.append(tail)
    if errors:
        return text, [], errors
    content = "".join(rest).strip()
    return (content or None), calls, []
