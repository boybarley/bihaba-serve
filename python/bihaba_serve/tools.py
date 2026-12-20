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
        if isinstance(obj, dict) and "arguments" not in obj and "args" in obj:   # Inkling 2: {"name", "args"}
            obj = {"name": obj.get("name"), "arguments": obj["args"]}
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


CALL_LEAD = '\n{"name": "'
ARGS_SEP = '", "arguments": '
CALL_END = "}\n</tool_call>"


class ToolCallPrefix:
    """Automaton for the rest of a forced <tool_call> (same interface as jsonmode.JsonPrefix, for the lockstep path):
    [function name from `names` + '", "arguments": '] → JSON object arguments (JsonPrefix) → '}\\n</tool_call>'.
    Exactly the way the template renders an assistant tool call, so the result always parses as a valid tool_call."""
    __slots__ = ("names", "buf", "js", "tail", "whole", "lead")

    def __init__(self, names=None, lead: str = ""):
        from .jsonmode import JsonPrefix
        self.names = [n + ARGS_SEP for n in names] if names else None   # None = name already forced
        self.buf, self.js, self.tail, self.whole = "", JsonPrefix(), None, True
        self.lead = lead                               # tool_choice auto: '\n{"name": "' right after <tool_call>

    def clone(self) -> "ToolCallPrefix":
        c = ToolCallPrefix.__new__(ToolCallPrefix)
        c.names, c.buf, c.js, c.tail, c.whole, c.lead = self.names, self.buf, self.js.clone(), self.tail, True, self.lead
        return c

    @property
    def done(self) -> bool:
        return self.tail == CALL_END

    def feed_char(self, ch: str) -> bool:
        if self.lead:                                  # phase 0: fixed opening, exactly as the template
            if ch != self.lead[0]:
                return False
            self.lead = self.lead[1:]
            return True
        if self.names is not None:                     # phase 1: function name
            b = self.buf + ch
            if not any(n.startswith(b) for n in self.names):
                return False
            self.buf = b
            if b in self.names:
                self.names = None
            return True
        if self.tail is None:                          # phase 2: arguments
            if not self.js.done:
                return self.js.feed_char(ch)
            self.tail = ""
        t = self.tail + ch                             # phase 3: closing exactly as the template
        if not CALL_END.startswith(t):
            return False
        self.tail = t
        return True

    def feed(self, text: str) -> bool:
        return all(self.feed_char(ch) for ch in text)

    def closing(self) -> str:
        if self.lead:
            c = self.clone()
            c.lead = ""
            return self.lead + c.closing()
        if self.names is not None:
            n = next(n for n in sorted(self.names, key=len) if n.startswith(self.buf))
            return n[len(self.buf):] + "{}" + CALL_END
        if self.tail is None:
            return self.js.closing() + CALL_END
        return CALL_END[len(self.tail):]

    def force_char(self) -> str:
        if self.lead or self.names is not None or self.tail is not None:
            return self.closing()                      # deterministic: shortest completion (lockstep takes its 1st token)
        if self.js.done:
            return CALL_END
        return self.js.force_char()


_OPEN, _CLOSE = "<tool_call>", "</tool_call>"


class ToolStream:
    """Streaming parse of tool calls: plain text flows as content; a <tool_call>…</tool_call> block is held until it closes,
    then becomes one `tool_calls` delta (OpenAI: index, id, type, function{name, arguments}). Text that might be the start
    of the tag, and whitespace next to tool calls, is held back (same result as the non-stream strip()).
    A block that does not parse is emitted as raw content and recorded in `errors` (never guessed)."""

    def __init__(self, tools):
        self.tools, self.buf, self.in_call, self.edge, self.n, self.errors = tools, "", False, True, 0, []

    def _text(self, s: str) -> list[dict]:
        if self.edge:
            s = s.lstrip()
        if not s:
            return []
        self.edge = False
        return [{"content": s}]

    def feed(self, delta: str) -> list[dict]:
        self.buf += delta
        out: list[dict] = []
        while True:
            if self.in_call:
                j = self.buf.find(_CLOSE)
                if j < 0:
                    return out
                block = _OPEN + self.buf[:j] + _CLOSE
                self.buf, self.in_call, self.edge = self.buf[j + len(_CLOSE):], False, True
                _, calls, errs = parse_tool_calls(block, self.tools)
                if errs:
                    self.errors += errs
                    out.append({"content": block})
                else:
                    out.append({"tool_call": dict(calls[0], index=self.n)})
                    self.n += 1
                continue
            i = self.buf.find(_OPEN)
            if i >= 0:
                out += self._text(self.buf[:i].rstrip())
                self.buf, self.in_call = self.buf[i + len(_OPEN):], True
                continue
            keep = next((k for k in range(min(len(_OPEN) - 1, len(self.buf)), 0, -1) if _OPEN.startswith(self.buf[-k:])), 0)
            safe = self.buf[:len(self.buf) - keep]
            emit = safe.rstrip()
            self.buf = safe[len(emit):] + self.buf[len(safe):]
            out += self._text(emit)
            return out

    def finish(self) -> list[dict]:
        if self.in_call:
            self.errors.append("tag <tool_call> tidak ditutup (max_tokens habis?)")
            out = [{"content": _OPEN + self.buf}]
        else:
            out = self._text(self.buf.rstrip())
        self.buf = ""
        return out
