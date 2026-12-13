"""Constrained decoding untuk response_format {"type": "json_object"}: automaton JSON per karakter.

Dipakai daemon.EngineDaemon._stream_json: tiap langkah engine mengirim top-64 kandidat; kandidat yang potongan
teksnya tetap membentuk AWALAN JSON yang sah diizinkan; bila tidak ada, karakter struktural wajib dipaksa
(force_char). Dokumen tingkat atas harus objek (seperti OpenAI json_object). Selesai = objek tingkat atas tertutup.
"""
from __future__ import annotations

WS = " \t\n\r"
MAX_WS_RUN = 16          # spasi berturut-turut di luar string (cegah loop baris kosong)

# mode
TOP, VALUE, OBJ_FIRST, OBJ_KEY, COLON, OBJ_NEXT, ARR_FIRST, ARR_NEXT, STRING, STR_ESC, STR_U, NUMBER, LITERAL, DONE = range(14)
# sub-keadaan angka
N_SIGN, N_ZERO, N_INT, N_DOT, N_FRAC, N_E, N_ESIGN, N_EXP = range(8)
N_CAN_END = {N_ZERO, N_INT, N_FRAC, N_EXP}


class JsonPrefix:
    __slots__ = ("mode", "stack", "is_key", "num", "lit", "uleft", "ws")

    def __init__(self):
        self.mode, self.stack, self.is_key, self.num, self.lit, self.uleft, self.ws = TOP, [], False, N_SIGN, "", 0, 0

    def clone(self) -> "JsonPrefix":
        c = JsonPrefix.__new__(JsonPrefix)
        c.mode, c.stack, c.is_key, c.num, c.lit, c.uleft, c.ws = (self.mode, list(self.stack), self.is_key, self.num,
                                                                 self.lit, self.uleft, self.ws)
        return c

    @property
    def done(self) -> bool:
        return self.mode == DONE

    def _value_done(self) -> None:
        if not self.stack:
            self.mode = DONE
        else:
            self.mode = OBJ_NEXT if self.stack[-1] == "o" else ARR_NEXT

    def _start_value(self, ch: str) -> bool:
        if ch == "{":
            self.stack.append("o"); self.mode = OBJ_FIRST
        elif ch == "[":
            self.stack.append("a"); self.mode = ARR_FIRST
        elif ch == '"':
            self.mode, self.is_key = STRING, False
        elif ch == "-":
            self.mode, self.num = NUMBER, N_SIGN
        elif ch == "0":
            self.mode, self.num = NUMBER, N_ZERO
        elif ch.isdigit():
            self.mode, self.num = NUMBER, N_INT
        elif ch in "tfn":
            self.mode, self.lit = LITERAL, {"t": "rue", "f": "alse", "n": "ull"}[ch]
        else:
            return False
        return True

    def feed_char(self, ch: str) -> bool:
        m = self.mode
        if m in (STRING, STR_ESC, STR_U, NUMBER, LITERAL):
            self.ws = 0
        elif ch in WS:
            if m == DONE:
                return False
            self.ws += 1
            return self.ws <= MAX_WS_RUN
        else:
            self.ws = 0
        if m == TOP:
            if ch != "{":
                return False
            self.stack.append("o"); self.mode = OBJ_FIRST
            return True
        if m == VALUE:
            return self._start_value(ch)
        if m == OBJ_FIRST:
            if ch == "}":
                self.stack.pop(); self._value_done(); return True
            if ch == '"':
                self.mode, self.is_key = STRING, True; return True
            return False
        if m == OBJ_KEY:
            if ch == '"':
                self.mode, self.is_key = STRING, True; return True
            return False
        if m == COLON:
            if ch == ":":
                self.mode = VALUE; return True
            return False
        if m == OBJ_NEXT:
            if ch == ",":
                self.mode = OBJ_KEY; return True
            if ch == "}":
                self.stack.pop(); self._value_done(); return True
            return False
        if m == ARR_FIRST:
            if ch == "]":
                self.stack.pop(); self._value_done(); return True
            return self._start_value(ch)
        if m == ARR_NEXT:
            if ch == ",":
                self.mode = VALUE; return True
            if ch == "]":
                self.stack.pop(); self._value_done(); return True
            return False
        if m == STRING:
            if ch == '"':
                if self.is_key:
                    self.mode = COLON
                else:
                    self._value_done()
                return True
            if ch == "\\":
                self.mode = STR_ESC; return True
            return ord(ch) >= 0x20                    # karakter kontrol mentah tidak sah di string JSON
        if m == STR_ESC:
            if ch in '"\\/bfnrt':
                self.mode = STRING; return True
            if ch == "u":
                self.mode, self.uleft = STR_U, 4; return True
            return False
        if m == STR_U:
            if ch in "0123456789abcdefABCDEF":
                self.uleft -= 1
                if self.uleft == 0:
                    self.mode = STRING
                return True
            return False
        if m == LITERAL:
            if self.lit and ch == self.lit[0]:
                self.lit = self.lit[1:]
                if not self.lit:
                    self._value_done()
                return True
            return False
        if m == NUMBER:
            n = self.num
            if ch.isdigit():
                if n in (N_SIGN,):
                    self.num = N_ZERO if ch == "0" else N_INT; return True
                if n == N_ZERO:
                    return False
                if n in (N_INT, N_FRAC, N_EXP):
                    return True
                if n == N_DOT:
                    self.num = N_FRAC; return True
                if n in (N_E, N_ESIGN):
                    self.num = N_EXP; return True
            if ch == "." and n in (N_ZERO, N_INT):
                self.num = N_DOT; return True
            if ch in "eE" and n in (N_ZERO, N_INT, N_FRAC):
                self.num = N_E; return True
            if ch in "+-" and n == N_E:
                self.num = N_ESIGN; return True
            if n in N_CAN_END:                       # angka selesai → karakter ini milik konteks induk
                self._value_done()
                return self.feed_char(ch)
            return False
        return False                                  # DONE: tidak ada lagi yang sah

    def feed(self, text: str) -> bool:
        for ch in text:
            if not self.feed_char(ch):
                return False
        return True

    def force_char(self) -> str:
        """Karakter wajib berikutnya bila tidak ada kandidat yang sah (memaksa kemajuan menuju JSON valid)."""
        m = self.mode
        if m == TOP:
            return "{"
        if m in (VALUE, ARR_FIRST):
            return '"'
        if m in (OBJ_FIRST, OBJ_KEY):
            return '"'
        if m == COLON:
            return ":"
        if m in (OBJ_NEXT, ARR_NEXT):
            return "}" if m == OBJ_NEXT else "]"
        if m == STRING:
            return '"'
        if m == STR_ESC:
            return "n"
        if m == STR_U:
            return "0"
        if m == LITERAL:
            return self.lit[0]
        if m == NUMBER:
            if self.num in N_CAN_END:
                return "}" if (self.stack and self.stack[-1] == "o") else "]"
            return "0"
        return "}"

    def closing(self) -> str:
        """String terpendek yang menutup dokumen dari keadaan ini (dipaksa saat anggaran token hampir habis).
        Nilai yang belum ada diisi '0' (nilai JSON terpendek); kunci kosong '""' bila sudah di tengah kunci."""
        c = self.clone()
        out = ""
        pick = {TOP: "{", VALUE: "0", ARR_FIRST: "]", OBJ_FIRST: "}"}
        for _ in range(4096):
            if c.done:
                return out
            ch = pick.get(c.mode) or c.force_char()
            if not c.feed_char(ch):
                return out
            out += ch
        return out
