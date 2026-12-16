// SPDX-License-Identifier: Apache-2.0
// Small JSON DOM for the KISI reader: provenance card (P01/P02), embedded config files (C03) and the self-test
// section (V01/V02). Semantics follow Python's json.loads, which the reference reader uses:
//  - integer literal (no fraction, no exponent) → int, otherwise float; NaN / Infinity / -Infinity accepted as floats;
//  - duplicate keys: the last one wins; strings are decoded to UTF-8 (lone surrogates kept as 3-byte sequences).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace kisi {

struct JVal {
    enum T { NUL, BOOL, INT, FLT, STR, ARR, OBJ } t = NUL;
    bool b = false;
    int64_t i = 0; bool i_big = false;      // int outside int64 (Python keeps it exact; only range checks matter here)
    double f = 0;
    std::string s;
    std::vector<JVal> a;
    std::vector<std::pair<std::string, JVal>> o;
    const JVal* get(const char* k) const {   // last occurrence wins
        const JVal* r = nullptr;
        for (const auto& kv : o) if (kv.first == k) r = &kv.second;
        return r;
    }
    bool is_str() const { return t == STR; }
    bool is_nonempty_str() const { return t == STR && !s.empty(); }
    bool is_int() const { return t == INT; }
    bool is_num_finite() const { return (t == INT && !i_big) || (t == FLT && std::isfinite(f)); }
    double num() const { return t == INT ? double(i) : f; }
};

class JParser {
public:
    JParser(const uint8_t* p, size_t n) : p_(p), e_(p + n) {}
    bool parse(JVal& out) { ws(); if (!val(out, 0)) return false; ws(); return p_ == e_; }

private:
    const uint8_t* p_; const uint8_t* e_;
    void ws() { while (p_ < e_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_; }
    bool lit(const char* s) { const size_t n = std::strlen(s); if (size_t(e_ - p_) < n || std::memcmp(p_, s, n)) return false; p_ += n; return true; }
    static void put_utf8(std::string& o, uint32_t cp) {
        if (cp < 0x80) o += char(cp);
        else if (cp < 0x800) { o += char(0xC0 | (cp >> 6)); o += char(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) { o += char(0xE0 | (cp >> 12)); o += char(0x80 | ((cp >> 6) & 0x3F)); o += char(0x80 | (cp & 0x3F)); }
        else { o += char(0xF0 | (cp >> 18)); o += char(0x80 | ((cp >> 12) & 0x3F)); o += char(0x80 | ((cp >> 6) & 0x3F)); o += char(0x80 | (cp & 0x3F)); }
    }
    bool hex4(uint32_t& v) {
        if (e_ - p_ < 4) return false;
        v = 0;
        for (int k = 0; k < 4; ++k) {
            const uint8_t c = *p_++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= c - '0'; else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10; else return false;
        }
        return true;
    }
    bool str(std::string& o) {
        if (p_ >= e_ || *p_ != '"') return false;
        ++p_;
        while (p_ < e_) {
            const uint8_t c = *p_++;
            if (c == '"') return true;
            if (c < 0x20) return false;
            if (c != '\\') { o += char(c); continue; }
            if (p_ >= e_) return false;
            const uint8_t x = *p_++;
            switch (x) {
            case '"': o += '"'; break; case '\\': o += '\\'; break; case '/': o += '/'; break;
            case 'b': o += '\b'; break; case 'f': o += '\f'; break; case 'n': o += '\n'; break;
            case 'r': o += '\r'; break; case 't': o += '\t'; break;
            case 'u': {
                uint32_t v; if (!hex4(v)) return false;
                if (v >= 0xD800 && v <= 0xDBFF && e_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
                    const uint8_t* save = p_; p_ += 2; uint32_t lo;
                    if (hex4(lo) && lo >= 0xDC00 && lo <= 0xDFFF) v = 0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00);
                    else p_ = save;
                }
                put_utf8(o, v);
                break;
            }
            default: return false;
            }
        }
        return false;
    }
    bool number(JVal& v) {
        const uint8_t* s = p_;
        bool neg = false, flt = false;
        if (p_ < e_ && *p_ == '-') { neg = true; ++p_; }
        if (lit("Infinity")) { v.t = JVal::FLT; v.f = neg ? -INFINITY : INFINITY; return true; }
        if (p_ >= e_) return false;
        if (*p_ == '0') ++p_;
        else if (*p_ >= '1' && *p_ <= '9') while (p_ < e_ && *p_ >= '0' && *p_ <= '9') ++p_;
        else return false;
        if (p_ < e_ && *p_ == '.') { flt = true; ++p_; if (p_ >= e_ || *p_ < '0' || *p_ > '9') return false; while (p_ < e_ && *p_ >= '0' && *p_ <= '9') ++p_; }
        if (p_ < e_ && (*p_ == 'e' || *p_ == 'E')) {
            flt = true; ++p_;
            if (p_ < e_ && (*p_ == '+' || *p_ == '-')) ++p_;
            if (p_ >= e_ || *p_ < '0' || *p_ > '9') return false;
            while (p_ < e_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        const std::string txt(reinterpret_cast<const char*>(s), size_t(p_ - s));
        if (flt) { v.t = JVal::FLT; v.f = std::strtod(txt.c_str(), nullptr); return true; }
        v.t = JVal::INT;
        const size_t digits = txt.size() - (neg ? 1 : 0);
        if (digits > 18) { v.i_big = true; v.i = neg ? INT64_MIN : INT64_MAX; return true; }
        v.i = std::strtoll(txt.c_str(), nullptr, 10);
        return true;
    }
    bool val(JVal& v, int depth) {
        if (depth > 512 || p_ >= e_) return false;
        const uint8_t c = *p_;
        if (c == '{') {
            ++p_; v.t = JVal::OBJ; ws();
            if (p_ < e_ && *p_ == '}') { ++p_; return true; }
            for (;;) {
                ws(); std::string k; if (!str(k)) return false;
                ws(); if (p_ >= e_ || *p_++ != ':') return false;
                ws(); JVal x; if (!val(x, depth + 1)) return false;
                v.o.emplace_back(std::move(k), std::move(x));
                ws();
                if (p_ < e_ && *p_ == ',') { ++p_; continue; }
                if (p_ < e_ && *p_ == '}') { ++p_; return true; }
                return false;
            }
        }
        if (c == '[') {
            ++p_; v.t = JVal::ARR; ws();
            if (p_ < e_ && *p_ == ']') { ++p_; return true; }
            for (;;) {
                ws(); JVal x; if (!val(x, depth + 1)) return false;
                v.a.push_back(std::move(x));
                ws();
                if (p_ < e_ && *p_ == ',') { ++p_; continue; }
                if (p_ < e_ && *p_ == ']') { ++p_; return true; }
                return false;
            }
        }
        if (c == '"') { v.t = JVal::STR; return str(v.s); }
        if (lit("true")) { v.t = JVal::BOOL; v.b = true; return true; }
        if (lit("false")) { v.t = JVal::BOOL; v.b = false; return true; }
        if (lit("null")) { v.t = JVal::NUL; return true; }
        if (lit("NaN")) { v.t = JVal::FLT; v.f = NAN; return true; }
        return number(v);
    }
};

}  // namespace kisi
