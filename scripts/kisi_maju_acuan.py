#!/usr/bin/env python3
"""Reference forward in float64 for the Qwen3.5 hybrid (KISI profile family 1), read from a .kisi4 file.
It checks our reading of every tensor's meaning before any Metal kernel is written.
Output: logits [T, vocab] as f64 LE, for the KISI package's cek_logit.py.

  python3 scripts/kisi_maju_acuan.py MODEL.kisi4 IDS.i32 OUT.f64 --ref PAKET/ref [--blok N] [--blok-awal M]

Needs numpy and the KISI reference reader (kisi_ref.py from the bihaba-creator package, passed with --ref).
Measured against the 6 models of sample package 1: max difference ≈ 1e-7 against the float64 golden logits,
argmax 150/150.
"""
import argparse
import sys

import numpy as np

Kisi = None   # diisi dari --ref

f64 = np.float64


def rms(x, w, eps, plus_one):
    v = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return v * ((1.0 + w) if plus_one else w)


def silu(x):
    return x / (1.0 + np.exp(-x))


def softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


class Model:
    def __init__(self, path):
        k = Kisi(path)
        self.p = p = k.profile
        assert p and p["family"] == "qwen35", "hanya family 1 (qwen35)"
        self.kinds = [l["kind"] for l in k.layers]
        self.W = {}
        for name, t in k.tensors.items():
            self.W[name] = np.asarray(k.values(name), dtype=f64).reshape(t["shape"])
        self.inv_freq = np.asarray(k.values("rope.inv_freq"), np.float32)
        self.head = self.W["emb"] if p["tie"] else self.W["kepala"]
        self.reset()

    def reset(self):
        p = self.p
        self.pos = 0
        self.S, self.conv, self.K, self.V = {}, {}, {}, {}
        C = 2 * p["nk"] * p["dk"] + p["nv"] * p["dv"]
        for i, kind in enumerate(self.kinds):
            if kind == "qdelta":
                self.S[i] = np.zeros((p["nv"], p["dk"], p["dv"]), f64)
                self.conv[i] = np.zeros((p["conv_k"] - 1, C), f64)
            else:
                self.K[i] = np.zeros((0, p["kv_heads"], p["head_dim"]), f64)
                self.V[i] = np.zeros((0, p["kv_heads"], p["head_dim"]), f64)

    def rope(self, x, positions):           # x [T, H, hd]; rot_dim pertama, rotate_half
        p = self.p
        rd = p["rot_dim"]
        if p["angle_f32"]:
            ang = (positions.astype(np.float32)[:, None] * self.inv_freq[None, :]).astype(f64)
        else:
            ang = positions.astype(f64)[:, None] * self.inv_freq.astype(f64)[None, :]
        cos = np.concatenate([np.cos(ang), np.cos(ang)], -1)[:, None, :]
        sin = np.concatenate([np.sin(ang), np.sin(ang)], -1)[:, None, :]
        r, rest = x[..., :rd], x[..., rd:]
        half = rd // 2
        rot = np.concatenate([-r[..., half:], r[..., :half]], -1)
        return np.concatenate([r * cos + rot * sin, rest], -1)

    def delta(self, i, h):                 # h [T, D] → [T, D]
        p, W = self.p, self.W
        nk, nv, dk, dv, K = p["nk"], p["nv"], p["dk"], p["dv"], p["conv_k"]
        L = "L%d." % i
        qkv = h @ W[L + "qkv"].T                                    # [T, C]
        xin = np.concatenate([self.conv[i], qkv], 0)               # riwayat K−1 baris
        w = W[L + "konv"]                                           # [C, K]
        T = h.shape[0]
        conv = np.stack([np.sum(xin[t:t + K] * w.T, 0) for t in range(T)])
        self.conv[i] = xin[-(K - 1):]
        conv = silu(conv)
        q = conv[:, :nk * dk].reshape(T, nk, dk)
        k = conv[:, nk * dk:2 * nk * dk].reshape(T, nk, dk)
        v = conv[:, 2 * nk * dk:].reshape(T, nv, dv)
        eps2 = p["eps_l2"]
        q = q / np.sqrt(np.sum(q * q, -1, keepdims=True) + eps2)
        k = k / np.sqrt(np.sum(k * k, -1, keepdims=True) + eps2)
        q = q / np.sqrt(dk)
        rep = nv // nk
        q, k = np.repeat(q, rep, axis=1), np.repeat(k, rep, axis=1)   # kepala k ke-j melayani v j*rep … j*rep+rep-1
        z = (h @ W[L + "z"].T).reshape(T, nv, dv)
        b = h @ W[L + "b"].T
        a = h @ W[L + "a"].T
        beta = 1.0 / (1.0 + np.exp(-b))
        g = np.exp(-np.exp(W[L + "A_log"]) * softplus(a + W[L + "dt_bias"]))
        S = self.S[i]
        out = np.zeros((T, nv, dv), f64)
        for t in range(T):
            S = S * g[t][:, None, None]
            kv = np.einsum("hk,hkv->hv", k[t], S)
            S = S + np.einsum("hk,hv->hkv", k[t], beta[t][:, None] * (v[t] - kv))
            out[t] = np.einsum("hk,hkv->hv", q[t], S)
        self.S[i] = S
        y = rms(out, W[L + "gn"], p["eps"], False) * silu(z)
        return y.reshape(T, nv * dv) @ W[L + "keluar"].T

    def attn(self, i, h):
        p, W = self.p, self.W
        H, KV, hd = p["heads"], p["kv_heads"], p["head_dim"]
        L = "L%d." % i
        T = h.shape[0]
        qg = (h @ W[L + "q"].T).reshape(T, H, 2 * hd)
        q, gate = qg[..., :hd], qg[..., hd:]
        k = (h @ W[L + "k"].T).reshape(T, KV, hd)
        v = (h @ W[L + "v"].T).reshape(T, KV, hd)
        q = rms(q, W[L + "qn"], p["eps"], p["norm_plus_one"])
        k = rms(k, W[L + "kn"], p["eps"], p["norm_plus_one"])
        pos = np.arange(self.pos, self.pos + T)
        q, k = self.rope(q, pos), self.rope(k, pos)
        self.K[i] = np.concatenate([self.K[i], k], 0)
        self.V[i] = np.concatenate([self.V[i], v], 0)
        Kc, Vc = self.K[i], self.V[i]
        n = Kc.shape[0]
        rep = H // KV
        Kr, Vr = np.repeat(Kc, rep, axis=1), np.repeat(Vc, rep, axis=1)
        sc = np.einsum("thd,nhd->htn", q, Kr) / np.sqrt(hd)
        mask = np.arange(n)[None, :] > (pos[:, None])
        sc = np.where(mask[None], -np.inf, sc)
        sc = sc - sc.max(-1, keepdims=True)
        pr = np.exp(sc)
        pr /= pr.sum(-1, keepdims=True)
        o = np.einsum("htn,nhd->thd", pr, Vr)
        if not p["attn_plain"]:
            o = o * (1.0 / (1.0 + np.exp(-gate)))
        return o.reshape(T, H * hd) @ W[L + "o"].T

    def step(self, ids):
        p, W = self.p, self.W
        x = W["emb"][ids]
        for i, kind in enumerate(self.kinds):
            L = "L%d." % i
            h = rms(x, W[L + "n1"], p["eps"], p["norm_plus_one"])
            x = x + (self.delta(i, h) if kind == "qdelta" else self.attn(i, h))
            h = rms(x, W[L + "n2"], p["eps"], p["norm_plus_one"])
            x = x + (silu(h @ W[L + "ffn_gate"].T) * (h @ W[L + "ffn_up"].T)) @ W[L + "ffn_down"].T
        self.pos += len(ids)
        return rms(x, W["norm_akhir"], p["eps"], p["norm_plus_one"]) @ self.head.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("ids"); ap.add_argument("out")
    ap.add_argument("--blok", type=int, default=64)
    ap.add_argument("--blok-awal", type=int, default=0, help="blok pertama sepanjang ini, sisanya --blok")
    ap.add_argument("--ref", required=True, help="folder ref/ paket KISI (berisi kisi_ref.py)")
    a = ap.parse_args()
    global Kisi
    sys.path.insert(0, a.ref)
    from kisi_ref import Kisi as _K   # noqa: E402
    Kisi = _K
    m = Model(a.model)
    ids = np.fromfile(a.ids, "<i4")
    outs, i = [], 0
    while i < len(ids):
        n = a.blok_awal if (i == 0 and a.blok_awal) else a.blok
        outs.append(m.step(ids[i:i + n]))
        i += n
    np.concatenate(outs, 0).astype("<f8").tofile(a.out)


if __name__ == "__main__":
    main()
