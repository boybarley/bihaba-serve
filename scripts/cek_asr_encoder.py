#!/usr/bin/env python3
"""Rujukan numpy encoder audio Qwen3-ASR (mel → stem conv → 24 layer → proj) vs mlx-audio.

  ~/audio-env/bin/python scripts/cek_asr_encoder.py ~/models/Qwen3-ASR-1.7B ~/bihaba-acuan/asr/id_30s.wav

Ditulis dari spesifikasi (bukan salinan): fitur mel gaya Whisper (128 mel, n_fft 400, hop 160, Hann periodik, filter
mel Slaney, log10, potong max−8, (x+4)/4), potongan 100 frame → 3 conv2d 3×3 s2 p1 + GELU → (t, kanal×frek) → conv_out,
posisi sinusoidal per potongan, attention block-diagonal per jendela 104 token, 24 layer pra-LN, ln_post → GELU(proj1)
→ proj2. Semua fp32 (bobot BF16 → fp32). mlx-audio menghitung dalam BF16, jadi kecocokan diukur dengan cosine.

Ini oracle untuk kernel Metal berikutnya: `--simpan DIR` menulis fitur mel dan keluaran encoder (.npy).
"""
from __future__ import annotations

import glob
import math
import os
import sys
import time

import numpy as np
from scipy.special import erf

SR, N_FFT, HOP, N_MELS = 16000, 400, 160, 128


# ─── fitur mel ───────────────────────────────────────────────────────────────────────────────────────────
def _hz_ke_mel(f):
    f = np.asarray(f, dtype=np.float64)
    lin = f / (200.0 / 3)
    logstep = math.log(6.4) / 27.0
    return np.where(f >= 1000.0, 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / logstep, lin)


def _mel_ke_hz(m):
    m = np.asarray(m, dtype=np.float64)
    logstep = math.log(6.4) / 27.0
    return np.where(m >= 15.0, 1000.0 * np.exp(logstep * (m - 15.0)), m * (200.0 / 3))


def filter_mel() -> np.ndarray:
    hz = _mel_ke_hz(np.linspace(_hz_ke_mel(0.0), _hz_ke_mel(SR / 2), N_MELS + 2))
    fft = np.linspace(0, SR / 2, 1 + N_FFT // 2)
    fd = np.diff(hz)
    ramps = hz[:, None] - fft[None, :]
    w = np.zeros((N_MELS, len(fft)))
    for i in range(N_MELS):
        w[i] = np.maximum(0, np.minimum(-ramps[i] / fd[i], ramps[i + 2] / fd[i + 1]))
    w *= (2.0 / (hz[2:N_MELS + 2] - hz[:N_MELS]))[:, None]
    return w


def fitur_mel(wav: np.ndarray) -> np.ndarray:
    x = np.pad(wav.astype(np.float64), N_FFT // 2, mode="reflect")
    n = 1 + (len(x) - N_FFT) // HOP
    fr = np.lib.stride_tricks.as_strided(x, (n, N_FFT), (x.strides[0] * HOP, x.strides[0]))
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)          # Hann periodik
    pw = np.abs(np.fft.rfft(fr * win, axis=1)) ** 2
    pw = pw[:-1]                                                             # frame terakhir dibuang (gaya Whisper)
    lm = np.log10(np.maximum(filter_mel() @ pw.T, 1e-10))
    lm = np.maximum(lm, lm.max() - 8.0)
    return ((lm + 4.0) / 4.0).astype(np.float32)                             # [128, T]


# ─── encoder ─────────────────────────────────────────────────────────────────────────────────────────────
def gelu(x):
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def layernorm(x, g, b, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * g + b


def conv3x3_s2(x, w, b):
    """x [Cin, H, W], w [Cout, Cin, 3, 3] → [Cout, H', W'] (stride 2, padding 1) lewat im2col + GEMM."""
    cin, h, wd = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    ho, wo = (h + 2 - 3) // 2 + 1, (wd + 2 - 3) // 2 + 1
    cols = np.empty((cin, 3, 3, ho, wo), dtype=np.float32)
    for i in range(3):
        for j in range(3):
            cols[:, i, j] = xp[:, i:i + 2 * ho:2, j:j + 2 * wo:2]
    y = w.reshape(w.shape[0], -1) @ cols.reshape(cin * 9, ho * wo)
    return (y + b[:, None]).reshape(w.shape[0], ho, wo)


def posisi_sinus(n, d):
    inc = math.log(10000.0) / (d // 2 - 1)
    inv = np.exp(-inc * np.arange(d // 2, dtype=np.float32))
    t = np.arange(n, dtype=np.float32)[:, None] * inv[None, :]
    return np.concatenate([np.sin(t), np.cos(t)], axis=1)


def panjang_setelah_cnn(n):
    sisa = n % 100
    f = (sisa - 1) // 2 + 1
    return ((f - 1) // 2 + 1 - 1) // 2 + 1 + (n // 100) * 13


def muat_bobot(model_dir: str) -> dict[str, np.ndarray]:
    import mlx.core as mx
    W = {}
    for f in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        for k, v in mx.load(f).items():
            if k.startswith("thinker.audio_tower."):
                W[k[len("thinker.audio_tower."):]] = np.array(v.astype(mx.float32))
    return W


def encoder(mel: np.ndarray, W: dict, n_layers=24, heads=16, win_tok=104) -> np.ndarray:
    T = mel.shape[1]
    cs = 100
    keluar = []
    for p0 in range(0, T, cs):
        clen = min(cs, T - p0)
        x = np.zeros((1, N_MELS, cs), dtype=np.float32)
        x[0, :, :clen] = mel[:, p0:p0 + clen]
        for i in (1, 2, 3):
            x = gelu(conv3x3_s2(x, W[f"conv2d{i}.weight"], W[f"conv2d{i}.bias"]))
        c, f, t = x.shape                                                    # [480, 16, 13]
        x = x.transpose(2, 0, 1).reshape(t, c * f)                           # (t, kanal×frek)
        x = x @ W["conv_out.weight"].T + posisi_sinus(t, W["conv_out.weight"].shape[0])
        keluar.append(x[:panjang_setelah_cnn(clen)])
    h = np.concatenate(keluar, 0).astype(np.float32)
    N, D = h.shape
    hd = D // heads
    for l in range(n_layers):
        p = f"layers.{l}."
        r = h
        y = layernorm(h, W[p + "self_attn_layer_norm.weight"], W[p + "self_attn_layer_norm.bias"])
        q = (y @ W[p + "self_attn.q_proj.weight"].T + W[p + "self_attn.q_proj.bias"]) * hd ** -0.5
        k = y @ W[p + "self_attn.k_proj.weight"].T + W[p + "self_attn.k_proj.bias"]
        v = y @ W[p + "self_attn.v_proj.weight"].T + W[p + "self_attn.v_proj.bias"]
        o = np.empty_like(q)
        for s in range(0, N, win_tok):
            e = min(N, s + win_tok)
            qs, ks, vs = (a[s:e].reshape(e - s, heads, hd).transpose(1, 0, 2) for a in (q, k, v))
            a = qs @ ks.transpose(0, 2, 1)
            a = np.exp(a - a.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
            o[s:e] = (a @ vs).transpose(1, 0, 2).reshape(e - s, D)
        h = r + o @ W[p + "self_attn.out_proj.weight"].T + W[p + "self_attn.out_proj.bias"]
        r = h
        y = layernorm(h, W[p + "final_layer_norm.weight"], W[p + "final_layer_norm.bias"])
        y = gelu(y @ W[p + "fc1.weight"].T + W[p + "fc1.bias"])
        h = r + y @ W[p + "fc2.weight"].T + W[p + "fc2.bias"]
    h = layernorm(h, W["ln_post.weight"], W["ln_post.bias"])
    h = gelu(h @ W["proj1.weight"].T + W["proj1.bias"])
    return (h @ W["proj2.weight"].T + W["proj2.bias"]).astype(np.float32)


def cos(a, b):
    a, b = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def main():
    args = sys.argv[1:]
    simpan = None
    if "--simpan" in args:
        i = args.index("--simpan"); simpan = args[i + 1]; del args[i:i + 2]
    if len(args) < 2:
        sys.exit(__doc__)
    model_dir, wav_path = (os.path.expanduser(a) for a in args[:2])

    import mlx.core as mx
    from mlx_audio.stt import load
    from mlx_audio.stt.utils import load_audio

    wav = np.array(load_audio(wav_path)).astype(np.float32).reshape(-1)
    print(f"audio: {wav_path}  {len(wav) / SR:.2f} s")

    t = time.perf_counter(); mel = fitur_mel(wav); t_mel = time.perf_counter() - t
    model = load(model_dir)
    feats, fmask, n_audio = model._preprocess_audio(wav)
    ref_mel = np.array(feats.astype(mx.float32))[0]
    n_valid = int(np.array(fmask).sum()) if fmask is not None else ref_mel.shape[1]
    print(f"mel   : kita {mel.shape} ({t_mel * 1e3:.0f} ms) | mlx-audio {ref_mel.shape} valid {n_valid} | token audio {n_audio}")
    m = min(mel.shape[1], n_valid)
    print(f"        cos {cos(mel[:, :m], ref_mel[:, :m]):.6f} | maks |Δ| {np.abs(mel[:, :m] - ref_mel[:, :m]).max():.4f}")

    W = muat_bobot(model_dir)
    t = time.perf_counter(); out = encoder(ref_mel[:, :n_valid], W); t_enc = time.perf_counter() - t
    ref = np.array(model.get_audio_features(feats, fmask).astype(mx.float32)).reshape(-1, out.shape[-1])
    print(f"enc   : kita {out.shape} ({t_enc:.2f} s numpy) | mlx-audio {ref.shape}")
    n = min(len(out), len(ref))
    rc = [cos(out[i], ref[i]) for i in range(n)]
    print(f"        cos total {cos(out[:n], ref[:n]):.6f} | cos baris min {min(rc):.6f} | maks |Δ| {np.abs(out[:n] - ref[:n]).max():.4f}")
    out2 = encoder(mel[:, :n_valid], W) if m == n_valid else None
    if out2 is not None:
        print(f"enc dari mel kita: cos vs mlx-audio {cos(out2[:n], ref[:n]):.6f}")
    if simpan:
        os.makedirs(simpan, exist_ok=True)
        np.save(os.path.join(simpan, "mel.npy"), ref_mel[:, :n_valid]); np.save(os.path.join(simpan, "enc.npy"), out)
        print(f"disimpan: {simpan}/mel.npy, enc.npy")


if __name__ == "__main__":
    main()
