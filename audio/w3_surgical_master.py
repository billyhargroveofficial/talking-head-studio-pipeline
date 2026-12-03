#!/usr/bin/env python3
"""W3_CodexA_PureSurgical studio vocal mastering chain (48 kHz, 24-bit PCM).

Designed as Stage 3 after neural dereverb (NemotronLabs RE-USE) and denoising
(DeepFilterNet3), turning distant desktop-mic recordings in untreated rooms into
broadcast-ready talking-head vocals without metallic artifacts or vowel pumping.

Signal chain:
  0. 48 kHz load + -19.0 LUFS pre-leveling + Silero VAD speech/pause envelope
     + speech-keyed black expander.
  1. 40 ms delayed tail-only dereverb (protects sustained vowels with 0 dB cut).
  2. Surgical room EQ (13-band Pedalboard) + gentle Soothe resonance tamer.
  3. Soft serial compression (1.8:1 -> 2.5:1) + SM7B warmth/air shelves
     + warm tube/chest velvet saturation.
  4. Optional class-balanced 1/3-octave minimum-phase spectral match
     (vowel vs. consonant/sibilant LTAS) + calibrated split-band de-esser
     + post-stop 8-16 kHz tail cleaner.
  5. Final pause-floor guard + EBU R128 loudness normalization (-13.8 LUFS)
     + 4x oversampled C1 soft-clipper -> 24-bit 48 kHz WAV + ffmpeg ebur128 check.

Usage:
    python audio/w3_surgical_master.py input_df3_48k.wav output_master_48k.wav
"""

from __future__ import annotations

import argparse
import importlib.resources
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from pedalboard import (
    Compressor,
    HighpassFilter,
    HighShelfFilter,
    LowShelfFilter,
    PeakFilter,
    Pedalboard,
)
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter, fftconvolve, medfilt, resample_poly, sosfiltfilt

SR = 48000
SILERO_SR = 16000
SILERO_STEP = 512  # 32 ms frame at 16 kHz

DEFAULT_REF_SPECTRA = (
    Path(__file__).resolve().parent.parent / "assets" / "sm7b_vocal_target_48k.npz"
)


class SileroVAD:
    """Portable Silero VAD v5 runner (prefers ONNX Runtime, falls back to PyTorch)."""

    def __init__(self, onnx_path: Optional[Path] = None, threads: int = 1) -> None:
        self._sess = None
        self._torch_model = None
        resolved_onnx = self._find_onnx_model(onnx_path)

        if resolved_onnx is not None:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.inter_op_num_threads = threads
            opts.intra_op_num_threads = threads
            self._sess = ort.InferenceSession(
                str(resolved_onnx),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            return

        # Fallback: try silero-vad Python package or torch.hub
        try:
            from silero_vad import load_silero_vad  # type: ignore[import-not-found]

            self._torch_model = load_silero_vad(onnx=False)
            self._torch_model.eval()
            return
        except ImportError:
            pass

        try:
            import torch

            model, _ = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                onnx=False,
                trust_repo=True,
            )
            model.eval()
            self._torch_model = model
            return
        except Exception as exc:
            raise SystemExit(
                "ERROR: Could not load Silero VAD (neither ONNX model nor silero-vad/torch.hub).\n"
                "Install with: pip install silero-vad onnxruntime\n"
                "Or pass --silero-onnx /path/to/silero_vad.onnx (or set SILERO_VAD_ONNX).\n"
                f"Underlying error: {exc}"
            ) from exc

    @staticmethod
    def _find_onnx_model(explicit_path: Optional[Path]) -> Optional[Path]:
        candidates = []
        if explicit_path is not None:
            candidates.append(explicit_path.expanduser())

        env_path = os.environ.get("SILERO_VAD_ONNX")
        if env_path:
            candidates.append(Path(env_path).expanduser())

        # Check installed silero_vad package data
        try:
            pkg_file = importlib.resources.files("silero_vad.data").joinpath("silero_vad.onnx")
            pkg_path = Path(str(pkg_file))
            if pkg_path.is_file():
                candidates.append(pkg_path)
        except Exception:
            pass

        # Standard PyTorch hub cache path (portable via Path.home())
        candidates.append(
            Path.home()
            / ".cache"
            / "torch"
            / "hub"
            / "snakers4_silero-vad_master"
            / "src"
            / "silero_vad"
            / "data"
            / "silero_vad.onnx"
        )

        for path in candidates:
            if path.is_file():
                return path
        return None

    def probs(self, x16: np.ndarray, pad_last: bool = True) -> np.ndarray:
        """Return one speech probability per 32 ms frame (512 samples at 16 kHz)."""
        x16 = np.asarray(x16, dtype=np.float32)
        if len(x16) == 0:
            return np.zeros(0, dtype=np.float32)

        end = len(x16) if pad_last else max(0, len(x16) - SILERO_STEP)
        if self._sess is not None:
            st = np.zeros((2, 1, 128), dtype=np.float32)
            ctx = np.zeros((1, 64), dtype=np.float32)
            sr_arr = np.array(SILERO_SR, dtype=np.int64)
            out_probs = []
            for pos in range(0, end, SILERO_STEP):
                fr = x16[pos : pos + SILERO_STEP]
                if len(fr) < SILERO_STEP:
                    fr = np.pad(fr, (0, SILERO_STEP - len(fr)))
                inp = np.concatenate([ctx, fr[None]], axis=1)
                o, st = self._sess.run(None, {"input": inp, "state": st, "sr": sr_arr})
                out_probs.append(float(o[0, 0]))
                ctx = inp[:, -64:]
            return np.asarray(out_probs, dtype=np.float32)

        import torch

        assert self._torch_model is not None
        self._torch_model.reset_states()
        out_probs = []
        with torch.no_grad():
            for pos in range(0, end, SILERO_STEP):
                fr = x16[pos : pos + SILERO_STEP]
                if len(fr) < SILERO_STEP:
                    fr = np.pad(fr, (0, SILERO_STEP - len(fr)))
                p = float(self._torch_model(torch.from_numpy(fr), SILERO_SR).item())
                out_probs.append(p)
        return np.asarray(out_probs, dtype=np.float32)


def load48(path: Path) -> np.ndarray:
    """Load audio as 48 kHz mono float32, auto-resampling if needed."""
    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if len(x) == 0:
        raise SystemExit(f"ERROR: Input audio is empty: {path}")
    if sr != SR:
        print(
            f"[W3_CodexA] Note: resampling input from {sr} Hz to {SR} Hz.",
            flush=True,
        )
        g = math.gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def compute_vad_envelope(x: np.ndarray, silero_onnx: Optional[Path] = None) -> np.ndarray:
    """Compute smooth [0, 1] speech activity envelope at 48 kHz using Silero VAD."""
    vad = SileroVAD(onnx_path=silero_onnx)
    x16 = resample_poly(x, SILERO_SR, SR).astype(np.float32)
    probs = vad.probs(x16, pad_last=True)
    if len(probs) == 0:
        return np.ones(len(x), dtype=np.float32)
    act = maximum_filter1d((probs > 0.12).astype(np.float32), size=7)
    up = np.repeat(act, int(0.032 * SR))[: len(x)]
    if len(up) < len(x):
        up = np.pad(up, (0, len(x) - len(up)), mode="edge")
    k_len = int(0.065 * SR)
    ker = np.hanning(k_len).astype(np.float32)
    ker /= ker.sum()
    return np.clip(fftconvolve(up, ker, mode="same")[: len(x)], 0.0, 1.0).astype(np.float32)


def speech_keyed_black_expander(
    x: np.ndarray,
    vad_mask: np.ndarray,
    thresh_db: float = -45.0,
    ratio: float = 3.5,
    max_atten_db: float = 24.0,
    vad_floor_db: float = 14.0,
    attack_ms: float = 10.0,
    release_ms: float = 115.0,
) -> np.ndarray:
    """Voice-band sidechain downward expander coupled with a soft Silero VAD floor."""
    blk = 48
    nb = len(x) // blk
    if nb < 1:
        return x.astype(np.float32)

    sos_sc = butter(2, [120.0, 4000.0], btype="bandpass", fs=SR, output="sos")
    sc = sosfiltfilt(sos_sc, x).astype(np.float32)
    rms_b = np.sqrt(np.mean(sc[: nb * blk].reshape(nb, blk) ** 2, axis=1) + 1e-12)
    aa = math.exp(-blk / (SR * attack_ms / 1000.0))
    ar = math.exp(-blk / (SR * release_ms / 1000.0))
    sm = np.empty_like(rms_b)
    cur = float(rms_b[0])
    for i in range(nb):
        v = float(rms_b[i])
        cur = aa * cur + (1.0 - aa) * v if v > cur else ar * cur + (1.0 - ar) * v
        sm[i] = cur
    db = 20.0 * np.log10(np.maximum(sm, 1e-9))
    below = np.maximum(thresh_db - db, 0.0)
    atten = np.minimum(below * (1.0 - 1.0 / ratio), max_atten_db)
    g_exp = np.interp(
        np.arange(len(x)),
        np.arange(nb) * blk + blk * 0.5,
        10.0 ** (-atten / 20.0),
    )
    g_vad = 10.0 ** (-(1.0 - vad_mask) * vad_floor_db / 20.0)
    return (x * g_exp * g_vad).astype(np.float32)


def delayed_tail_dereverb_codex(
    x: np.ndarray,
    strength: float = 0.22,
    max_cut_db: float = 2.5,
    delay_ms: float = 40.0,
) -> np.ndarray:
    """40 ms delayed average-energy tail-control (0.0 dB cut on steady vowels)."""
    n_fft, win_len, hop = 2048, 1024, 256
    win = np.hanning(win_len).astype(np.float32)
    pad = win_len
    xp = np.pad(x, (pad, pad + win_len), mode="reflect")
    freqs = np.fft.rfftfreq(n_fft, 1.0 / SR)
    band_w = np.clip((freqs - 120.0) / 60.0, 0.0, 1.0) * np.clip(
        (6500.0 - freqs) / 1500.0, 0.0, 1.0
    )

    delay_hops = max(1, int(round((delay_ms / 1000.0) * SR / hop)))
    alpha = math.exp(-hop / (SR * 0.085))
    min_g = float(10.0 ** (-max_cut_db / 20.0))
    hist = [np.zeros(len(freqs), dtype=np.float64) for _ in range(delay_hops + 1)]
    tail_avg = np.zeros(len(freqs), dtype=np.float64)
    g_sm = np.ones(len(freqs), dtype=np.float32)
    att = math.exp(-hop / (SR * 0.004))
    rel = math.exp(-hop / (SR * 0.025))

    out = np.zeros_like(xp, dtype=np.float32)
    wsum = np.zeros_like(xp, dtype=np.float32)
    for s in range(0, len(xp) - win_len + 1, hop):
        seg = xp[s : s + win_len] * win
        X = np.fft.rfft(seg, n=n_fft)
        pwr = (np.abs(X) ** 2).astype(np.float64)
        hist.append(pwr)
        delayed_p = hist.pop(0)
        tail_avg = alpha * tail_avg + (1.0 - alpha) * delayed_p
        drop_ratio = pwr / (tail_avg + 1e-12)
        is_tail = np.clip((0.25 - drop_ratio) / 0.15, 0.0, 1.0)
        g_raw = np.clip((pwr - strength * is_tail * tail_avg) / (pwr + 1e-12), min_g, 1.0)
        g_tgt = (1.0 - band_w * (1.0 - g_raw)).astype(np.float32)
        g_sm = np.where(
            g_tgt > g_sm,
            att * g_sm + (1.0 - att) * g_tgt,
            rel * g_sm + (1.0 - rel) * g_tgt,
        )
        y_seg = np.fft.irfft(X * g_sm, n=n_fft)[:win_len].astype(np.float32)
        out[s : s + win_len] += y_seg * win
        wsum[s : s + win_len] += win * win
    return (out / np.maximum(wsum, 1e-6))[pad : pad + len(x)].astype(np.float32)


def soothe_gentle_codex(
    x: np.ndarray,
    max_cut_db: float = 2.0,
    thresh_db: float = 6.0,
) -> np.ndarray:
    """Gentle dynamic spectral resonance tamer around 310 Hz (boxiness) and 2.8 kHz (harshness)."""
    n_fft, win_len, hop = 2048, 1024, 256
    win = np.hanning(win_len).astype(np.float32)
    pad = win_len
    xp = np.pad(x, (pad, pad + win_len), mode="reflect")
    freqs = np.fft.rfftfreq(n_fft, 1.0 / SR)
    zone = np.zeros_like(freqs, dtype=np.float32)
    zone += np.clip(1.0 - np.abs(np.log2(np.maximum(freqs, 20.0) / 310.0)) / 1.3, 0.0, 1.0)
    zone += 0.85 * np.clip(
        1.0 - np.abs(np.log2(np.maximum(freqs, 20.0) / 2800.0)) / 0.65, 0.0, 1.0
    )
    zone = np.clip(zone, 0.0, 1.0)

    out = np.zeros_like(xp, dtype=np.float32)
    wsum = np.zeros_like(xp, dtype=np.float32)
    g_sm = np.ones(len(freqs), dtype=np.float32)
    att = math.exp(-hop / (SR * 0.015))
    rel = math.exp(-hop / (SR * 0.095))
    for s in range(0, len(xp) - win_len + 1, hop):
        seg = xp[s : s + win_len] * win
        X = np.fft.rfft(seg, n=n_fft)
        mag_db = 20.0 * np.log10(np.abs(X) + 1e-8)
        env_db = medfilt(mag_db, kernel_size=19)
        excess = np.maximum(mag_db - env_db - thresh_db, 0.0) * zone
        cut_db = np.minimum(excess * 0.55, max_cut_db)
        g_tgt = (10.0 ** (-cut_db / 20.0)).astype(np.float32)
        g_sm = np.where(
            g_tgt < g_sm,
            att * g_sm + (1.0 - att) * g_tgt,
            rel * g_sm + (1.0 - rel) * g_tgt,
        )
        y_seg = np.fft.irfft(X * g_sm, n=n_fft)[:win_len].astype(np.float32)
        out[s : s + win_len] += y_seg * win
        wsum[s : s + win_len] += win * win
    return (out / np.maximum(wsum, 1e-6))[pad : pad + len(x)].astype(np.float32)


def proximity_velvet_no_air_hiss(x: np.ndarray, chest_blend: float = 0.26) -> np.ndarray:
    """Subtle asymmetric tube warmth + 75-175 Hz chest harmonic density without adding HF hiss."""
    x64 = x.astype(np.float64)
    y = np.tanh(1.38 * x64 + 0.14 * (x64**2)) / np.tanh(1.38)
    sos_lo = butter(2, [75.0, 175.0], btype="bandpass", fs=SR, output="sos")
    lo = sosfiltfilt(sos_lo, x64)
    lo_sat = np.tanh(2.4 * lo + 0.25 * (lo**2)) / np.tanh(2.4)
    out = y + chest_blend * lo_sat
    sos_dc = butter(2, 30.0, btype="highpass", fs=SR, output="sos")
    return sosfiltfilt(sos_dc, out).astype(np.float32)


def minphase_class_match_from_npz(
    sig: np.ndarray,
    ref_npz: Path,
    strength: float = 0.55,
) -> np.ndarray:
    """Apply minimum-phase 1/3-octave class-balanced (vowel vs. consonant) spectral EQ."""
    ref_d = np.load(str(ref_npz))
    freqs = ref_d["freqs"].astype(np.float64)
    dv_r = ref_d["dv_r"].astype(np.float64)
    dc_r = ref_d["dc_r"].astype(np.float64)
    norm_r = float(ref_d["norm_r"][0])
    n_fft = int(ref_d["n_fft"][0])
    hop = 2048

    if len(sig) < n_fft:
        print(
            f"[W3_CodexA] Skipping spectral match: audio shorter than n_fft ({n_fft} samples).",
            flush=True,
        )
        return sig

    win = np.hanning(n_fft)
    m_v = (freqs >= 250.0) & (freqs <= 2500.0)
    m_c = (freqs >= 3500.0) & (freqs <= 12000.0)

    # Sample up to ~1200 evenly distributed frames for fast, representative LTAS
    max_starts = list(range(0, max(1, len(sig) - n_fft), hop))
    stride = max(1, len(max_starts) // 1200)
    v_sp, c_sp = [], []
    for i in max_starts[::stride]:
        sp = np.abs(np.fft.rfft(sig[i : i + n_fft] * win)) ** 2
        ev = 10.0 * math.log10(float(np.mean(sp[m_v])) + 1e-12)
        ec = 10.0 * math.log10(float(np.mean(sp[m_c])) + 1e-12)
        if ev > -10.0 and (ev - ec) > 12.0:
            v_sp.append(sp)
        if ec > -22.0 and (ec - ev) > -8.0:
            c_sp.append(sp)

    if not v_sp:
        print(
            "[W3_CodexA] Skipping spectral match: no voiced vowel frames detected.",
            flush=True,
        )
        return sig

    dv_s = 10.0 * np.log10(np.mean(v_sp, axis=0) + 1e-12)
    dc_s = 10.0 * np.log10(np.mean(c_sp, axis=0) + 1e-12) if c_sp else dv_s
    norm_s = float(np.mean(dv_s[m_v]))

    diff_v = (dv_r - norm_r) - (dv_s - norm_s)
    diff_c = (dc_r - norm_r) - (dc_s - norm_s)
    w_hi = np.clip((freqs - 2500.0) / 1000.0, 0.0, 1.0)
    raw = (1.0 - w_hi) * diff_v + w_hi * diff_c

    sm = np.zeros_like(raw)
    oct_factor = 2.0 ** (1.0 / 6.0)
    for i, f in enumerate(freqs):
        if f < 60.0:
            continue
        m = (freqs >= f / oct_factor) & (freqs <= f * oct_factor)
        sm[i] = float(np.mean(raw[m])) if np.any(m) else raw[i]

    max_b = np.where(freqs > 4000.0, 0.0, 1.5)
    g = np.clip(sm * strength, -4.0, max_b)
    g *= np.clip((freqs - 60.0) / 30.0, 0.0, 1.0) * np.clip(
        (16500.0 - freqs) / 2500.0, 0.0, 1.0
    )

    ceps = np.fft.irfft(np.log(np.maximum(10.0 ** (g / 20.0), 1e-5)), n=n_fft)
    w = np.zeros(n_fft)
    w[0] = 1.0
    w[1 : n_fft // 2] = 2.0
    w[n_fft // 2] = 1.0
    taps = 2049
    h = np.fft.irfft(np.exp(np.fft.rfft(ceps * w)), n=n_fft)[:taps]
    fade = np.ones(taps)
    fade[-128:] = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, 128)))
    return fftconvolve(sig, (h * fade).astype(np.float32), mode="full")[: len(sig)].astype(
        np.float32
    )


def calibrated_deesser_codex(x: np.ndarray, max_cut_db: float = 3.2) -> np.ndarray:
    """Split-band 5.2-12 kHz de-esser auto-calibrated to the speaker's vocal RMS."""
    blk = 48
    nb = len(x) // blk
    if nb < 1:
        return x.astype(np.float32)

    voice = sosfiltfilt(
        butter(2, [300.0, 2500.0], btype="bandpass", fs=SR, output="sos"), x
    ).astype(np.float32)
    act = voice[np.abs(voice) > 0.01]
    v_rms_db = (
        20.0 * math.log10(float(np.sqrt(np.mean(act**2) + 1e-12)))
        if len(act) > 0
        else -20.0
    )
    thresh_db = v_rms_db - 8.0

    sib = sosfiltfilt(
        butter(2, [5200.0, 12000.0], btype="bandpass", fs=SR, output="sos"), x
    ).astype(np.float32)
    rest = x - sib
    rms = np.sqrt(np.mean(sib[: nb * blk].reshape(nb, blk) ** 2, axis=1) + 1e-12)
    aa = math.exp(-blk / (SR * 0.002))
    ar = math.exp(-blk / (SR * 0.025))
    sm = np.empty_like(rms)
    cur = float(rms[0])
    for i in range(nb):
        v = float(rms[i])
        cur = aa * cur + (1.0 - aa) * v if v > cur else ar * cur + (1.0 - ar) * v
        sm[i] = cur
    db = 20.0 * np.log10(np.maximum(sm, 1e-9))
    cut = np.minimum(np.maximum(db - thresh_db, 0.0) * 0.65, max_cut_db)
    g = np.interp(
        np.arange(len(x)),
        np.arange(nb) * blk + blk * 0.5,
        10.0 ** (-cut / 20.0),
    ).astype(np.float32)
    return (rest + sib * g).astype(np.float32)


def post_stop_hf_tail_cleaner_codex(
    x: np.ndarray,
    src_norm19: np.ndarray,
    max_cut_db: float = 6.5,
) -> np.ndarray:
    """Attenuate residual 7.8+ kHz breath/room tails immediately after speech stops."""
    blk = 48
    nb = len(x) // blk
    if nb < 1:
        return x.astype(np.float32)

    lo = sosfiltfilt(butter(4, 7800.0, btype="lowpass", fs=SR, output="sos"), x).astype(
        np.float32
    )
    hi = (x - lo).astype(np.float32)
    rms_src = np.sqrt(np.mean(src_norm19[: nb * blk].reshape(nb, blk) ** 2, axis=1) + 1e-12)
    db_src = 20.0 * np.log10(np.maximum(rms_src, 1e-9))
    is_quiet = np.clip((-45.5 - db_src) / 4.0, 0.0, 1.0)
    aa = math.exp(-blk / (SR * 0.045))
    ar = math.exp(-blk / (SR * 0.003))
    sm = np.empty_like(is_quiet)
    cur = 0.0
    for i in range(nb):
        v = float(is_quiet[i])
        cur = aa * cur + (1.0 - aa) * v if v > cur else ar * cur + (1.0 - ar) * v
        sm[i] = cur
    g = np.interp(
        np.arange(len(x)),
        np.arange(nb) * blk + blk * 0.5,
        10.0 ** (-(sm * max_cut_db) / 20.0),
    ).astype(np.float32)
    return (lo + hi * g).astype(np.float32)


def soft_clip_c1_4x(
    x: np.ndarray,
    thresh_db: float = -5.2,
    ceil_db: float = -2.0,
) -> np.ndarray:
    """Chunked 4x oversampled C1-continuous tanh soft-clipper for true-peak control."""
    chunk = 60 * SR
    out = np.empty_like(x, dtype=np.float32)
    th = 10.0 ** (thresh_db / 20.0)
    cl = 10.0 ** (ceil_db / 20.0)
    knee = max(cl - th, 1e-5)
    for s in range(0, len(x), chunk):
        seg = x[s : s + chunk]
        x4 = resample_poly(seg, 4, 1).astype(np.float64)
        a = np.abs(x4)
        y = np.where(
            a <= th,
            x4,
            np.sign(x4) * (th + knee * np.tanh(np.maximum(a - th, 0.0) / knee)),
        )
        out[s : s + len(seg)] = resample_poly(y, 1, 4)[: len(seg)].astype(np.float32)
    return out


def master_w3_codex_a(
    in_wav: Path,
    out_wav: Path,
    ref_spectra: Optional[Path] = DEFAULT_REF_SPECTRA,
    no_spectral_match: bool = False,
    match_strength: float = 0.55,
    target_lufs: float = -13.8,
    silero_onnx: Optional[Path] = None,
    mono_out: bool = False,
) -> None:
    print(f"[W3_CodexA] Loading {in_wav}...", flush=True)
    src = load48(in_wav)
    meter = pyln.Meter(SR)

    in_lufs = float(meter.integrated_loudness(src))
    if not math.isfinite(in_lufs):
        print(
            "[W3_CodexA] WARNING: Input loudness is non-finite (silent/too short); "
            "skipping pre-normalization.",
            file=sys.stderr,
            flush=True,
        )
    else:
        src = (src * (10.0 ** ((-19.0 - in_lufs) / 20.0))).astype(np.float32)

    print(f"[W3_CodexA] Computing Silero VAD ({len(src) / SR:.1f}s)...", flush=True)
    vad_mask = compute_vad_envelope(src, silero_onnx=silero_onnx)

    base = speech_keyed_black_expander(
        src,
        vad_mask,
        thresh_db=-45.0,
        ratio=3.5,
        max_atten_db=24.0,
        vad_floor_db=14.0,
    )

    print("[W3_CodexA] Stage 1: 40 ms delayed tail dereverb...", flush=True)
    y = delayed_tail_dereverb_codex(base, strength=0.22, max_cut_db=2.5, delay_ms=40.0)

    print("[W3_CodexA] Stage 2: Surgical room EQ + gentle Soothe...", flush=True)
    surgical_eq = Pedalboard(
        [
            HighpassFilter(cutoff_frequency_hz=72.0),
            PeakFilter(cutoff_frequency_hz=106.0, gain_db=+3.4, q=1.7),
            PeakFilter(cutoff_frequency_hz=148.0, gain_db=-4.2, q=3.2),
            PeakFilter(cutoff_frequency_hz=265.0, gain_db=+1.4, q=1.8),
            PeakFilter(cutoff_frequency_hz=500.0, gain_db=+1.5, q=2.8),
            PeakFilter(cutoff_frequency_hz=635.0, gain_db=-2.2, q=3.0),
            PeakFilter(cutoff_frequency_hz=800.0, gain_db=-1.8, q=2.4),
            PeakFilter(cutoff_frequency_hz=1270.0, gain_db=-2.2, q=2.4),
            PeakFilter(cutoff_frequency_hz=1430.0, gain_db=+1.5, q=2.5),
            PeakFilter(cutoff_frequency_hz=2650.0, gain_db=-3.0, q=1.9),
            PeakFilter(cutoff_frequency_hz=5200.0, gain_db=+1.5, q=1.4),
            PeakFilter(cutoff_frequency_hz=7600.0, gain_db=+1.8, q=1.4),
            HighShelfFilter(cutoff_frequency_hz=11500.0, gain_db=+2.2, q=0.7),
        ]
    )
    y = surgical_eq(y[None, :], SR)[0]
    y = soothe_gentle_codex(y, max_cut_db=2.0, thresh_db=6.0)

    print("[W3_CodexA] Stage 3: Soft serial comp + SM7B shelves + warm velvet...", flush=True)
    comp = Pedalboard(
        [
            Compressor(threshold_db=-25.0, ratio=1.8, attack_ms=18.0, release_ms=90.0),
            Compressor(threshold_db=-23.5, ratio=2.5, attack_ms=3.0, release_ms=45.0),
            LowShelfFilter(cutoff_frequency_hz=120.0, gain_db=+1.5, q=0.7),
            HighShelfFilter(cutoff_frequency_hz=10500.0, gain_db=-1.5, q=0.7),
        ]
    )
    y = comp(y[None, :], SR)[0]
    y = proximity_velvet_no_air_hiss(y, chest_blend=0.26)

    if no_spectral_match:
        print(
            "[W3_CodexA] Stage 4: Spectral match disabled + calibrated de-esser + post-stop tail cleaner...",
            flush=True,
        )
    else:
        if ref_spectra is None or not ref_spectra.is_file():
            raise SystemExit(
                f"ERROR: Spectral target profile not found: {ref_spectra}\n"
                "Provide --ref-spectra /path/to/target.npz, build one with "
                "audio/build_spectral_target.py, or pass --no-spectral-match."
            )
        print(
            f"[W3_CodexA] Stage 4: Class-balanced 1/3-oct match ({ref_spectra.name}, "
            f"strength={match_strength:.2f}) + calibrated de-esser + post-stop tail cleaner...",
            flush=True,
        )
        y = minphase_class_match_from_npz(y, ref_spectra, strength=match_strength)

    y = calibrated_deesser_codex(y, max_cut_db=3.2)
    y = post_stop_hf_tail_cleaner_codex(y, src, max_cut_db=6.5)

    print(
        f"[W3_CodexA] Stage 5: Final pause guard + {target_lufs:.1f} LUFS + 4x C1 soft clip...",
        flush=True,
    )
    y = speech_keyed_black_expander(
        y,
        vad_mask,
        thresh_db=-44.0,
        ratio=3.2,
        max_atten_db=22.0,
        vad_floor_db=16.0,
        attack_ms=8.0,
        release_ms=115.0,
    )
    l1 = float(meter.integrated_loudness(np.stack([y, y], axis=1)))
    if math.isfinite(l1):
        y = (y * (10.0 ** ((target_lufs - l1) / 20.0))).astype(np.float32)
    y = soft_clip_c1_4x(y, thresh_db=-5.2, ceil_db=-2.0)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    out_data = y if mono_out else np.stack([y, y], axis=1)
    sf.write(str(out_wav), out_data, SR, subtype="PCM_24")

    # Verify floor percentiles & EBU R128 loudness via ffmpeg
    hop50 = int(0.05 * SR)
    if len(y) > hop50:
        fr = np.array(
            [
                20.0 * math.log10(float(np.sqrt(np.mean(y[i : i + hop50] ** 2) + 1e-12)))
                for i in range(0, len(y) - hop50, hop50)
            ]
        )
        p2, p5, p95 = np.percentile(fr, [2, 5, 95])
        floor_summary = f"p2={p2:.1f} p5={p5:.1f} p95={p95:.1f}"
    else:
        floor_summary = "short clip (<50ms)"

    eb_summary = "ffmpeg not found (ebur128 check skipped)"
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        chk = subprocess.run(
            [
                ffmpeg_bin,
                "-i",
                str(out_wav),
                "-filter_complex",
                "ebur128=peak=true",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
        )
        eb_lines = [
            line.strip()
            for line in chk.stderr.splitlines()
            if ("I:" in line or "Peak:" in line or "LRA:" in line) and "t: " not in line
        ]
        if eb_lines:
            eb_summary = " | ".join(eb_lines)

    print(f"[W3_CodexA] VERIFIED: {floor_summary} | {eb_summary}", flush=True)
    print(f"[W3_CodexA] SAVED -> {out_wav}", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="W3_CodexA_PureSurgical 48 kHz studio vocal mastering chain."
    )
    ap.add_argument("in_wav", help="Input denoised/dereverbed 48 kHz WAV")
    ap.add_argument("out_wav", help="Output 24-bit 48 kHz mastered WAV")
    ap.add_argument(
        "--ref-spectra",
        type=Path,
        default=DEFAULT_REF_SPECTRA,
        help=f"Class-balanced 1/3-octave .npz target profile (default: {DEFAULT_REF_SPECTRA})",
    )
    ap.add_argument(
        "--no-spectral-match",
        action="store_true",
        help="Disable Stage 4 class-balanced 1/3-octave spectral matching",
    )
    ap.add_argument(
        "--match-strength",
        type=float,
        default=0.55,
        help="Spectral match blend strength in [0.0, 1.0] (default: 0.55)",
    )
    ap.add_argument(
        "--target-lufs",
        type=float,
        default=-13.8,
        help="Integrated loudness target in LUFS (default: -13.8)",
    )
    ap.add_argument(
        "--silero-onnx",
        type=Path,
        default=None,
        help="Optional explicit path to silero_vad.onnx (or env SILERO_VAD_ONNX)",
    )
    ap.add_argument(
        "--mono",
        action="store_true",
        help="Write single-channel mono WAV instead of dual-mono stereo WAV",
    )
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    master_w3_codex_a(
        in_wav=Path(args.in_wav).expanduser().resolve(),
        out_wav=Path(args.out_wav).expanduser().resolve(),
        ref_spectra=args.ref_spectra.expanduser().resolve() if args.ref_spectra else None,
        no_spectral_match=args.no_spectral_match,
        match_strength=args.match_strength,
        target_lufs=args.target_lufs,
        silero_onnx=args.silero_onnx,
        mono_out=args.mono,
    )


if __name__ == "__main__":
    main()
