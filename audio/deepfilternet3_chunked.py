#!/usr/bin/env python3
"""Portable 48 kHz chunked overlap-add DeepFilterNet3 runner.

Processes arbitrarily long talking-head recordings in overlapping chunks with
raised-cosine overlap-add so CPU/RAM usage stays bounded and output sample count
matches the 48 kHz input with 0 ms drift.

Features:
  - Compatibility shim for ``torchaudio.backend.common.AudioMetaData`` under
    PyTorch/torchaudio 2.1+.
  - Auto-resamples inputs whose sample rate != 48 kHz (with a clear warning).
  - Handles mono or multi-channel audio cleanly (downmixes to mono by default,
    or preserves stereo channels with ``--preserve-stereo``).
  - NaN/Inf guard and exact sample-count preservation.

Usage:
    python audio/deepfilternet3_chunked.py input_48k.wav output_df3.wav \\
        --chunk-s 120.0 --overlap-s 2.0
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import soundfile as sf

# Compatibility stub required by DeepFilterNet3 under torchaudio >= 2.1
if "torchaudio.backend" not in sys.modules:
    _m_b = types.ModuleType("torchaudio.backend")
    _m_c = types.ModuleType("torchaudio.backend.common")

    class AudioMetaData:  # noqa: D101
        pass

    _m_c.AudioMetaData = AudioMetaData  # type: ignore[attr-defined]
    _m_b.common = _m_c  # type: ignore[attr-defined]
    sys.modules["torchaudio.backend"] = _m_b
    sys.modules["torchaudio.backend.common"] = _m_c

import torch

TARGET_SR = 48000


def _resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample [samples, channels] float32 audio using scipy or ffmpeg fallback."""
    try:
        from scipy.signal import resample_poly

        g = math.gcd(target_sr, orig_sr)
        up, down = target_sr // g, orig_sr // g
        return resample_poly(audio, up, down, axis=0).astype(np.float32)
    except ImportError:
        pass

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise SystemExit(
            f"ERROR: Input is {orig_sr} Hz (DeepFilterNet3 requires {target_sr} Hz), "
            "and neither scipy nor ffmpeg is available for resampling."
        )

    channels = audio.shape[1]
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf_in, tempfile.NamedTemporaryFile(
        suffix=".wav", delete=False
    ) as tf_out:
        in_tmp, out_tmp = tf_in.name, tf_out.name
    try:
        sf.write(in_tmp, audio, orig_sr, subtype="FLOAT")
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-i",
                in_tmp,
                "-ac",
                str(channels),
                "-ar",
                str(target_sr),
                "-c:a",
                "pcm_f32le",
                out_tmp,
            ],
            check=True,
        )
        y, out_sr = sf.read(out_tmp, always_2d=True, dtype="float32")
        assert out_sr == target_sr
        return y
    finally:
        for p in (in_tmp, out_tmp):
            if os.path.exists(p):
                os.remove(p)


def load_audio_48k(in_path: Path, preserve_stereo: bool) -> Tuple[np.ndarray, int]:
    """Load audio into float32 [samples, channels] at 48 kHz, returning (audio, orig_sr)."""
    try:
        x, orig_sr = sf.read(str(in_path), always_2d=True, dtype="float32")
    except Exception:
        # Container formats like mp4/mkv/m4a: decode via ffmpeg directly at 48 kHz
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise
        print(
            f"[DF3] Decoding container via ffmpeg at {TARGET_SR} Hz: {in_path.name}",
            flush=True,
        )
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = tf.name
        try:
            cmd = [ffmpeg_bin, "-y", "-v", "error", "-i", str(in_path)]
            if not preserve_stereo:
                cmd += ["-ac", "1"]
            cmd += ["-ar", str(TARGET_SR), "-c:a", "pcm_f32le", tmp_wav]
            subprocess.run(cmd, check=True)
            x, orig_sr = sf.read(tmp_wav, always_2d=True, dtype="float32")
        finally:
            if os.path.exists(tmp_wav):
                os.remove(tmp_wav)

    if x.shape[0] == 0:
        raise SystemExit(f"ERROR: Input audio is empty: {in_path}")

    if not preserve_stereo and x.shape[1] > 1:
        x = x.mean(axis=1, keepdims=True).astype(np.float32)

    if orig_sr != TARGET_SR:
        print(
            f"[DF3] WARNING: Input sample rate is {orig_sr} Hz != {TARGET_SR} Hz; "
            f"auto-resampling to {TARGET_SR} Hz.",
            file=sys.stderr,
            flush=True,
        )
        x = _resample_audio(x, orig_sr, TARGET_SR)

    return x, orig_sr


def raised_cosine_weights(
    orig_len: int,
    ov_n: int,
    fade_in: bool,
    fade_out: bool,
) -> np.ndarray:
    w = np.ones(orig_len, dtype=np.float64)
    if fade_in and ov_n > 0:
        f = min(ov_n, orig_len)
        w[:f] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, f, dtype=np.float64)))
    if fade_out and ov_n > 0:
        f = min(ov_n, orig_len)
        w[-f:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, f, dtype=np.float64)))
    return w


def enhance_channel_chunked(
    sig: np.ndarray,
    model,
    df_state,
    chunk_n: int,
    ov_n: int,
    atten_lim_db: Optional[float],
    ch_label: str = "",
) -> np.ndarray:
    """Run DeepFilterNet3 in raised-cosine overlapping chunks with exact length output."""
    from df.enhance import enhance  # type: ignore[import-not-found]

    total_samples = len(sig)
    step_n = max(1, chunk_n - ov_n)
    out = np.zeros(total_samples, dtype=np.float64)
    wsum = np.zeros(total_samples, dtype=np.float64)

    total_chunks = 1 if total_samples <= chunk_n else int(np.ceil((total_samples - ov_n) / step_n))
    pos = 0
    idx = 0
    t_start = time.time()

    while pos < total_samples:
        end = min(total_samples, pos + chunk_n)
        seg = sig[pos:end]
        orig_len = len(seg)

        t = torch.from_numpy(seg)[None, :]
        if atten_lim_db is not None:
            y = enhance(model, df_state, t, atten_lim_db=atten_lim_db)
        else:
            y = enhance(model, df_state, t)
        y_np = y.squeeze(0).detach().cpu().numpy().astype(np.float64)

        if len(y_np) < orig_len:
            y_np = np.pad(y_np, (0, orig_len - len(y_np)), mode="constant")
        else:
            y_np = y_np[:orig_len]

        if not np.all(np.isfinite(y_np)):
            y_np = np.nan_to_num(y_np, nan=0.0, posinf=0.0, neginf=0.0)

        w = raised_cosine_weights(
            orig_len=orig_len,
            ov_n=ov_n,
            fade_in=(pos > 0),
            fade_out=(end < total_samples),
        )
        out[pos:end] += y_np * w
        wsum[pos:end] += w

        idx += 1
        elapsed = time.time() - t_start
        eta = (elapsed / idx) * max(0, total_chunks - idx)
        print(
            f"[DF3{ch_label}] chunk {idx}/{total_chunks}: "
            f"{end / TARGET_SR:.1f}/{total_samples / TARGET_SR:.1f}s "
            f"| elapsed={elapsed:.1f}s | ETA={eta:.1f}s",
            flush=True,
        )

        if end == total_samples:
            break
        pos += step_n

    out /= np.maximum(wsum, 1e-8)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    assert len(out) == total_samples, "Sample length drift detected"
    return out.astype(np.float32)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Run 48 kHz DeepFilterNet3 in low-RAM overlapping chunks."
    )
    ap.add_argument("in_wav", help="Input audio file")
    ap.add_argument("out_wav", help="Output 48 kHz 24-bit PCM WAV path")
    ap.add_argument(
        "--chunk-s",
        type=float,
        default=120.0,
        help="Chunk duration in seconds (default: 120.0)",
    )
    ap.add_argument(
        "--overlap-s",
        type=float,
        default=2.0,
        help="Overlap duration in seconds for raised-cosine OLA (default: 2.0)",
    )
    ap.add_argument(
        "--atten-lim-db",
        type=float,
        default=None,
        help="Optional DeepFilterNet3 maximum attenuation limit in dB (default: unlimited)",
    )
    ap.add_argument(
        "--post-filter",
        action="store_true",
        help="Enable DeepFilterNet3 post-filter (disabled by default to preserve natural voice)",
    )
    ap.add_argument(
        "--preserve-stereo",
        action="store_true",
        help="Process each channel independently instead of downmixing to mono",
    )
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()

    if args.chunk_s <= 0.0:
        raise SystemExit("ERROR: --chunk-s must be > 0.")
    if args.overlap_s < 0.0 or args.overlap_s >= args.chunk_s:
        raise SystemExit("ERROR: --overlap-s must satisfy 0 <= overlap_s < chunk_s.")

    in_path = Path(args.in_wav).expanduser().resolve()
    out_path = Path(args.out_wav).expanduser().resolve()

    audio, _ = load_audio_48k(in_path, preserve_stereo=args.preserve_stereo)
    total_samples, n_ch = audio.shape

    from df.enhance import init_df  # type: ignore[import-not-found]

    model, df_state, _ = init_df(post_filter=args.post_filter)
    chunk_n = max(1, int(round(args.chunk_s * TARGET_SR)))
    ov_n = max(0, int(round(args.overlap_s * TARGET_SR)))

    t0 = time.time()
    channels_out = []
    for c in range(n_ch):
        label = f" ch{c + 1}/{n_ch}" if n_ch > 1 else ""
        ch_out = enhance_channel_chunked(
            sig=audio[:, c],
            model=model,
            df_state=df_state,
            chunk_n=chunk_n,
            ov_n=ov_n,
            atten_lim_db=args.atten_lim_db,
            ch_label=label,
        )
        channels_out.append(ch_out)

    result = channels_out[0] if n_ch == 1 else np.stack(channels_out, axis=1)
    assert result.shape[0] == total_samples

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), result, TARGET_SR, subtype="PCM_24")
    print(
        f"[DF3] DONE -> {out_path} ({total_samples} samples, {n_ch} ch, "
        f"{total_samples / TARGET_SR:.2f}s in {time.time() - t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
