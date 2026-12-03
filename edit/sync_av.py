#!/usr/bin/env python3
"""Multi-window FFT cross-correlation A/V sync and clock-drift analyzer.

Computes sample-accurate synchronization between a camera recording (video or audio)
and an external studio microphone recording across evenly spaced analysis windows,
then fits a linear model to measure both initial offset and hardware clock drift.

Convention:
    cam_t = mic_t + offset_s + (slope_ppm * 1e-6) * mic_t
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_SR = 16000
CORR_WARN_THRESHOLD = 0.35
DRIFT_WARN_MS_PER_HOUR = 30.0


def extract_mono_f32(path: str, sr: int = DEFAULT_SR) -> np.ndarray:
    """Decode any audio/video file to mono float32 PCM at `sr` Hz via ffmpeg."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found in PATH. Please install ffmpeg.")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Input file not found: {path}")

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "f32le",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed decoding '{path}': {err}")
    if not proc.stdout:
        raise RuntimeError(f"No audio stream decoded from '{path}'.")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def fft_bandpass(x: np.ndarray, sr: int, f_lo: float = 200.0, f_hi: float = 3600.0) -> np.ndarray:
    """Zero-phase speech-bandpass filter using pure NumPy FFT (no scipy required)."""
    n = len(x)
    if n < 64:
        return x.astype(np.float64)
    nfft = 1 << (n - 1).bit_length()
    spec = np.fft.rfft(x.astype(np.float64), n=nfft)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / sr)
    # Smooth cosine roll-off at band edges to avoid ringing
    mask = np.ones_like(freqs)
    lo_edge = f_lo * 0.75
    hi_edge = min(f_hi * 1.15, sr * 0.49)
    mask[freqs < lo_edge] = 0.0
    mask[freqs > hi_edge] = 0.0
    lo_ramp = (freqs >= lo_edge) & (freqs < f_lo)
    if np.any(lo_ramp):
        u = (freqs[lo_ramp] - lo_edge) / max(f_lo - lo_edge, 1e-6)
        mask[lo_ramp] = 0.5 * (1.0 - np.cos(math.pi * u))
    hi_ramp = (freqs > f_hi) & (freqs <= hi_edge)
    if np.any(hi_ramp):
        u = (freqs[hi_ramp] - f_hi) / max(hi_edge - f_hi, 1e-6)
        mask[hi_ramp] = 0.5 * (1.0 + np.cos(math.pi * u))
    out = np.fft.irfft(spec * mask, n=nfft)[:n]
    return out


def xcorr_window(
    cam: np.ndarray,
    mic: np.ndarray,
    sr: int,
    t_mic_start: float,
    win_s: float,
    center_offset_s: float,
    search_radius_s: float,
) -> tuple[float, float]:
    """Compute exact normalized cross-correlation peak in one window.

    Returns:
        (offset_s, peak_r) where cam_t = mic_t + offset_s.
    """
    m0 = int(round(t_mic_start * sr))
    L = int(round(win_s * sr))
    if m0 < 0 or m0 + L > len(mic) or L < sr:
        return center_offset_s, 0.0

    # Camera search span covering [t_mic_start + center_offset_s - search_radius_s,
    #                              t_mic_start + win_s + center_offset_s + search_radius_s]
    c_start_ideal = int(round((t_mic_start + center_offset_s - search_radius_s) * sr))
    c_end_ideal = int(round((t_mic_start + win_s + center_offset_s + search_radius_s) * sr))
    c0 = max(0, c_start_ideal)
    c1 = min(len(cam), c_end_ideal)
    if c1 - c0 <= L + 4:
        return center_offset_s, 0.0

    mic_seg = fft_bandpass(mic[m0 : m0 + L], sr)
    cam_seg = fft_bandpass(cam[c0:c1], sr)

    mic_seg = mic_seg - np.mean(mic_seg)
    mic_energy = float(np.dot(mic_seg, mic_seg))
    if mic_energy < 1e-10:
        return center_offset_s, 0.0

    M = len(cam_seg)
    n_valid = M - L + 1
    nfft = 1 << (M + L - 1).bit_length()

    # corr[k] = sum_{n=0..L-1} cam_seg[n + k] * mic_seg[n]
    X = np.fft.rfft(cam_seg, n=nfft)
    Y = np.fft.rfft(mic_seg, n=nfft)
    corr = np.fft.irfft(X * np.conj(Y), n=nfft)[:n_valid]

    # Exact sliding variance of cam_seg over length L for true Pearson r
    cs1 = np.concatenate(([0.0], np.cumsum(cam_seg)))
    cs2 = np.concatenate(([0.0], np.cumsum(cam_seg * cam_seg)))
    sum_c = cs1[L : L + n_valid] - cs1[:n_valid]
    sum_c2 = cs2[L : L + n_valid] - cs2[:n_valid]
    cam_var = np.maximum(sum_c2 - (sum_c * sum_c) / L, 1e-12)

    r_curve = corr / np.sqrt(mic_energy * cam_var)
    k_peak = int(np.argmax(r_curve))
    r_peak = float(r_curve[k_peak])

    # Sub-sample parabolic refinement around peak
    k_refined = float(k_peak)
    if 0 < k_peak < n_valid - 1:
        y_l = float(r_curve[k_peak - 1])
        y_0 = float(r_curve[k_peak])
        y_r = float(r_curve[k_peak + 1])
        denom = y_l - 2.0 * y_0 + y_r
        if abs(denom) > 1e-12:
            delta = 0.5 * (y_l - y_r) / denom
            if -1.0 <= delta <= 1.0:
                k_refined += delta

    # cam_t - mic_t = (c0 + k_refined - m0) / sr
    offset_s = (c0 + k_refined - m0) / float(sr)
    return offset_s, r_peak


def choose_window_starts(mic_dur: float, cam_dur: float, n_windows: int, win_s: float) -> tuple[list[float], float]:
    """Select evenly spaced analysis window start times within overlapping duration."""
    common_dur = min(mic_dur, cam_dur)
    eff_win = min(win_s, max(3.0, common_dur * 0.45))
    if common_dur < eff_win + 1.0:
        return [0.0], max(1.0, common_dur - 0.5)

    margin = min(15.0, max(1.0, common_dur * 0.03))
    start_min = margin
    start_max = max(start_min, common_dur - eff_win - margin)
    if start_max <= start_min + 1.0 or n_windows <= 1:
        return [start_min], eff_win

    max_possible = max(1, int((start_max - start_min) / max(eff_win * 0.5, 1.0)) + 1)
    k = min(n_windows, max_possible)
    starts = np.linspace(start_min, start_max, k).tolist()
    return [round(float(s), 3) for s in starts], eff_win


def fit_offset_and_drift(
    windows: list[dict[str, Any]],
) -> tuple[float, float, float, float]:
    """Fit cam_t - mic_t = offset_s + slope * t_s using robust weighted least squares.

    Returns:
        (offset_s, slope_ppm, drift_ms_per_hour, residual_std_ms)
    """
    valid = [w for w in windows if w["r"] >= 0.20]
    if not valid:
        valid = sorted(windows, key=lambda w: w["r"], reverse=True)[: max(1, len(windows) // 2)]

    ts = np.array([w["t_s"] for w in valid], dtype=np.float64)
    ys = np.array([w["offset_s"] for w in valid], dtype=np.float64)
    rs = np.array([max(w["r"], 0.05) for w in valid], dtype=np.float64)

    # Outlier rejection via MAD when we have >= 4 windows
    if len(valid) >= 4:
        med = float(np.median(ys))
        mad = float(np.median(np.abs(ys - med)))
        tol = max(0.050, 4.5 * 1.4826 * mad)
        inliers = np.abs(ys - med) <= tol
        if int(np.sum(inliers)) >= 2:
            ts = ts[inliers]
            ys = ys[inliers]
            rs = rs[inliers]

    weights = rs * rs

    if len(ts) < 2 or float(np.ptp(ts)) < 5.0:
        offset_s = float(np.average(ys, weights=weights))
        return offset_s, 0.0, 0.0, 0.0

    # Weighted linear regression: y = a + b * t
    w_sum = float(np.sum(weights))
    t_mean = float(np.sum(weights * ts) / w_sum)
    y_mean = float(np.sum(weights * ys) / w_sum)
    dt = ts - t_mean
    dy = ys - y_mean
    denom = float(np.sum(weights * dt * dt))
    slope = float(np.sum(weights * dt * dy) / denom) if denom > 1e-12 else 0.0
    intercept = y_mean - slope * t_mean

    residuals = ys - (intercept + slope * ts)
    residual_std_ms = float(np.sqrt(np.mean(residuals * residuals)) * 1000.0)
    slope_ppm = slope * 1e6
    drift_ms_per_hour = slope * 3600.0 * 1000.0  # == slope_ppm * 3.6
    return intercept, slope_ppm, drift_ms_per_hour, residual_std_ms


def analyze_sync(
    cam_path: str,
    mic_path: str,
    n_windows: int = 6,
    window_sec: float = 30.0,
    max_lag_s: float = 60.0,
    sr: int = DEFAULT_SR,
) -> dict[str, Any]:
    """Run coarse + 6-window fine A/V sync analysis and return structured report."""
    cam = extract_mono_f32(cam_path, sr=sr)
    mic = extract_mono_f32(mic_path, sr=sr)
    cam_dur = len(cam) / float(sr)
    mic_dur = len(mic) / float(sr)

    starts, eff_win = choose_window_starts(mic_dur, cam_dur, n_windows, window_sec)

    # Step 1: Coarse offset estimation across first, middle, last candidate windows
    probe_indices = sorted(set([0, len(starts) // 2, len(starts) - 1]))
    coarse_candidates: list[tuple[float, float]] = []
    for idx in probe_indices:
        off, r = xcorr_window(
            cam=cam,
            mic=mic,
            sr=sr,
            t_mic_start=starts[idx],
            win_s=eff_win,
            center_offset_s=0.0,
            search_radius_s=max_lag_s,
        )
        coarse_candidates.append((off, r))

    coarse_offset, _ = max(coarse_candidates, key=lambda pair: pair[1])

    # Step 2: Fine search across all N windows around coarse_offset +/- 4.0s
    fine_radius = min(4.0, max_lag_s)
    windows: list[dict[str, Any]] = []
    for t_s in starts:
        off, r = xcorr_window(
            cam=cam,
            mic=mic,
            sr=sr,
            t_mic_start=t_s,
            win_s=eff_win,
            center_offset_s=coarse_offset,
            search_radius_s=fine_radius,
        )
        windows.append(
            {
                "t_s": round(float(t_s), 3),
                "offset_s": round(float(off), 6),
                "r": round(float(r), 4),
                "valid": bool(r >= CORR_WARN_THRESHOLD),
            }
        )

    offset_s, slope_ppm, drift_ms_per_hour, residual_std_ms = fit_offset_and_drift(windows)
    rs_all = [w["r"] for w in windows]
    mean_r = float(np.mean(rs_all)) if rs_all else 0.0
    min_r = float(np.min(rs_all)) if rs_all else 0.0
    max_r = float(np.max(rs_all)) if rs_all else 0.0

    warnings: list[str] = []
    low_corr = [w for w in windows if w["r"] < CORR_WARN_THRESHOLD]
    if low_corr:
        warnings.append(
            f"Low correlation (r < {CORR_WARN_THRESHOLD:.2f}) in {len(low_corr)}/{len(windows)} "
            f"windows (min_r={min_r:.3f}, mean_r={mean_r:.3f}). Check silence, music, or mic bleed."
        )
    if max_r < CORR_WARN_THRESHOLD:
        warnings.append(
            f"No window reached correlation >= {CORR_WARN_THRESHOLD:.2f}; sync may be unreliable. "
            f"Try increasing --max-lag (currently {max_lag_s}s)."
        )
    if abs(drift_ms_per_hour) > DRIFT_WARN_MS_PER_HOUR:
        warnings.append(
            f"High clock drift detected: {drift_ms_per_hour:+.2f} ms/hour "
            f"(threshold: +/-{DRIFT_WARN_MS_PER_HOUR:.0f} ms/hour). "
            f"Consider enabling per-segment drift compensation or resampling."
        )

    return {
        "formula": "cam_t = mic_t + offset_s + (slope_ppm * 1e-6) * mic_t",
        "cam_file": os.path.basename(cam_path),
        "mic_file": os.path.basename(mic_path),
        "cam_duration_s": round(cam_dur, 3),
        "mic_duration_s": round(mic_dur, 3),
        "sample_rate": sr,
        "window_sec": round(eff_win, 3),
        "offset_s": round(offset_s, 6),
        "intercept_s": round(-offset_s, 6),  # mic_t - cam_t at t=0
        "slope_ppm": round(slope_ppm, 4),
        "drift_ms_per_hour": round(drift_ms_per_hour, 3),
        "residual_std_ms": round(residual_std_ms, 3),
        "mean_r": round(mean_r, 4),
        "min_r": round(min_r, 4),
        "max_r": round(max_r, 4),
        "windows": windows,
        "warnings": warnings,
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="6-window FFT cross-correlation A/V sync & clock-drift analyzer (camera <-> mic)."
    )
    ap.add_argument("--cam", required=True, help="Camera video/audio file (reference video track)")
    ap.add_argument("--mic", required=True, help="External studio microphone WAV/audio file")
    ap.add_argument("-o", "--out", default="sync.json", help="Output JSON path (default: sync.json)")
    ap.add_argument("--windows", type=int, default=6, help="Number of analysis windows (default: 6)")
    ap.add_argument("--window-sec", type=float, default=30.0, help="Window duration in seconds (default: 30)")
    ap.add_argument("--max-lag", type=float, default=60.0, help="Max coarse lag search +/- seconds (default: 60)")
    ap.add_argument("--sr", type=int, default=DEFAULT_SR, help=f"Analysis sample rate Hz (default: {DEFAULT_SR})")
    args = ap.parse_args()

    result = analyze_sync(
        cam_path=args.cam,
        mic_path=args.mic,
        n_windows=args.windows,
        window_sec=args.window_sec,
        max_lag_s=args.max_lag,
        sr=args.sr,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"A/V Sync Result -> {out_path}")
    print(f"  cam_t = mic_t + ({result['offset_s']:+.6f} s)")
    print(f"  Clock drift : {result['drift_ms_per_hour']:+.2f} ms/hour ({result['slope_ppm']:+.3f} ppm)")
    print(f"  Residual std: {result['residual_std_ms']:.2f} ms")
    print(f"  Correlation : mean={result['mean_r']:.3f}, min={result['min_r']:.3f}, max={result['max_r']:.3f}")
    print("  Windows:")
    for w in result["windows"]:
        flag = "OK" if w["valid"] else "LOW-R"
        print(f"    t={w['t_s']:7.1f}s | offset={w['offset_s']:+.5f}s | r={w['r']:.3f} [{flag}]")
    if result["warnings"]:
        print("WARNINGS:", file=sys.stderr)
        for msg in result["warnings"]:
            print(f"  - {msg}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
