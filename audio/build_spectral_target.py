#!/usr/bin/env python3
"""Build a class-balanced 1/3-octave vocal spectral target (.npz) from a studio reference WAV.

Computes the exact Silero-VAD-gated vowel vs. consonant/sibilant long-term average
spectra (``freqs``, ``dv_r``, ``dc_r``, ``norm_r``, ``n_fft``, ``sr``) expected by
``audio/w3_surgical_master.py`` (Stage 4 minimum-phase spectral matcher).

Recording tips for best results:
  - Use 60-300 seconds of clean, dry, close-miked speech from your desired target
    microphone (e.g., Shure SM7B, Electro-Voice RE20, or Neumann U87 in a treated room).
  - Avoid background music, heavy room reverb, or clipping.

Usage:
    python audio/build_spectral_target.py reference_studio_48k.wav assets/my_mic_target_48k.npz
"""

from __future__ import annotations

import argparse
import importlib.resources
import math
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.ndimage import maximum_filter1d
from scipy.signal import resample_poly

SR = 48000
SILERO_SR = 16000
SILERO_STEP = 512


class _SileroVAD:
    """Self-contained Silero VAD v5 helper (ONNX Runtime preferred, PyTorch fallback)."""

    def __init__(self, onnx_path: Optional[Path] = None, threads: int = 1) -> None:
        self._sess = None
        self._torch_model = None
        resolved = self._find_onnx(onnx_path)
        if resolved is not None:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.inter_op_num_threads = threads
            opts.intra_op_num_threads = threads
            self._sess = ort.InferenceSession(
                str(resolved),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            return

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
        except Exception as exc:
            raise SystemExit(
                "ERROR: Could not load Silero VAD.\n"
                "Install with `pip install silero-vad onnxruntime`, pass `--silero-onnx`,\n"
                "or pass `--no-vad` to use energy-only frame gating.\n"
                f"Underlying error: {exc}"
            ) from exc

    @staticmethod
    def _find_onnx(explicit_path: Optional[Path]) -> Optional[Path]:
        candidates = []
        if explicit_path is not None:
            candidates.append(explicit_path.expanduser())
        env_path = os.environ.get("SILERO_VAD_ONNX")
        if env_path:
            candidates.append(Path(env_path).expanduser())
        try:
            pkg_file = importlib.resources.files("silero_vad.data").joinpath("silero_vad.onnx")
            pkg_path = Path(str(pkg_file))
            if pkg_path.is_file():
                candidates.append(pkg_path)
        except Exception:
            pass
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

    def speech_mask_48k(self, x48: np.ndarray, threshold: float = 0.25) -> np.ndarray:
        """Return boolean speech mask aligned to 48 kHz samples."""
        x16 = resample_poly(x48, SILERO_SR, SR).astype(np.float32)
        if len(x16) == 0:
            return np.zeros(0, dtype=bool)

        probs = []
        if self._sess is not None:
            st = np.zeros((2, 1, 128), dtype=np.float32)
            ctx = np.zeros((1, 64), dtype=np.float32)
            sr_arr = np.array(SILERO_SR, dtype=np.int64)
            for pos in range(0, len(x16), SILERO_STEP):
                fr = x16[pos : pos + SILERO_STEP]
                if len(fr) < SILERO_STEP:
                    fr = np.pad(fr, (0, SILERO_STEP - len(fr)))
                inp = np.concatenate([ctx, fr[None]], axis=1)
                o, st = self._sess.run(None, {"input": inp, "state": st, "sr": sr_arr})
                probs.append(float(o[0, 0]))
                ctx = inp[:, -64:]
        else:
            import torch

            assert self._torch_model is not None
            self._torch_model.reset_states()
            with torch.no_grad():
                for pos in range(0, len(x16), SILERO_STEP):
                    fr = x16[pos : pos + SILERO_STEP]
                    if len(fr) < SILERO_STEP:
                        fr = np.pad(fr, (0, SILERO_STEP - len(fr)))
                    p = float(self._torch_model(torch.from_numpy(fr), SILERO_SR).item())
                    probs.append(p)

        act = maximum_filter1d((np.asarray(probs) > threshold).astype(np.float32), size=5) > 0.5
        up = np.repeat(act, int(0.032 * SR))[: len(x48)]
        if len(up) < len(x48):
            up = np.pad(up, (0, len(x48) - len(up)), mode="edge")
        return up.astype(bool)


def load_reference_48k(path: Path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if len(x) == 0:
        raise SystemExit(f"ERROR: Reference audio is empty: {path}")
    if sr != SR:
        print(f"[Target] Resampling reference from {sr} Hz to {SR} Hz...", flush=True)
        g = math.gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def build_spectral_target(
    in_wav: Path,
    out_npz: Path,
    n_fft: int = 16384,
    hop: int = 2048,
    max_frames: int = 2000,
    use_vad: bool = True,
    vad_threshold: float = 0.25,
    silero_onnx: Optional[Path] = None,
) -> None:
    sig = load_reference_48k(in_wav)
    if len(sig) < n_fft:
        raise SystemExit(
            f"ERROR: Reference audio ({len(sig)} samples) is shorter than n_fft ({n_fft})."
        )

    # Pre-level to -19.0 LUFS to match Stage 0 of w3_surgical_master.py
    meter = pyln.Meter(SR)
    lufs = float(meter.integrated_loudness(sig))
    if not math.isfinite(lufs):
        raise SystemExit("ERROR: Reference audio appears silent (integrated loudness is -inf).")
    sig = (sig * (10.0 ** ((-19.0 - lufs) / 20.0))).astype(np.float32)
    print(
        f"[Target] Loaded {in_wav.name} ({len(sig) / SR:.1f}s, orig={lufs:.1f} LUFS -> -19.0 LUFS)",
        flush=True,
    )

    if use_vad:
        print("[Target] Running Silero VAD to isolate clean speech regions...", flush=True)
        vad = _SileroVAD(onnx_path=silero_onnx)
        speech_mask = vad.speech_mask_48k(sig, threshold=vad_threshold)
        speech_ratio = float(np.mean(speech_mask))
        print(f"[Target] Speech activity ratio: {speech_ratio * 100.0:.1f}%", flush=True)
    else:
        speech_mask = np.ones(len(sig), dtype=bool)
        speech_ratio = 1.0

    freqs = np.fft.rfftfreq(n_fft, 1.0 / SR).astype(np.float64)
    win = np.hanning(n_fft)
    m_v = (freqs >= 250.0) & (freqs <= 2500.0)
    m_c = (freqs >= 3500.0) & (freqs <= 12000.0)

    starts = list(range(0, len(sig) - n_fft + 1, hop))
    stride = max(1, len(starts) // max_frames) if max_frames > 0 else 1

    v_sp, c_sp = [], []
    for i in starts[::stride]:
        if use_vad and float(np.mean(speech_mask[i : i + n_fft])) < 0.5:
            continue
        frame = sig[i : i + n_fft] * win
        sp = np.abs(np.fft.rfft(frame)) ** 2
        ev = 10.0 * math.log10(float(np.mean(sp[m_v])) + 1e-12)
        ec = 10.0 * math.log10(float(np.mean(sp[m_c])) + 1e-12)
        if ev > -10.0 and (ev - ec) > 12.0:
            v_sp.append(sp)
        if ec > -22.0 and (ec - ev) > -8.0:
            c_sp.append(sp)

    if len(v_sp) < 5:
        raise SystemExit(
            f"ERROR: Too few voiced vowel frames detected ({len(v_sp)}). "
            "Provide a longer or cleaner speech reference recording."
        )
    if len(c_sp) < 3:
        print(
            f"[Target] WARNING: Only {len(c_sp)} consonant/sibilant frame(s) detected; "
            "using vowel spectrum fallback for consonant class if empty.",
            file=sys.stderr,
            flush=True,
        )

    dv_r = (10.0 * np.log10(np.mean(v_sp, axis=0) + 1e-12)).astype(np.float32)
    dc_r = (
        (10.0 * np.log10(np.mean(c_sp, axis=0) + 1e-12)).astype(np.float32)
        if c_sp
        else dv_r.copy()
    )
    norm_r = np.array([float(np.mean(dv_r[m_v]))], dtype=np.float32)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_npz),
        freqs=freqs,
        dv_r=dv_r,
        dc_r=dc_r,
        norm_r=norm_r,
        n_fft=np.array([n_fft], dtype=np.int64),
        sr=np.array([SR], dtype=np.int64),
    )

    def _band_rel(spec: np.ndarray, lo: float, hi: float) -> float:
        m = (freqs >= lo) & (freqs <= hi)
        return float(np.mean(spec[m]) - norm_r[0])

    print(
        f"[Target] Built {out_npz} | vowel_frames={len(v_sp)} consonant_frames={len(c_sp)} "
        f"| norm_r={norm_r[0]:.2f} dB",
        flush=True,
    )
    print(
        "[Target] Relative vowel tilt (vs 250-2500 Hz): "
        f"chest(80-180)={_band_rel(dv_r, 80, 180):+.1f} dB, "
        f"lowmid(200-500)={_band_rel(dv_r, 200, 500):+.1f} dB, "
        f"pres(2.5-5k)={_band_rel(dc_r, 2500, 5000):+.1f} dB, "
        f"sib(5-10k)={_band_rel(dc_r, 5000, 10000):+.1f} dB, "
        f"air(10-15k)={_band_rel(dc_r, 10000, 15000):+.1f} dB",
        flush=True,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Compute a class-balanced 1/3-octave .npz vocal spectral target from a studio reference WAV."
    )
    ap.add_argument("ref_wav", help="Clean reference studio microphone recording (48 kHz recommended)")
    ap.add_argument("out_npz", help="Output .npz spectral target path")
    ap.add_argument("--n-fft", type=int, default=16384, help="FFT size (default: 16384)")
    ap.add_argument("--hop", type=int, default=2048, help="Analysis hop in samples (default: 2048)")
    ap.add_argument(
        "--max-frames",
        type=int,
        default=2000,
        help="Max evenly strided frames to analyze (default: 2000; 0 = all frames)",
    )
    ap.add_argument(
        "--no-vad",
        action="store_true",
        help="Disable Silero VAD frame gating (use energy/spectral heuristics only)",
    )
    ap.add_argument(
        "--vad-threshold",
        type=float,
        default=0.25,
        help="Silero VAD speech probability threshold (default: 0.25)",
    )
    ap.add_argument(
        "--silero-onnx",
        type=Path,
        default=None,
        help="Optional explicit path to silero_vad.onnx (or env SILERO_VAD_ONNX)",
    )
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    build_spectral_target(
        in_wav=Path(args.ref_wav).expanduser().resolve(),
        out_npz=Path(args.out_npz).expanduser().resolve(),
        n_fft=args.n_fft,
        hop=args.hop,
        max_frames=args.max_frames,
        use_vad=not args.no_vad,
        vad_threshold=args.vad_threshold,
        silero_onnx=args.silero_onnx,
    )


if __name__ == "__main__":
    main()
