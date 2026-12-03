#!/usr/bin/env python3
"""48 kHz NVIDIA NemotronLabs RE-USE runner with a fused Triton selective scan.

This script runs ``nvidia/NVIDIA-NemotronLabs-RE-USE`` (SEMamba) in overlapping
chunks with exact sample-length preservation (0 ms drift via raised-cosine
overlap-add).

On CUDA GPUs with Triton installed (including Windows via ``triton-windows`` and
Linux), it injects a custom fused ``@triton.jit`` ``_selective_scan_fwd_kernel``
into ``mamba_ssm`` so the model runs at full GPU speed without compiling the
``selective_scan_cuda`` C++ extension. If Triton is unavailable, it gracefully
falls back to a compiled ``selective_scan_cuda`` extension (when present on CUDA)
or PyTorch's reference ``selective_scan_ref``.

Usage:
    python audio/nemotron_reuse_triton.py input_48k.wav output_reuse.wav \\
        --repo-dir /path/to/NVIDIA-NemotronLabs-RE-USE

Environment variables:
    NEMOTRON_REUSE_REPO   Path to cloned NVIDIA-NemotronLabs-RE-USE repository.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import types
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


DEFAULT_MODEL_ID = "nvidia/NVIDIA-NemotronLabs-RE-USE"
DEFAULT_CONFIG_REL = os.path.join(
    "recipes",
    "USEMamba_30x1_lr_00002_norm_05_vq_065_nfft_320_hop_40_NRIR_012_pha_0005_com_04_early_001.yaml",
)


if _HAS_TRITON:

    @triton.jit
    def _selective_scan_fwd_kernel(
        u_ptr,
        dt_ptr,
        A_ptr,
        B_ptr,
        C_ptr,
        D_ptr,
        z_ptr,
        dt_bias_ptr,
        out_ptr,
        B_dim,
        D_dim,
        L_dim,
        stride_ub,
        stride_ud,
        stride_ul,
        stride_tb,
        stride_td,
        stride_tl,
        stride_ad,
        stride_an,
        stride_bb,
        stride_bg,
        stride_bn,
        stride_bl,
        stride_cb,
        stride_cg,
        stride_cn,
        stride_cl,
        stride_zb,
        stride_zd,
        stride_zl,
        stride_ob,
        stride_od,
        stride_ol,
        G_dim: tl.constexpr,
        N_dim: tl.constexpr,
        HAS_D: tl.constexpr,
        HAS_Z: tl.constexpr,
        HAS_DT_BIAS: tl.constexpr,
        DELTA_SOFTPLUS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid // D_dim
        d = pid % D_dim
        g = d // (D_dim // G_dim)

        n_off = tl.arange(0, N_dim)
        a_val = tl.load(A_ptr + d * stride_ad + n_off * stride_an).to(tl.float32)
        h = tl.zeros([N_dim], dtype=tl.float32)
        d_val = tl.load(D_ptr + d).to(tl.float32) if HAS_D else 0.0
        dt_b = tl.load(dt_bias_ptr + d).to(tl.float32) if HAS_DT_BIAS else 0.0

        u_base = u_ptr + b * stride_ub + d * stride_ud
        dt_base = dt_ptr + b * stride_tb + d * stride_td
        B_base = B_ptr + b * stride_bb + g * stride_bg + n_off * stride_bn
        C_base = C_ptr + b * stride_cb + g * stride_cg + n_off * stride_cn
        z_base = z_ptr + b * stride_zb + d * stride_zd
        o_base = out_ptr + b * stride_ob + d * stride_od

        for l in range(0, L_dim):
            u_val = tl.load(u_base + l * stride_ul).to(tl.float32)
            dt_val = tl.load(dt_base + l * stride_tl).to(tl.float32) + dt_b
            if DELTA_SOFTPLUS:
                dt_val = tl.where(dt_val > 20.0, dt_val, tl.log(1.0 + tl.exp(dt_val)))
            b_val = tl.load(B_base + l * stride_bl).to(tl.float32)
            c_val = tl.load(C_base + l * stride_cl).to(tl.float32)

            dA = tl.exp(dt_val * a_val)
            dBu = dt_val * b_val * u_val
            h = dA * h + dBu
            y = tl.sum(h * c_val, axis=0)
            if HAS_D:
                y = y + d_val * u_val
            if HAS_Z:
                zv = tl.load(z_base + l * stride_zl).to(tl.float32)
                y = y * (zv * tl.sigmoid(zv))
            tl.store(o_base + l * stride_ol, y)


def triton_selective_scan_fn(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    delta_bias: Optional[torch.Tensor] = None,
    delta_softplus: bool = False,
    return_last_state: bool = False,
) -> torch.Tensor:
    """Drop-in fused Triton implementation of ``mamba_ssm`` forward selective scan."""
    if return_last_state:
        raise NotImplementedError(
            "triton_selective_scan_fn does not implement return_last_state=True"
        )
    dtype_in = u.dtype
    u_c = u.contiguous()
    dt_c = delta.contiguous()
    A_c = A.contiguous()
    B_dim, D_dim, L_dim = u_c.shape
    N_dim = A_c.shape[1]

    B_c = B.unsqueeze(1).contiguous() if B.dim() == 3 else B.contiguous()
    C_c = C.unsqueeze(1).contiguous() if C.dim() == 3 else C.contiguous()
    G_dim = B_c.shape[1]

    z_c = z.contiguous() if z is not None else u_c
    D_c = D.contiguous() if D is not None else A_c
    dtb_c = delta_bias.contiguous() if delta_bias is not None else A_c
    out = torch.empty((B_dim, D_dim, L_dim), device=u.device, dtype=torch.float32)

    grid = (B_dim * D_dim,)
    _selective_scan_fwd_kernel[grid](
        u_c,
        dt_c,
        A_c,
        B_c,
        C_c,
        D_c,
        z_c,
        dtb_c,
        out,
        B_dim,
        D_dim,
        L_dim,
        u_c.stride(0),
        u_c.stride(1),
        u_c.stride(2),
        dt_c.stride(0),
        dt_c.stride(1),
        dt_c.stride(2),
        A_c.stride(0),
        A_c.stride(1),
        B_c.stride(0),
        B_c.stride(1),
        B_c.stride(2),
        B_c.stride(3),
        C_c.stride(0),
        C_c.stride(1),
        C_c.stride(2),
        C_c.stride(3),
        z_c.stride(0),
        z_c.stride(1),
        z_c.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        G_dim=G_dim,
        N_dim=N_dim,
        HAS_D=(D is not None),
        HAS_Z=(z is not None),
        HAS_DT_BIAS=(delta_bias is not None),
        DELTA_SOFTPLUS=bool(delta_softplus),
        num_warps=1,
    )
    return out.to(dtype_in)


def configure_mamba_scan_backend(device: str) -> str:
    """Select and wire the fastest available selective_scan backend into mamba_ssm.

    Priority:
      1. Custom fused Triton kernel (when running on CUDA and Triton is installed).
      2. Native compiled ``selective_scan_cuda`` extension (when running on CUDA).
      3. Pure PyTorch ``selective_scan_ref`` fallback (works on CPU/CUDA, slower).
    """
    use_cuda = device.startswith("cuda")

    if use_cuda and _HAS_TRITON:
        if "selective_scan_cuda" not in sys.modules:
            sys.modules["selective_scan_cuda"] = types.ModuleType("selective_scan_cuda")
        import mamba_ssm.modules.mamba_simple as _ms
        import mamba_ssm.ops.selective_scan_interface as _ssi

        _ssi.selective_scan_fn = triton_selective_scan_fn
        _ms.selective_scan_fn = triton_selective_scan_fn
        _ms.mamba_inner_fn = None
        _ms.causal_conv1d_fn = None
        return "triton-cuda"

    if use_cuda:
        try:
            import selective_scan_cuda  # noqa: F401
            import mamba_ssm.ops.selective_scan_interface as _ssi  # noqa: F401

            print(
                "[RE-USE] Triton not installed; using compiled selective_scan_cuda extension.",
                file=sys.stderr,
                flush=True,
            )
            return "selective_scan_cuda"
        except ImportError:
            print(
                "[RE-USE] WARNING: Neither Triton nor compiled selective_scan_cuda was found.\n"
                "         Falling back to PyTorch reference scan (significantly slower).\n"
                "         Consider using a smaller --chunk-s (e.g. 4.0-6.0) or installing Triton.",
                file=sys.stderr,
                flush=True,
            )
    else:
        print(
            "[RE-USE] Running on CPU with PyTorch reference scan (slow for long audio).\n"
            "         Consider using a smaller --chunk-s (e.g. 4.0-6.0) or a CUDA GPU.",
            file=sys.stderr,
            flush=True,
        )

    if "selective_scan_cuda" not in sys.modules:
        sys.modules["selective_scan_cuda"] = types.ModuleType("selective_scan_cuda")
    import mamba_ssm.modules.mamba_simple as _ms
    import mamba_ssm.ops.selective_scan_interface as _ssi

    _ssi.selective_scan_fn = _ssi.selective_scan_ref
    _ms.selective_scan_fn = _ssi.selective_scan_ref
    _ms.mamba_inner_fn = None
    _ms.causal_conv1d_fn = None
    return "pytorch-ref"


def make_even(v: float) -> int:
    iv = int(round(v))
    return iv if iv % 2 == 0 else iv + 1


def raised_cosine_weights(
    orig_len: int,
    ov_n: int,
    fade_in: bool,
    fade_out: bool,
) -> np.ndarray:
    """Build C1-smooth raised-cosine overlap-add weights with unity sum in overlaps."""
    w = np.ones(orig_len, dtype=np.float64)
    if fade_in and ov_n > 0:
        f = min(ov_n, orig_len)
        w[:f] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, f, dtype=np.float64)))
    if fade_out and ov_n > 0:
        f = min(ov_n, orig_len)
        w[-f:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, f, dtype=np.float64)))
    return w


def resolve_repo_dir(cli_repo_dir: Optional[str]) -> Path:
    raw = cli_repo_dir or os.environ.get("NEMOTRON_REUSE_REPO")
    if not raw:
        raise SystemExit(
            "ERROR: NVIDIA-NemotronLabs-RE-USE repository directory is not specified.\n"
            "Pass --repo-dir /path/to/NVIDIA-NemotronLabs-RE-USE or set NEMOTRON_REUSE_REPO.\n"
            "To download it:\n"
            "  git clone https://huggingface.co/spaces/nvidia/NVIDIA-NemotronLabs-RE-USE"
        )
    repo_path = Path(raw).expanduser().resolve()
    if not repo_path.is_dir() or not (repo_path / "models").is_dir():
        raise SystemExit(
            f"ERROR: Repository directory not found or invalid: {repo_path}\n"
            "Expected a clone containing models/, utils/, and recipes/.\n"
            "To download it:\n"
            "  git clone https://huggingface.co/spaces/nvidia/NVIDIA-NemotronLabs-RE-USE"
        )
    return repo_path


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Run 48 kHz NVIDIA NemotronLabs RE-USE speech dereverberation/denoising."
    )
    ap.add_argument("in_wav", help="Input WAV/FLAC audio file (48 kHz recommended)")
    ap.add_argument("out_wav", help="Output 24-bit PCM WAV path")
    ap.add_argument(
        "--repo-dir",
        default=None,
        help="Path to cloned NVIDIA-NemotronLabs-RE-USE repo (or env NEMOTRON_REUSE_REPO)",
    )
    ap.add_argument(
        "--config",
        default=None,
        help="Optional explicit YAML recipe path (defaults to repo's canonical USEMamba recipe)",
    )
    ap.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help=f"Hugging Face model ID or local checkpoint directory (default: {DEFAULT_MODEL_ID})",
    )
    ap.add_argument(
        "--chunk-s",
        type=float,
        default=12.0,
        help="Chunk duration in seconds (default: 12.0)",
    )
    ap.add_argument(
        "--overlap-s",
        type=float,
        default=1.5,
        help="Overlap duration in seconds for raised-cosine OLA (default: 1.5)",
    )
    ap.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu"],
        help="Inference device: cuda or cpu (default: cuda)",
    )
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()

    if args.chunk_s <= 0.0:
        raise SystemExit("ERROR: --chunk-s must be > 0.")
    if args.overlap_s < 0.0 or args.overlap_s >= args.chunk_s:
        raise SystemExit("ERROR: --overlap-s must satisfy 0 <= overlap_s < chunk_s.")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "ERROR: --device cuda requested, but torch.cuda.is_available() is False.\n"
            "Install a CUDA-enabled PyTorch build or pass --device cpu."
        )

    repo_dir = resolve_repo_dir(args.repo_dir)
    cfg_path = Path(args.config).expanduser().resolve() if args.config else (repo_dir / DEFAULT_CONFIG_REL)
    if not cfg_path.is_file():
        raise SystemExit(f"ERROR: Model recipe YAML not found: {cfg_path}")

    backend = configure_mamba_scan_backend(args.device)

    sys.path.insert(0, str(repo_dir))
    from models.generator_SEMamba_time_d4 import SEMamba  # type: ignore[import-not-found]
    from models.stfts import mag_phase_istft, mag_phase_stft  # type: ignore[import-not-found]
    from utils.util import load_config, pad_or_trim_to_match  # type: ignore[import-not-found]

    cfg = load_config(str(cfg_path))
    n_fft = cfg["stft_cfg"]["n_fft"]
    hop_size = cfg["stft_cfg"]["hop_size"]
    win_size = cfg["stft_cfg"]["win_size"]
    compress_factor = cfg["model_cfg"]["compress_factor"]
    base_sr = cfg["stft_cfg"]["sampling_rate"]
    relu = nn.ReLU()

    t0 = time.time()
    model = SEMamba.from_pretrained(args.model_id, cfg=cfg).to(args.device)
    model.eval()
    for module in model.modules():
        if hasattr(module, "use_fast_path"):
            module.use_fast_path = False
    print(
        f"[RE-USE] Loaded {args.model_id} (backend={backend}, device={args.device}) "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )

    x, sr = sf.read(args.in_wav, always_2d=True, dtype="float32")
    if x.shape[0] == 0:
        raise SystemExit(f"ERROR: Input audio is empty: {args.in_wav}")
    if sr != 48000:
        print(
            f"[RE-USE] Note: input sample rate is {sr} Hz (STFT scales automatically from {base_sr} Hz).",
            flush=True,
        )

    mono = x.mean(axis=1).astype(np.float32)
    total_samples = len(mono)

    n_fft_s = make_even(n_fft * sr / base_sr)
    hop_s = make_even(hop_size * sr / base_sr)
    win_s = make_even(win_size * sr / base_sr)

    chunk_n = max(1, int(round(args.chunk_s * sr)))
    ov_n = max(0, int(round(args.overlap_s * sr)))
    step_n = max(1, chunk_n - ov_n)
    min_seg_n = max(win_s, int(round(0.5 * sr)))

    out = np.zeros(total_samples, dtype=np.float64)
    wsum = np.zeros(total_samples, dtype=np.float64)

    pos = 0
    idx = 0
    total_chunks = 1 if total_samples <= chunk_n else int(np.ceil((total_samples - ov_n) / step_n))
    nonfinite_chunks = 0
    t_start = time.time()

    with torch.no_grad():
        while pos < total_samples:
            end = min(total_samples, pos + chunk_n)
            seg = mono[pos:end]
            orig_len = len(seg)
            if orig_len < min_seg_n:
                seg = np.pad(seg, (0, min_seg_n - orig_len), mode="constant")

            wav_t = torch.from_numpy(seg)[None, :].to(args.device)
            noisy_mag, noisy_pha, _ = mag_phase_stft(
                wav_t,
                n_fft=n_fft_s,
                hop_size=hop_s,
                win_size=win_s,
                compress_factor=compress_factor,
                center=True,
                addeps=False,
            )
            amp_g, pha_g, _ = model(noisy_mag, noisy_pha)
            mag = torch.expm1(relu(amp_g))
            zero_portion = torch.sum(mag == 0, dim=1) / mag.shape[1]
            amp_g[:, :, (zero_portion > 0.5)[0]] = 0
            audio_g = mag_phase_istft(amp_g, pha_g, n_fft_s, hop_s, win_s, compress_factor)
            audio_g = pad_or_trim_to_match(wav_t.detach(), audio_g, pad_value=1e-8)

            y = audio_g[0, :orig_len].detach().cpu().numpy().astype(np.float64)
            if not np.all(np.isfinite(y)):
                nonfinite_chunks += 1
                y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

            w = raised_cosine_weights(
                orig_len=orig_len,
                ov_n=ov_n,
                fade_in=(pos > 0),
                fade_out=(end < total_samples),
            )
            out[pos:end] += y * w
            wsum[pos:end] += w

            idx += 1
            if idx == 1 or idx % 10 == 0 or end == total_samples:
                elapsed = time.time() - t_start
                remaining = max(0, total_chunks - idx)
                eta = (elapsed / idx) * remaining
                print(
                    f"  [{idx}/{total_chunks}] {end / sr:.1f}/{total_samples / sr:.1f}s "
                    f"| elapsed={elapsed:.1f}s | ETA={eta:.1f}s",
                    flush=True,
                )

            if end == total_samples:
                break
            pos += step_n

    out /= np.maximum(wsum, 1e-8)
    if not np.all(np.isfinite(out)):
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        nonfinite_chunks += 1

    if nonfinite_chunks > 0:
        print(
            f"[RE-USE] WARNING: sanitized non-finite values in {nonfinite_chunks} chunk(s).",
            file=sys.stderr,
            flush=True,
        )

    assert len(out) == total_samples, "Sample length drift detected"
    out_path = Path(args.out_wav).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), out.astype(np.float32), sr, subtype="PCM_24")
    print(
        f"[RE-USE] DONE -> {out_path} ({total_samples} samples, {total_samples / sr:.2f}s "
        f"in {time.time() - t_start:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
