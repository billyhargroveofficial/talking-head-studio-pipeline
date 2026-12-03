#!/usr/bin/env python3
"""Reusable Before/After color & audio showreel breakdown generator.

Generates broadcast-clean comparison deliverables from a single talking-head take:
  1. 01_color_breakdown.mp4      : 4 progressive 10-bit Log -> Cinema Final stages
                                   followed by a smoothstep live red-line wipe.
  2. 01_color_4stages_grid.jpg   : 2x2 same-frame comparison across all 4 stages.
  3. 02_audio_breakdown.mp4      : Live 5-second A/B switches across voice stages
                                   with exact active-RMS loudness matching (no
                                   volume trickery) and 25 ms cosine crossfades.

Auto-selects a Unicode/Cyrillic-verified system font (or accepts --font-bold /
--font-reg) so non-ASCII HUD badges never render as missing-glyph boxes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont


SR_AUDIO = 48000
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LUT = REPO_ROOT / "luts" / "02F_AliveSkin_Cinema.cube"

BOLD_FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/System/Library/Fonts/SFNS.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
]

REG_FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
    "/System/Library/Fonts/SFNS.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
]


def escape_ffmpeg_path(path: str) -> str:
    """Escape filesystem path for single-quoted ffmpeg filtergraph arguments."""
    return path.replace("\\", "\\\\").replace("'", "\\'").replace(":", "\\:")


def font_covers_text(font_path: str, sample_chars: str) -> bool:
    """Verify via Pillow glyph bitmap comparison that a font renders all required characters."""
    if not os.path.isfile(font_path):
        return False
    try:
        font = ImageFont.truetype(font_path, 32)
    except Exception:
        return False

    def render_glyph(ch: str) -> bytes:
        im = Image.new("L", (44, 44), 0)
        ImageDraw.Draw(im).text((4, 4), ch, font=font, fill=255)
        return im.tobytes()

    notdef = render_glyph("\uffff")
    # Distinct test characters that must not collapse to identical tofu boxes
    probes = [ch for ch in sample_chars if not ch.isspace()]
    rendered: dict[str, bytes] = {}
    for ch in probes:
        bmp = render_glyph(ch)
        if bmp == notdef:
            return False
        rendered[ch] = bmp

    # Ensure distinct letters actually produce distinct bitmaps (catches silent fallback boxes)
    if len(set(rendered.values())) < max(1, int(len(rendered) * 0.8)):
        return False
    return True


def resolve_font(explicit: str | None, candidates: Sequence[str], sample_chars: str, label: str) -> str:
    """Pick first font path that exists and has verified glyph coverage."""
    if explicit:
        if not os.path.isfile(explicit):
            raise FileNotFoundError(f"Specified {label} font not found: {explicit}")
        if not font_covers_text(explicit, sample_chars):
            print(
                f"WARNING: Specified {label} font '{explicit}' may miss glyphs for some characters.",
                file=sys.stderr,
            )
        return explicit

    for cand in candidates:
        if font_covers_text(cand, sample_chars):
            return cand

    # Fallback to any existing candidate if none passed strict Unicode check
    for cand in candidates:
        if os.path.isfile(cand):
            print(f"WARNING: Using fallback {label} font '{cand}' (partial glyph coverage).", file=sys.stderr)
            return cand

    raise RuntimeError(
        f"No suitable TrueType {label} font found on this system. "
        "Please pass --font-bold and --font-reg explicitly (e.g. DejaVuSans-Bold.ttf)."
    )


def detect_h264_encoder(requested: str) -> str:
    """Resolve portable H.264 encoder for 1080p showreel output."""
    if requested != "auto":
        return requested
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        check=False,
    )
    out = proc.stdout or ""
    if sys.platform == "darwin" and "h264_videotoolbox" in out:
        return "videotoolbox"
    if "h264_nvenc" in out:
        return "nvenc"
    return "x264"


def h264_args(encoder: str, bitrate: str = "20M") -> list[str]:
    if encoder == "videotoolbox":
        return ["-c:v", "h264_videotoolbox", "-b:v", bitrate, "-pix_fmt", "yuv420p"]
    if encoder == "nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "18", "-b:v", bitrate, "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p"]


def probe_fps(video_path: str) -> float:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=r_frame_rate",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            video_path,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    txt = (proc.stdout or "").strip()
    if "/" in txt:
        n, d = txt.split("/", 1)
        if float(d) > 0:
            return float(n) / float(d)
    elif txt:
        return float(txt)
    return 25.0


def make_badge_png(
    path: str,
    step_tag: str,
    title: str,
    subtitle: str,
    font_bold_path: str,
    font_reg_path: str,
    active_steps: tuple[list[str], int] | None = None,
    width: int = 1920,
    height: int = 1080,
) -> None:
    """Render crisp translucent studio HUD badge PNG (top-left card + bottom step bar)."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    f_step = ImageFont.truetype(font_bold_path, 28)
    f_title = ImageFont.truetype(font_bold_path, 42)
    f_sub = ImageFont.truetype(font_reg_path, 26)
    f_pill = ImageFont.truetype(font_bold_path, 24)

    x0, y0 = 54, 48
    t_box = draw.textbbox((0, 0), title, font=f_title)
    s_box = draw.textbbox((0, 0), subtitle, font=f_sub)
    bw = max(t_box[2] - t_box[0], s_box[2] - s_box[0]) + 84
    bw = max(bw, 580)
    bw = min(bw, width - 108)
    bh = 138

    draw.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], radius=16, fill=(20, 18, 17, 222))
    draw.rounded_rectangle([x0, y0, x0 + 10, y0 + bh], radius=5, fill=(255, 85, 70, 255))

    draw.text((x0 + 34, y0 + 18), step_tag, font=f_step, fill=(255, 85, 70, 255))
    draw.text((x0 + 34, y0 + 52), title, font=f_title, fill=(245, 236, 233, 255))
    draw.text((x0 + 34, y0 + 102), subtitle, font=f_sub, fill=(205, 196, 192, 235))

    if active_steps:
        labels, active_idx = active_steps
        bar_w = width - 108
        gap = 14
        item_w = (bar_w - gap * (len(labels) - 1)) / float(len(labels))
        by0 = height - 92
        bh2 = 54
        for i, lbl in enumerate(labels):
            ix0 = int(round(54 + i * (item_w + gap)))
            ix1 = int(round(ix0 + item_w))
            is_act = i == active_idx
            bg = (255, 85, 70, 235) if is_act else (20, 18, 17, 198)
            fg = (255, 255, 255, 255) if is_act else (188, 180, 176, 215)
            draw.rounded_rectangle([ix0, by0, ix1, by0 + bh2], radius=12, fill=bg)
            lb = draw.textbbox((0, 0), lbl, font=f_pill)
            tw = lb[2] - lb[0]
            th = lb[3] - lb[1]
            draw.text((ix0 + (item_w - tw) / 2.0, by0 + (bh2 - th) / 2.0 - 4), lbl, font=f_pill, fill=fg)

    img.save(path)


def render_color_breakdowns(
    cam_path: str,
    lut_path: str,
    audio_final: str | None,
    cam_s: float,
    mic_s: float,
    fps: float,
    encoder: str,
    lang: str,
    font_bold: str,
    font_reg: str,
    work_dir: Path,
    out_dir: Path,
    audio_total_dur: float,
) -> Path:
    """Render 01_color_breakdown.mp4 (with live wipe) and 01_color_4stages_grid.jpg."""
    dur_color = 16.0
    n_color = int(round(dur_color * fps))
    dur_fin = max(dur_color, audio_total_dur)
    n_fin = int(round(dur_fin * fps))

    pad_f = 6 if cam_s >= (6.0 / fps + 0.05) else 0
    pad_s = pad_f / fps
    lut_esc = escape_ffmpeg_path(os.path.abspath(lut_path))
    venc = h264_args(encoder, bitrate="22M")

    # Stage 1: Raw flat 10-bit Log preview
    v_raw = work_dir / "c1_raw.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{cam_s:.4f}", "-t", f"{dur_color + 0.25:.4f}", "-i", cam_path,
            "-vf", (
                f"fps={fps:.6f},scale=1920:1080:flags=lanczos,format=yuv420p,"
                "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
            ),
            "-frames:v", str(n_color), *venc, "-an", str(v_raw),
        ],
        check=True,
    )
    print("  [Color 1/4] RAW Log OK", flush=True)

    # Stage 2: Denoised Log (9-frame atadenoise + shadow-masked hqdn3d before LUT)
    v_dn = work_dir / "c2_denoise.mp4"
    fc_dn = (
        f"[0:v]fps={fps:.6f},atadenoise=0a=0.018:0b=0.045:1a=0.030:1b=0.075:2a=0.030:2b=0.075:s=9:a=p,"
        f"trim=start_frame={pad_f}:end_frame={pad_f + n_color},setpts=PTS-STARTPTS,"
        "split=3[base][dn_in][m_in];"
        "[dn_in]hqdn3d=1.2:4.5:2.2:6.5[dn];"
        "[m_in]extractplanes=y,scale=iw/4:ih/4:flags=fast_bilinear,"
        "lut=c0='clip((410-val)/(410-256)*1023,0,1023)',gblur=sigma=3,split=2[m1][m2];"
        "[m1]scale=iw*4:ih*4:flags=bilinear:in_range=full:out_range=full[my];"
        "[m2]scale=iw*2:ih*2:flags=bilinear:in_range=full:out_range=full,split=2[mu][mv];"
        "[my][mu][mv]mergeplanes=format=yuv420p10le:map0s=0:map0p=0:map1s=1:map1p=0:map2s=2:map2p=0[mask];"
        "[base][dn][mask]maskedmerge=planes=7,"
        "scale=1920:1080:flags=lanczos,format=yuv420p,"
        "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv[vout]"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{max(0.0, cam_s - pad_s):.4f}", "-t", f"{dur_color + pad_s * 2 + 0.4:.4f}", "-i", cam_path,
            "-filter_complex", fc_dn, "-map", "[vout]", "-frames:v", str(n_color),
            *venc, "-an", str(v_dn),
        ],
        check=True,
    )
    print("  [Color 2/4] 10-bit Shadow-Masked Denoise OK", flush=True)

    # Stage 3: Denoised + 10-bit tetrahedral 3D LUT
    v_lut = work_dir / "c3_lut.mp4"
    fc_lut = (
        f"[0:v]fps={fps:.6f},atadenoise=0a=0.018:0b=0.045:1a=0.030:1b=0.075:2a=0.030:2b=0.075:s=9:a=p,"
        f"trim=start_frame={pad_f}:end_frame={pad_f + n_color},setpts=PTS-STARTPTS,"
        "split=3[base][dn_in][m_in];"
        "[dn_in]hqdn3d=1.2:4.5:2.2:6.5[dn];"
        "[m_in]extractplanes=y,scale=iw/4:ih/4:flags=fast_bilinear,"
        "lut=c0='clip((410-val)/(410-256)*1023,0,1023)',gblur=sigma=3,split=2[m1][m2];"
        "[m1]scale=iw*4:ih*4:flags=bilinear:in_range=full:out_range=full[my];"
        "[m2]scale=iw*2:ih*2:flags=bilinear:in_range=full:out_range=full,split=2[mu][mv];"
        "[my][mu][mv]mergeplanes=format=yuv420p10le:map0s=0:map0p=0:map1s=1:map1p=0:map2s=2:map2p=0[mask];"
        "[base][dn][mask]maskedmerge=planes=7,"
        "scale=in_color_matrix=bt2020:in_range=full:out_range=full:flags=lanczos+accurate_rnd+full_chroma_int,"
        f"format=gbrp10le,lut3d=file='{lut_esc}':interp=tetrahedral,"
        "scale=1920:1080:in_range=full:out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd+full_chroma_int,"
        "format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv[vout]"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{max(0.0, cam_s - pad_s):.4f}", "-t", f"{dur_color + pad_s * 2 + 0.4:.4f}", "-i", cam_path,
            "-filter_complex", fc_lut, "-map", "[vout]", "-frames:v", str(n_color),
            *venc, "-an", str(v_lut),
        ],
        check=True,
    )
    print("  [Color 3/4] 10-bit 3D LUT OK", flush=True)

    # Stage 4: Final (Denoise + LUT + CAS 0.45 + Unsharp 0.45), long enough to reuse for Audio Breakdown
    v_fin = work_dir / "c4_final.mp4"
    fc_fin = (
        f"[0:v]fps={fps:.6f},atadenoise=0a=0.018:0b=0.045:1a=0.030:1b=0.075:2a=0.030:2b=0.075:s=9:a=p,"
        f"trim=start_frame={pad_f}:end_frame={pad_f + n_fin},setpts=PTS-STARTPTS,"
        "split=3[base][dn_in][m_in];"
        "[dn_in]hqdn3d=1.2:4.5:2.2:6.5[dn];"
        "[m_in]extractplanes=y,scale=iw/4:ih/4:flags=fast_bilinear,"
        "lut=c0='clip((410-val)/(410-256)*1023,0,1023)',gblur=sigma=3,split=2[m1][m2];"
        "[m1]scale=iw*4:ih*4:flags=bilinear:in_range=full:out_range=full[my];"
        "[m2]scale=iw*2:ih*2:flags=bilinear:in_range=full:out_range=full,split=2[mu][mv];"
        "[my][mu][mv]mergeplanes=format=yuv420p10le:map0s=0:map0p=0:map1s=1:map1p=0:map2s=2:map2p=0[mask];"
        "[base][dn][mask]maskedmerge=planes=7,"
        "scale=in_color_matrix=bt2020:in_range=full:out_range=full:flags=lanczos+accurate_rnd+full_chroma_int,"
        f"format=gbrp10le,lut3d=file='{lut_esc}':interp=tetrahedral,"
        "scale=in_range=full:out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd+full_chroma_int,"
        "format=yuv420p10le,cas=strength=0.45:planes=1,unsharp=5:5:0.45:5:5:0.0,"
        "scale=1920:1080:flags=lanczos,format=yuv420p,"
        "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv[vout]"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{max(0.0, cam_s - pad_s):.4f}", "-t", f"{dur_fin + pad_s * 2 + 0.4:.4f}", "-i", cam_path,
            "-filter_complex", fc_fin, "-map", "[vout]", "-frames:v", str(n_fin),
            *venc, "-an", str(v_fin),
        ],
        check=True,
    )
    print(f"  [Color 4/4] Final Graded ({dur_fin:.0f}s) OK", flush=True)

    # Localized HUD copy
    if lang == "ru":
        c_labels = ["1. Apple Log RAW", "2. Шумодав 10-bit", "3. LUT 02F Cinema", "4. CAS + Unsharp", "ДО / ПОСЛЕ"]
        badge_specs = [
            ("ШАГ 1 / 4", "RAW: 10-bit Log", "Исходный плоский 10-bit Log с камеры до обработки"),
            ("ШАГ 2 / 4", "Шумодав в 10-bit до покраски", "atadenoise (9 кадров) + hqdn3d строго по маске теней"),
            ("ШАГ 3 / 4", "3D LUT: 02F AliveSkin Cinema", "Кино-кривая Kodak 2383 · тетраэдрально в 10-bit"),
            ("ШАГ 4 / 4", "Финал: CAS + Unsharp (BT.709)", "Чёткое лицо и детали · чистый фон без кипения"),
            ("ДО / ПОСЛЕ", "10-bit Log RAW → 02F Cinema Final", "Полный 10-bit конвейер от камеры до YouTube-мастера"),
        ]
        grid_labels = [
            "01 · RAW 10-bit Log",
            "02 · Шумодав 10-bit (atadenoise + маска теней)",
            "03 · 3D LUT 02F AliveSkin Cinema",
            "04 · Финал: CAS + Unsharp (BT.709)",
        ]
    else:
        c_labels = ["1. 10-bit Log RAW", "2. 10-bit Denoise", "3. 02F Cinema LUT", "4. CAS + Unsharp", "BEFORE / AFTER"]
        badge_specs = [
            ("STEP 1 / 4", "RAW: 10-bit Log Source", "Flat 10-bit Log camera capture before denoising or grading"),
            ("STEP 2 / 4", "Pre-LUT 10-bit Denoise", "9-frame atadenoise + shadow-masked hqdn3d (Y < 410)"),
            ("STEP 3 / 4", "3D LUT: 02F AliveSkin Cinema", "Tetrahedral 10-bit gbrp10le Kodak 2383 cinema print"),
            ("STEP 4 / 4", "Final: CAS + Unsharp (BT.709)", "Crisp luma detail · clean dark walls · SDR TV-range lock"),
            ("BEFORE / AFTER", "10-bit Log RAW → 02F Cinema Final", "End-to-end 10-bit color pipeline for YouTube delivery"),
        ]
        grid_labels = [
            "01 · RAW 10-bit Log",
            "02 · 10-bit Denoise (atadenoise + Shadow Mask)",
            "03 · 3D LUT 02F AliveSkin Cinema",
            "04 · Final: CAS + Unsharp (BT.709)",
        ]

    badges = []
    for i, (tag, ttl, sub) in enumerate(badge_specs):
        bp = str(work_dir / f"cb{i + 1}.png")
        make_badge_png(bp, tag, ttl, sub, font_bold, font_reg, active_steps=(c_labels, i))
        badges.append(bp)

    # Render 4 sequential segments (0..3.2, 3.2..6.4, 6.4..9.6, 9.6..12.4)
    seg_enc = h264_args(encoder, bitrate="18M")
    segs: list[Path] = []
    windows = [
        (v_raw, badges[0], 0.0, 3.2),
        (v_dn, badges[1], 3.2, 6.4),
        (v_lut, badges[2], 6.4, 9.6),
        (v_fin, badges[3], 9.6, 12.4),
    ]
    for idx, (src, bp, t0, t1) in enumerate(windows):
        out_s = work_dir / f"cseg_{idx}.mp4"
        n_f = int(round((t1 - t0) * fps))
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}", "-i", str(src),
                "-loop", "1", "-t", f"{t1 - t0:.3f}", "-i", bp,
                "-filter_complex", "[0:v][1:v]overlay=0:0:shortest=1[v]",
                "-map", "[v]", "-frames:v", str(n_f), *seg_enc, "-an", str(out_s),
            ],
            check=True,
        )
        segs.append(out_s)

    # Segment 5 (12.4..16.0s): Smoothstep live red-line wipe RAW -> FINAL
    wipe_dur = 3.6
    n_wipe = int(round(wipe_dur * fps))
    out_wipe = work_dir / "cseg_4.mp4"
    W, H = 1920, 1080
    raw_bytes = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-ss", "12.4", "-t", f"{wipe_dur + 0.2:.3f}", "-i", str(v_raw),
            "-frames:v", str(n_wipe), "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    fin_bytes = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-ss", "12.4", "-t", f"{wipe_dur + 0.2:.3f}", "-i", str(v_fin),
            "-frames:v", str(n_wipe), "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ],
        capture_output=True,
        check=True,
    ).stdout

    actual_wipe_frames = min(len(raw_bytes), len(fin_bytes)) // (W * H * 3)
    raw_arr = np.frombuffer(raw_bytes[: actual_wipe_frames * W * H * 3], dtype=np.uint8).reshape(
        actual_wipe_frames, H, W, 3
    )
    fin_arr = np.frombuffer(fin_bytes[: actual_wipe_frames * W * H * 3], dtype=np.uint8).reshape(
        actual_wipe_frames, H, W, 3
    )
    badge5 = np.array(Image.open(badges[4]).convert("RGBA"))
    b_rgb = badge5[:, :, :3].astype(np.float32)
    b_a = badge5[:, :, 3:4].astype(np.float32) / 255.0

    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", f"{fps:.6f}", "-i", "-",
            *seg_enc, "-an", str(out_wipe),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    sweep_start = int(round(actual_wipe_frames * 0.09))
    sweep_len = max(1, int(round(actual_wipe_frames * 0.69)))
    for fi in range(actual_wipe_frames):
        u = float(np.clip((fi - sweep_start) / float(sweep_len), 0.0, 1.0))
        u = u * u * (3.0 - 2.0 * u)  # smoothstep ease
        split_x = int(round(u * W))
        frame = raw_arr[fi].copy()
        if split_x > 0:
            frame[:, :split_x] = fin_arr[fi, :, :split_x]
        if 3 < split_x < W - 3:
            frame[:, split_x - 3 : split_x + 3] = (255, 85, 70)
        comp = (frame.astype(np.float32) * (1.0 - b_a) + b_rgb * b_a).clip(0, 255).astype(np.uint8)
        proc.stdin.write(comp.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed writing color wipe segment.")
    segs.append(out_wipe)

    cl = work_dir / "color_concat.txt"
    cl.write_text("\n".join(f"file '{str(s)}'" for s in segs) + "\n", encoding="utf-8")

    out_color_mp4 = out_dir / "01_color_breakdown.mp4"
    if audio_final and os.path.isfile(audio_final):
        aud16 = work_dir / "aud16_final.wav"
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-ss", f"{mic_s:.4f}", "-t", f"{dur_color:.3f}", "-i", audio_final,
                "-ar", str(SR_AUDIO), "-ac", "2", "-c:a", "pcm_s24le", str(aud16),
            ],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "warning",
                "-f", "concat", "-safe", "0", "-i", str(cl),
                "-i", str(aud16),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-ar", str(SR_AUDIO), "-ac", "2",
                "-shortest", "-movflags", "+faststart", str(out_color_mp4),
            ],
            check=True,
        )
    else:
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "warning",
                "-f", "concat", "-safe", "0", "-i", str(cl),
                "-c:v", "copy", "-movflags", "+faststart", str(out_color_mp4),
            ],
            check=True,
        )
    print(f"Color breakdown video -> {out_color_mp4}", flush=True)

    # 2x2 same-frame comparison grid (2560x1440)
    stills = []
    f_lbl = ImageFont.truetype(font_bold, 34)
    for i, (src, lbl) in enumerate(zip([v_raw, v_dn, v_lut, v_fin], grid_labels)):
        still_p = work_dir / f"still_{i}.png"
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-ss", "3.5", "-i", str(src), "-frames:v", "1", "-vf", "scale=1280:720", str(still_p),
            ],
            check=True,
        )
        im = Image.open(still_p).convert("RGBA")
        dr = ImageDraw.Draw(im)
        bb = dr.textbbox((0, 0), lbl, font=f_lbl)
        tw = bb[2] - bb[0]
        dr.rounded_rectangle([24, 24, min(1256, 24 + tw + 44), 24 + 62], radius=12, fill=(20, 18, 17, 225))
        dr.rounded_rectangle([24, 24, 32, 24 + 62], radius=4, fill=(255, 85, 70, 255))
        dr.text((48, 36), lbl, font=f_lbl, fill=(245, 236, 233, 255))
        stills.append(im.convert("RGB"))

    grid = Image.new("RGB", (2560, 1440), (20, 18, 17))
    grid.paste(stills[0], (0, 0))
    grid.paste(stills[1], (1280, 0))
    grid.paste(stills[2], (0, 720))
    grid.paste(stills[3], (1280, 720))
    out_jpg = out_dir / "01_color_4stages_grid.jpg"
    grid.save(out_jpg, quality=94)
    print(f"Color 2x2 grid image -> {out_jpg}", flush=True)
    return v_fin


def load_mono_48k_slice(path: str, start_s: float, total_n: int, work_dir: Path, tag: str) -> np.ndarray:
    """Decode audio slice at 48 kHz mono float32 (handles any input sample rate/format)."""
    tmp = work_dir / f"_aud_{tag}_48k.wav"
    dur_s = total_n / float(SR_AUDIO) + 0.5
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{start_s:.4f}", "-t", f"{dur_s:.4f}", "-i", path,
            "-ar", str(SR_AUDIO), "-ac", "1", "-c:a", "pcm_f32le", str(tmp),
        ],
        check=True,
    )
    x, _ = sf.read(str(tmp), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if len(x) < total_n:
        x = np.pad(x, (0, total_n - len(x)))
    return x[:total_n].copy()


def active_rms(sig: np.ndarray) -> float:
    """Measure RMS strictly over active speech frames (top 55% energy 20 ms frames)."""
    frame_n = 960  # 20 ms at 48 kHz
    n_trim = len(sig) - (len(sig) % frame_n)
    if n_trim < frame_n:
        return float(np.sqrt(np.mean(sig * sig) + 1e-12))
    frm = sig[:n_trim].reshape(-1, frame_n)
    energy = np.mean(frm * frm, axis=1)
    thr = float(np.percentile(energy, 45))
    active = energy[energy >= thr]
    return float(np.sqrt(np.mean(active) + 1e-12)) if len(active) > 0 else float(np.sqrt(np.mean(energy) + 1e-12))


def render_audio_breakdown(
    v_bg_path: Path,
    audio_stages: list[tuple[str, str, str, str]],
    mic_s: float,
    fps: float,
    encoder: str,
    lang: str,
    font_bold: str,
    font_reg: str,
    work_dir: Path,
    out_dir: Path,
    stage_sec: float = 5.0,
) -> None:
    """Render 02_audio_breakdown.mp4 with active-RMS matched live 5s A/B switches."""
    n_stages = len(audio_stages)
    seg_n = int(round(stage_sec * SR_AUDIO))
    total_n = seg_n * n_stages

    raw_tracks = [
        load_mono_48k_slice(path, mic_s, total_n, work_dir, f"st{i}")
        for i, (_, _, _, path) in enumerate(audio_stages)
    ]

    # Exact active-RMS matching against the final mastered track for 100% honest A/B
    ref_rms = active_rms(raw_tracks[-1])
    matched_tracks: list[np.ndarray] = []
    for i, ((pill, _, _, _), sig) in enumerate(zip(audio_stages, raw_tracks)):
        if i < n_stages - 1:
            g = ref_rms / (active_rms(sig) + 1e-12)
            # Gentle soft-clipping guard if raw mic has an uncontrolled plosive peak
            sig = np.tanh(sig * g * 0.92) / 0.92
            sig *= ref_rms / (active_rms(sig) + 1e-12)
            sig = np.clip(sig, -0.92, 0.92)
        matched_tracks.append(sig)
        print(f"  [Audio {i + 1}/{n_stages}] {pill}: active_rms={active_rms(sig):.4f} (ref={ref_rms:.4f})", flush=True)

    # Assemble continuous track with 25 ms raised-cosine crossfades at every switch
    out = np.zeros(total_n, dtype=np.float32)
    xf = int(round(0.025 * SR_AUDIO))
    w_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, xf, dtype=np.float32)))
    w_out = w_in[::-1]

    for i in range(n_stages):
        i0 = i * seg_n
        i1 = (i + 1) * seg_n
        chunk = matched_tracks[i][i0:i1].copy()
        if i > 0 and xf < len(chunk):
            prev_tail = matched_tracks[i - 1][i0 : i0 + xf]
            chunk[:xf] = prev_tail * w_out + chunk[:xf] * w_in
        out[i0:i1] = chunk

    aud_wav = work_dir / "aud_breakdown_24bit.wav"
    sf.write(str(aud_wav), np.stack([out, out], axis=1), SR_AUDIO, subtype="PCM_24")

    pills = [s[0] for s in audio_stages]
    seg_enc = h264_args(encoder, bitrate="18M")
    n_f = int(round(stage_sec * fps))
    segs: list[Path] = []
    step_word = "ШАГ" if lang == "ru" else "STEP"

    for i, (_, ttl, sub, _) in enumerate(audio_stages):
        bp = str(work_dir / f"ab{i + 1}.png")
        make_badge_png(bp, f"{step_word} {i + 1} / {n_stages}", ttl, sub, font_bold, font_reg, active_steps=(pills, i))
        out_s = work_dir / f"aseg_{i}.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-ss", f"{i * stage_sec:.3f}", "-t", f"{stage_sec:.3f}", "-i", str(v_bg_path),
                "-loop", "1", "-t", f"{stage_sec:.3f}", "-i", bp,
                "-filter_complex", "[0:v][1:v]overlay=0:0:shortest=1[v]",
                "-map", "[v]", "-frames:v", str(n_f), *seg_enc, "-an", str(out_s),
            ],
            check=True,
        )
        segs.append(out_s)

    acl = work_dir / "audio_concat.txt"
    acl.write_text("\n".join(f"file '{str(s)}'" for s in segs) + "\n", encoding="utf-8")

    out_aud_mp4 = out_dir / "02_audio_breakdown.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "warning",
            "-f", "concat", "-safe", "0", "-i", str(acl),
            "-i", str(aud_wav),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", "-ar", str(SR_AUDIO), "-ac", "2",
            "-shortest", "-movflags", "+faststart", str(out_aud_mp4),
        ],
        check=True,
    )
    print(f"Audio breakdown video -> {out_aud_mp4}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Generate Before/After 10-bit color & active-RMS matched audio breakdown videos."
    )
    ap.add_argument("--cam", required=True, help="Input 10-bit Log camera video")
    ap.add_argument("--audio-raw", default=None, help="Stage 1: Raw studio/USB microphone WAV")
    ap.add_argument("--audio-stage2", default=None, help="Stage 2: Dereverb WAV (e.g. NVIDIA RE-USE)")
    ap.add_argument("--audio-stage3", default=None, help="Stage 3: Denoise WAV (e.g. DeepFilterNet3)")
    ap.add_argument("--audio-final", default=None, help="Stage 4: Final mastered voice WAV (also muxed into color reel)")
    ap.add_argument("--lut", default=str(DEFAULT_LUT), help=f"3D .cube LUT path (default: {DEFAULT_LUT})")
    ap.add_argument("--start-s", type=float, default=10.0, help="Start timestamp in mic timeline seconds (default: 10.0)")
    ap.add_argument(
        "--sync-offset",
        type=float,
        default=None,
        help="Camera offset in seconds where cam_t = mic_t + sync_offset (overrides --sync)",
    )
    ap.add_argument("--sync", default=None, help="Optional sync.json path to load offset_s automatically")
    ap.add_argument("--out-dir", default="breakdowns", help="Output directory (default: breakdowns)")
    ap.add_argument("--lang", choices=["en", "ru"], default="en", help="HUD label language: en (default) | ru")
    ap.add_argument("--fps", type=float, default=None, help="Override FPS (default: detected from camera)")
    ap.add_argument(
        "--encoder",
        choices=["auto", "videotoolbox", "nvenc", "x264"],
        default="auto",
        help="1080p H.264 encoder (default: auto)",
    )
    ap.add_argument("--font-bold", default=None, help="Explicit path to bold TrueType font")
    ap.add_argument("--font-reg", default=None, help="Explicit path to regular TrueType font")
    ap.add_argument("--skip-color", action="store_true", help="Skip color breakdown & 2x2 grid")
    ap.add_argument("--skip-audio", action="store_true", help="Skip audio breakdown")
    args = ap.parse_args()

    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise RuntimeError(f"Required tool '{tool}' not found in PATH.")

    if not os.path.isfile(args.cam):
        raise FileNotFoundError(f"Camera file not found: {args.cam}")
    if not os.path.isfile(args.lut):
        raise FileNotFoundError(f"LUT file not found: {args.lut}")

    sync_offset = 0.0
    if args.sync_offset is not None:
        sync_offset = float(args.sync_offset)
    elif args.sync:
        sdata = json.loads(Path(args.sync).read_text(encoding="utf-8"))
        if "offset_s" in sdata:
            sync_offset = float(sdata["offset_s"])
        elif "intercept_s" in sdata:
            sync_offset = -float(sdata["intercept_s"])

    fps = float(args.fps) if args.fps is not None else probe_fps(args.cam)
    encoder = detect_h264_encoder(args.encoder)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sample_chars = "ABCDШагДЖЩя·→" if args.lang == "ru" else "ABCDXYZ0123·→"
    font_bold = resolve_font(args.font_bold, BOLD_FONT_CANDIDATES, sample_chars, "bold")
    font_reg = resolve_font(args.font_reg, REG_FONT_CANDIDATES, sample_chars, "regular")
    print(f"Using fonts: bold='{font_bold}', reg='{font_reg}' | encoder={encoder} | fps={fps:.3f}", flush=True)

    # Collect configured audio stages
    audio_stages: list[tuple[str, str, str, str]] = []
    if args.audio_raw and args.audio_final:
        if args.lang == "ru":
            audio_stages.append(("1. RAW Микрофон", "RAW: Исходный микрофон", "Необработанная комната · выровнено по RMS для честного A/B", args.audio_raw))
            if args.audio_stage2:
                audio_stages.append(("2. + Dereverb", "Этап 2: Dereverb (RE-USE)", "Нейросетевое подавление реверберации и эха комнаты", args.audio_stage2))
            if args.audio_stage3:
                audio_stages.append(("3. + Denoise", "Этап 3: DeepFilterNet3 (48 kHz)", "Убирает остаточный шум комнаты без артефактов", args.audio_stage3))
            audio_stages.append((f"{len(audio_stages) + 1}. ФИНАЛ Master", "ФИНАЛ: Студийный мастеринг", "EQ + тёплая компрессия + де-эссер · -14 LUFS", args.audio_final))
        else:
            audio_stages.append(("1. RAW Mic", "RAW: Unprocessed Room Mic", "Untreated room recording · active-RMS matched for honest A/B", args.audio_raw))
            if args.audio_stage2:
                audio_stages.append(("2. + Dereverb", "Stage 2: Neural Dereverb", "48 kHz room-reverb removal preserving natural voice timbre", args.audio_stage2))
            if args.audio_stage3:
                audio_stages.append(("3. + Denoise", "Stage 3: DeepFilterNet3 (48 kHz)", "Removes residual room floor hiss without metallic artifacts", args.audio_stage3))
            audio_stages.append((f"{len(audio_stages) + 1}. FINAL Master", "FINAL: Broadcast Voice Master", "Surgical EQ + gentle compression + de-esser · -14 LUFS", args.audio_final))

    cam_s = max(0.0, args.start_s + sync_offset)
    audio_total_dur = max(16.0, 5.0 * len(audio_stages)) if audio_stages else 16.0

    with tempfile.TemporaryDirectory(prefix="studio_breakdowns_") as tmp:
        work_dir = Path(tmp)
        v_fin: Path | None = None

        if not args.skip_color:
            print("Rendering color breakdown & 2x2 comparison grid...", flush=True)
            v_fin = render_color_breakdowns(
                cam_path=args.cam,
                lut_path=args.lut,
                audio_final=args.audio_final,
                cam_s=cam_s,
                mic_s=args.start_s,
                fps=fps,
                encoder=encoder,
                lang=args.lang,
                font_bold=font_bold,
                font_reg=font_reg,
                work_dir=work_dir,
                out_dir=out_dir,
                audio_total_dur=audio_total_dur,
            )

        if not args.skip_audio:
            if len(audio_stages) < 2:
                print(
                    "Skipping audio breakdown (provide at least --audio-raw and --audio-final).",
                    file=sys.stderr,
                )
            else:
                if v_fin is None:
                    # Render graded background clip for audio breakdown when --skip-color is set
                    v_fin = work_dir / "bg_final.mp4"
                    n_fin = int(round(audio_total_dur * fps))
                    lut_esc = escape_ffmpeg_path(os.path.abspath(args.lut))
                    fc_bg = (
                        f"[0:v]fps={fps:.6f},"
                        "scale=in_color_matrix=bt2020:in_range=full:out_range=full:flags=lanczos,"
                        f"format=gbrp10le,lut3d=file='{lut_esc}':interp=tetrahedral,"
                        "scale=1920:1080:in_range=full:out_color_matrix=bt709:out_range=tv:flags=lanczos,"
                        "format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv[vout]"
                    )
                    subprocess.run(
                        [
                            "ffmpeg", "-y", "-v", "error",
                            "-ss", f"{cam_s:.4f}", "-t", f"{audio_total_dur + 0.4:.4f}", "-i", args.cam,
                            "-filter_complex", fc_bg, "-map", "[vout]", "-frames:v", str(n_fin),
                            *h264_args(encoder, bitrate="20M"), "-an", str(v_fin),
                        ],
                        check=True,
                    )
                print(f"Rendering {len(audio_stages)}-stage active-RMS matched audio breakdown...", flush=True)
                render_audio_breakdown(
                    v_bg_path=v_fin,
                    audio_stages=audio_stages,
                    mic_s=args.start_s,
                    fps=fps,
                    encoder=encoder,
                    lang=args.lang,
                    font_bold=font_bold,
                    font_reg=font_reg,
                    work_dir=work_dir,
                    out_dir=out_dir,
                    stage_sec=5.0,
                )

    print("ALL BREAKDOWNS COMPLETE!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
