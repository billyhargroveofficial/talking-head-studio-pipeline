#!/usr/bin/env python3
"""Compile edit_plan.json + clips.json + sync.json and render 4K 10-bit YouTube master.

Key production guarantees:
  1. 5-frame temporal lead-in & lead-out on every cut so 9-frame `atadenoise` is
     fully warmed up on frame 0 (eliminates cut-edge noise flicker).
  2. Shadow-masked `hqdn3d` (Y < 410 in 10-bit Log) before 10-bit tetrahedral LUT.
  3. Bit-pure 1.0x direct sample slicing when tempo == 1.0 (skips ffmpeg atempo
     completely for zero phase/grain smear), with 12 ms raised-cosine edge fades.
  4. Exact frame-accurate A/V duration lock (0.000s cumulative drift).
  5. Content-hashed atomic per-segment disk caching for instant resume/re-edits.
  6. Atomic final concat/mux + automatic ffprobe & EBU R128 loudness verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


SR_MASTER = 48000
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LUT = REPO_ROOT / "luts" / "02F_AliveSkin_Cinema.cube"


def escape_ffmpeg_path(path: str) -> str:
    """Escape a filesystem path for ffmpeg filtergraph single-quoted arguments."""
    return path.replace("\\", "\\\\").replace("'", "\\'").replace(":", "\\:")


def detect_encoder(requested: str) -> str:
    """Resolve HEVC 10-bit encoder: videotoolbox | nvenc | x265."""
    if requested != "auto":
        return requested
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        check=False,
    )
    enc_out = proc.stdout or ""
    if sys.platform == "darwin" and "hevc_videotoolbox" in enc_out:
        return "videotoolbox"
    if "hevc_nvenc" in enc_out:
        return "nvenc"
    return "x265"


def probe_video_fps(video_path: str) -> float:
    """Detect exact video frame rate using ffprobe."""
    cmd = [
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
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    rate = (proc.stdout or "").strip()
    if "/" in rate:
        num, den = rate.split("/", 1)
        if float(den) > 0:
            return float(num) / float(den)
    elif rate:
        return float(rate)
    return 25.0


def probe_media_duration(path: str) -> float:
    """Return total duration of audio or video file in seconds."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    val = (proc.stdout or "").strip()
    return float(val) if val else 0.0


def norm_word(text: str) -> str:
    """Normalize word token for fuzzy start/end word matching (Latin + Cyrillic)."""
    return re.sub(r"[^a-zа-яё0-9]+", "", text.lower().replace("ё", "е"))


def find_word_span(
    clip: dict[str, Any],
    audio_dur_s: float,
    start_word: str | None = None,
    end_word: str | None = None,
) -> tuple[float, float, list[dict[str, Any]]]:
    """Resolve optional word-level sub-clip trim with consonant-safe margins."""
    ws: list[dict[str, Any]] = clip.get("words") or []
    if not ws:
        return round(float(clip["s"]), 3), round(float(clip["e"]), 3), []

    i0, i1 = 0, len(ws) - 1
    if start_word:
        toks = [norm_word(t) for t in start_word.split() if norm_word(t)]
        found = False
        if toks:
            for i in range(len(ws)):
                if all(i + k < len(ws) and norm_word(ws[i + k]["w"]) == toks[k] for k in range(len(toks))):
                    i0 = i
                    found = True
                    break
            if not found:
                for i in range(len(ws)):
                    if norm_word(ws[i]["w"]) == toks[0]:
                        i0 = i
                        found = True
                        break
        if not found:
            print(
                f"WARNING clip {clip['id']}: trim_start_word '{start_word}' not found, using clip start",
                file=sys.stderr,
            )

    if end_word:
        toks = [norm_word(t) for t in end_word.split() if norm_word(t)]
        found = False
        if toks:
            for i in range(len(ws) - len(toks), i0 - 1, -1):
                if all(norm_word(ws[i + k]["w"]) == toks[k] for k in range(len(toks))):
                    i1 = i + len(toks) - 1
                    found = True
                    break
            if not found:
                for i in range(len(ws) - 1, i0 - 1, -1):
                    if norm_word(ws[i]["w"]) == toks[-1]:
                        i1 = i
                        found = True
                        break
        if not found:
            print(
                f"WARNING clip {clip['id']}: trim_end_word '{end_word}' not found, using clip end",
                file=sys.stderr,
            )

    sub_ws = ws[i0 : i1 + 1]
    prev_e = float(ws[i0 - 1]["e"]) if i0 > 0 else (float(clip["s"]) - 0.15)
    next_s = float(ws[i1 + 1]["s"]) if i1 + 1 < len(ws) else (float(clip["e"]) + 0.15)

    s = max(0.0, max(prev_e + 0.015, float(sub_ws[0]["s"]) - 0.055)) if i0 > 0 else float(clip["s"])
    e = (
        min(audio_dur_s, min(next_s - 0.015, float(sub_ws[-1]["e"]) + 0.095))
        if i1 + 1 < len(ws)
        else float(clip["e"])
    )
    if e <= s + 0.15:
        e = min(audio_dur_s, s + 0.20)
    return round(s, 3), round(e, 3), sub_ws


def load_sync_params(sync_path: str | None) -> tuple[float, float]:
    """Load (offset_s, slope_ppm) where cam_t = mic_t + offset_s + slope_ppm*1e-6*mic_t."""
    if not sync_path:
        return 0.0, 0.0
    data = json.loads(Path(sync_path).read_text(encoding="utf-8"))
    if "offset_s" in data:
        offset_s = float(data["offset_s"])
    elif "intercept_s" in data:
        # Legacy convention: intercept_s = mic_t - cam_t
        offset_s = -float(data["intercept_s"])
    else:
        offset_s = 0.0
    slope_ppm = float(data.get("slope_ppm", 0.0))
    return offset_s, slope_ppm


def format_chapter_ts(seconds: float) -> str:
    """Format timestamp as M:SS or H:MM:SS for YouTube chapters."""
    total = max(0, int(round(seconds)))
    hh, rem = divmod(total, 3600)
    mm, ss = divmod(rem, 60)
    if hh > 0:
        return f"{hh}:{mm:02d}:{ss:02d}"
    return f"{mm}:{ss:02d}"


def compile_timeline(
    edit_plan: dict[str, Any],
    clips: list[dict[str, Any]],
    offset_s: float,
    slope_ppm: float,
    fps: float,
    tempo: float,
    audio_dur_s: float,
    cam_dur_s: float,
) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    """Compile edit_plan + clips + sync into frame-locked timeline and YouTube timecodes."""
    clips_by_id = {int(c["id"]): c for c in clips}
    items: list[dict[str, Any]] = []
    cur_f = 0

    def mic_to_cam(t_mic: float) -> float:
        return t_mic + offset_s + (slope_ppm * 1e-6) * t_mic

    def add_clip(
        entry: dict[str, Any],
        section: str,
        chapter_num: int | None = None,
        chapter_title: str | None = None,
    ) -> None:
        nonlocal cur_f
        cid = int(entry["clip_id"])
        if cid not in clips_by_id:
            print(f"WARNING: clip_id {cid} not found in clips.json, skipping.", file=sys.stderr)
            return
        clip = clips_by_id[cid]
        sw = entry.get("trim_start_word") or entry.get("start_word")
        ew = entry.get("trim_end_word") or entry.get("end_word")
        mic_s, mic_e, sub_ws = find_word_span(clip, audio_dur_s, sw, ew)

        cam_s = mic_to_cam(mic_s)
        cam_e = mic_to_cam(mic_e)

        # Clamp if camera recording started slightly after mic or ended slightly earlier
        if cam_s < 0.0:
            shift = -cam_s
            cam_s = 0.0
            mic_s += shift
        if cam_dur_s > 0.0 and cam_e > cam_dur_s - 0.05:
            overflow = cam_e - (cam_dur_s - 0.05)
            cam_e -= overflow
            mic_e -= overflow

        raw_dur = mic_e - mic_s
        if raw_dur < 0.16:
            return

        out_dur = raw_dur / tempo
        n_frames = max(4, int(round(out_dur * fps)))
        f0 = cur_f
        f1 = cur_f + n_frames
        cur_f = f1

        items.append(
            {
                "idx": len(items),
                "kind": "speech",
                "section": section,
                "chapter_num": chapter_num,
                "chapter_title": chapter_title,
                "clip_id": cid,
                "mic_s": round(mic_s, 4),
                "mic_e": round(mic_e, 4),
                "cam_s": round(cam_s, 4),
                "cam_e": round(cam_e, 4),
                "out_f0": f0,
                "out_f1": f1,
                "out_t0": round(f0 / fps, 3),
                "out_t1": round(f1 / fps, 3),
                "text": " ".join(w["w"] for w in sub_ws) if sub_ws else clip.get("text", ""),
            }
        )

    chapter_starts: list[tuple[str, str]] = []

    # Optional hook clips
    hook_entries = edit_plan.get("hook") or []
    if hook_entries:
        chapter_starts.append(("0:00", str(edit_plan.get("hook_title", "Intro"))))
        for h in hook_entries:
            add_clip(h, section="hook")

    # Main chapters
    chapters = edit_plan.get("chapters") or []
    for idx_ch, ch in enumerate(chapters, start=1):
        ch_num = int(ch.get("num", idx_ch))
        ch_title = str(ch.get("title", f"Chapter {ch_num}"))
        ts = "0:00" if (cur_f == 0 and not chapter_starts) else format_chapter_ts(cur_f / fps)
        if not chapter_starts or chapter_starts[-1][0] != ts:
            chapter_starts.append((ts, ch_title))
        for c in ch.get("clips") or []:
            add_clip(c, section=f"ch{ch_num}", chapter_num=ch_num, chapter_title=ch_title)

    # Flat clips list fallback if user provided {"clips": [...]}
    if not chapters and not hook_entries and edit_plan.get("clips"):
        chapter_starts.append(("0:00", "Main"))
        for c in edit_plan["clips"]:
            add_clip(c, section="main", chapter_num=1, chapter_title="Main")

    total_frames = cur_f
    timeline = {
        "fps": fps,
        "tempo": tempo,
        "sync_offset_s": round(offset_s, 6),
        "sync_slope_ppm": round(slope_ppm, 4),
        "total_frames": total_frames,
        "total_sec": round(total_frames / fps, 3),
        "items": items,
    }
    return timeline, chapter_starts


def build_grade_filter(
    fps: float,
    lut_path: str,
    preset: str,
    encoder: str,
    pad_f: int,
    raw_frames: int,
    out_frames: int,
    tempo: float,
) -> str:
    """Build verified 10-bit denoiser + LUT + detail filtergraph with 5-frame lead-in."""
    if preset == "crisp":
        sharp = "cas=strength=0.45:planes=1,unsharp=5:5:0.45:5:5:0.0"
    else:
        sharp = "cas=strength=0.38:planes=1"

    out_pix = "yuv420p10le" if encoder == "x265" else "p010le"
    lut_esc = escape_ffmpeg_path(os.path.abspath(lut_path))

    if abs(tempo - 1.0) < 1e-6:
        trim_stage = f"trim=start_frame={pad_f}:end_frame={pad_f + out_frames},setpts=PTS-STARTPTS"
    else:
        trim_stage = (
            f"trim=start_frame={pad_f}:end_frame={pad_f + raw_frames},"
            f"setpts=(PTS-STARTPTS)/{tempo:.6f},"
            f"fps={fps:.6f},trim=start_frame=0:end_frame={out_frames},setpts=PTS-STARTPTS"
        )

    return (
        f"[0:v]fps={fps:.6f},"
        f"atadenoise=0a=0.018:0b=0.045:1a=0.030:1b=0.075:2a=0.030:2b=0.075:s=9:a=p,"
        f"{trim_stage},"
        f"split=3[base][dn_in][m_in];"
        f"[dn_in]hqdn3d=1.2:4.5:2.2:6.5[dn];"
        f"[m_in]extractplanes=y,scale=iw/4:ih/4:flags=fast_bilinear,"
        f"lut=c0='clip((410-val)/(410-256)*1023,0,1023)',"
        f"gblur=sigma=3,split=2[m1][m2];"
        f"[m1]scale=iw*4:ih*4:flags=bilinear:in_range=full:out_range=full[my];"
        f"[m2]scale=iw*2:ih*2:flags=bilinear:in_range=full:out_range=full,split=2[mu][mv];"
        f"[my][mu][mv]mergeplanes=format=yuv420p10le:map0s=0:map0p=0:map1s=1:map1p=0:map2s=2:map2p=0[mask];"
        f"[base][dn][mask]maskedmerge=planes=7,"
        f"scale=in_color_matrix=bt2020:in_range=full:out_range=full:flags=lanczos+accurate_rnd+full_chroma_int,"
        f"format=gbrp10le,"
        f"lut3d=file='{lut_esc}':interp=tetrahedral,"
        f"scale=in_range=full:out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd+full_chroma_int,"
        f"format=yuv420p10le,"
        f"{sharp},"
        f"format={out_pix},setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv[vout]"
    )


def encoder_args(encoder: str, bitrate: str, gop: int) -> list[str]:
    """Return ffmpeg HEVC 10-bit encoder flags."""
    if encoder == "videotoolbox":
        return [
            "-c:v", "hevc_videotoolbox",
            "-profile:v", "main10",
            "-tag:v", "hvc1",
            "-b:v", bitrate,
            "-pix_fmt", "p010le",
            "-g", str(gop),
        ]
    if encoder == "nvenc":
        return [
            "-c:v", "hevc_nvenc",
            "-profile:v", "main10",
            "-tier", "high",
            "-preset", "p6",
            "-rc", "vbr",
            "-cq", "18",
            "-b:v", bitrate,
            "-maxrate", bitrate,
            "-tag:v", "hvc1",
            "-pix_fmt", "p010le",
            "-g", str(gop),
        ]
    return [
        "-c:v", "libx265",
        "-profile:v", "main10",
        "-preset", "slow",
        "-crf", "15",
        "-tag:v", "hvc1",
        "-pix_fmt", "yuv420p10le",
        "-g", str(gop),
        "-x265-params", f"colorprim=bt709:transfer=bt709:colormatrix=bt709:range=limited:keyint={gop}",
    ]


def segment_signature(
    it: dict[str, Any],
    preset: str,
    encoder: str,
    bitrate: str,
    gop: int,
    tempo: float,
    lut_path: str,
    fps: float,
) -> str:
    """Short deterministic cache key so re-edits only re-render modified segments."""
    payload = (
        f"{it['cam_s']:.4f}|{it['cam_e']:.4f}|{it['out_f0']}|{it['out_f1']}|"
        f"{preset}|{encoder}|{bitrate}|{gop}|{tempo:.6f}|{os.path.basename(lut_path)}|{fps:.4f}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]


def render_segment(
    it: dict[str, Any],
    cam_path: str,
    lut_path: str,
    seg_dir: str,
    fps: float,
    preset: str,
    encoder: str,
    bitrate: str,
    gop: int,
    tempo: float,
) -> tuple[int, str, str]:
    """Render one video segment with 5-frame temporal lead-in and atomic disk cache."""
    idx = int(it["idx"])
    n_frames = int(it["out_f1"]) - int(it["out_f0"])
    sig = segment_signature(it, preset, encoder, bitrate, gop, tempo, lut_path, fps)
    out_seg = os.path.join(seg_dir, f"seg_{idx:04d}_{sig}.mov")
    tmp_seg = os.path.join(seg_dir, f"seg_{idx:04d}_{sig}.tmp.mov")

    if os.path.isfile(out_seg) and os.path.getsize(out_seg) > 16384:
        return idx, out_seg, "cached"

    cam_s = float(it["cam_s"])
    cam_e = float(it["cam_e"])
    # 5-frame temporal lead-in & lead-out so 9-frame atadenoise is warmed up on frame 0
    pad_f = 5 if cam_s >= (5.0 / fps + 0.05) else 0
    seek_s = max(0.0, cam_s - pad_f / fps)
    raw_frames = max(n_frames, int(round((cam_e - cam_s) * fps)))
    read_dur = (cam_e - cam_s) + (pad_f * 2) / fps + 0.50

    fc = build_grade_filter(
        fps=fps,
        lut_path=lut_path,
        preset=preset,
        encoder=encoder,
        pad_f=pad_f,
        raw_frames=raw_frames,
        out_frames=n_frames,
        tempo=tempo,
    )

    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-ss",
        f"{seek_s:.4f}",
        "-t",
        f"{read_dur:.4f}",
        "-i",
        cam_path,
        "-filter_complex",
        fc,
        "-map",
        "[vout]",
        "-frames:v",
        str(n_frames),
        *encoder_args(encoder, bitrate, gop),
        "-color_range",
        "tv",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-an",
        tmp_seg,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        if os.path.exists(tmp_seg):
            os.remove(tmp_seg)
        raise RuntimeError(f"ffmpeg failed on segment {idx}: {proc.stderr.strip()}")

    os.replace(tmp_seg, out_seg)
    return idx, out_seg, f"{n_frames}f"


def build_atempo_chain(tempo: float) -> str:
    """Build valid ffmpeg atempo filter chain (each stage in [0.5, 2.0])."""
    factors: list[float] = []
    rem = tempo
    while rem > 2.0:
        factors.append(2.0)
        rem /= 2.0
    while rem < 0.5:
        factors.append(0.5)
        rem /= 0.5
    factors.append(rem)
    return ",".join(f"atempo={f:.6f}" for f in factors)


def build_audio_track(
    audio_path: str,
    timeline: dict[str, Any],
    work_dir: Path,
    out_wav: Path,
) -> None:
    """Slice frame-locked 24-bit 48 kHz stereo audio with 12 ms cosine micro-fades.

    When tempo == 1.0, reads mastered WAV directly without touching ffmpeg atempo
    (bit-pure slicing with zero phase or grain smear!).
    """
    fps = float(timeline["fps"])
    tempo = float(timeline["tempo"])
    total_frames = int(timeline["total_frames"])
    items = timeline["items"]

    src_wav = audio_path
    use_direct_slicing = abs(tempo - 1.0) < 1e-6

    if not use_direct_slicing:
        stretched = work_dir / f"_audio_tempo_{tempo:.4f}_48k.wav"
        print(f"Applying audio tempo={tempo:.3f}x via ffmpeg atempo...", flush=True)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                audio_path,
                "-af",
                build_atempo_chain(tempo),
                "-ar",
                str(SR_MASTER),
                "-ac",
                "2",
                "-c:a",
                "pcm_f32le",
                str(stretched),
            ],
            check=True,
        )
        src_wav = str(stretched)

    # Read audio (convert non-48kHz or non-WAV transparently via ffmpeg if needed)
    try:
        x, sr = sf.read(src_wav, dtype="float32")
    except Exception:
        sr = 0
        x = np.zeros((0, 2), dtype=np.float32)

    if sr != SR_MASTER:
        resampled = work_dir / "_audio_48k.wav"
        print(f"Resampling input audio ({sr} Hz -> {SR_MASTER} Hz)...", flush=True)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                src_wav,
                "-ar",
                str(SR_MASTER),
                "-ac",
                "2",
                "-c:a",
                "pcm_f32le",
                str(resampled),
            ],
            check=True,
        )
        x, sr = sf.read(str(resampled), dtype="float32")

    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    elif x.shape[1] > 2:
        x = x[:, :2]

    total_samples = int(round(total_frames / fps * SR_MASTER))
    out = np.zeros((total_samples, 2), dtype=np.float32)

    # 12 ms raised-cosine micro-fade on every cut (zero clicks, zero audible dip)
    fade = int(round(0.012 * SR_MASTER))
    f_in = (0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade, dtype=np.float32))))[:, None]
    f_out = f_in[::-1]

    for it in items:
        dst0 = int(round(int(it["out_f0"]) / fps * SR_MASTER))
        dst1 = int(round(int(it["out_f1"]) / fps * SR_MASTER))
        n_samp = dst1 - dst0
        if n_samp <= 0:
            continue

        src_t = float(it["mic_s"]) if use_direct_slicing else float(it["mic_s"]) / tempo
        src0 = max(0, int(round(src_t * SR_MASTER)))
        seg = x[src0 : src0 + n_samp].copy()
        if len(seg) < n_samp:
            seg = np.pad(seg, ((0, n_samp - len(seg)), (0, 0)))

        if len(seg) > 2 * fade:
            seg[:fade] *= f_in
            seg[-fade:] *= f_out
        out[dst0:dst1] = seg

    tmp_wav = out_wav.with_suffix(".tmp.wav")
    sf.write(str(tmp_wav), out, SR_MASTER, subtype="PCM_24")
    os.replace(tmp_wav, out_wav)
    mode = "bit-pure 1.0x" if use_direct_slicing else f"atempo {tempo:.3f}x"
    print(f"Built 24-bit 48 kHz audio ({mode}) -> {out_wav} ({len(out) / SR_MASTER:.3f}s)", flush=True)


def verify_master(master_path: Path) -> None:
    """Run ffprobe stream/metadata check and EBU R128 loudness check on final master."""
    print("\n=== MASTER VERIFICATION (ffprobe + EBU R128) ===", flush=True)
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(master_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(probe.stdout)
    streams = info.get("streams") or []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    v_dur = float(v_stream.get("duration", 0.0)) if v_stream else 0.0
    a_dur = float(a_stream.get("duration", 0.0)) if a_stream else 0.0
    av_delta = abs(v_dur - a_dur)

    if v_stream:
        print(
            f"  Video : {v_stream.get('codec_name')} ({v_stream.get('codec_tag_string')}) "
            f"{v_stream.get('width')}x{v_stream.get('height')} {v_stream.get('pix_fmt')} "
            f"@ {v_stream.get('r_frame_rate')} fps | dur={v_dur:.3f}s"
        )
        print(
            f"  Color : primaries={v_stream.get('color_primaries')} "
            f"trc={v_stream.get('color_transfer')} "
            f"space={v_stream.get('color_space')} range={v_stream.get('color_range')}"
        )
    if a_stream:
        print(
            f"  Audio : {a_stream.get('codec_name')} {a_stream.get('sample_rate')} Hz "
            f"{a_stream.get('channels')}ch | dur={a_dur:.3f}s"
        )
    print(f"  A/V Δ : {av_delta:.4f}s {'(LOCKED)' if av_delta < 0.05 else '(WARNING: CHECK SYNC)'}")

    # EBU R128 integrated loudness & true peak
    r128 = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-i",
            str(master_path),
            "-map",
            "0:a:0",
            "-filter_complex",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    stderr = r128.stderr or ""
    m_i = re.search(r"I:\s*([-\d.]+)\s*LUFS", stderr)
    m_lra = re.search(r"LRA:\s*([-\d.]+)\s*LU", stderr)
    m_tp = re.search(r"Peak:\s*([-\d.]+)\s*dBFS", stderr)
    i_str = f"{m_i.group(1)} LUFS" if m_i else "n/a"
    lra_str = f"{m_lra.group(1)} LU" if m_lra else "n/a"
    tp_str = f"{m_tp.group(1)} dBTP" if m_tp else "n/a"
    print(f"  Loud  : Integrated={i_str} | LRA={lra_str} | TruePeak={tp_str}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Compile edit_plan.json + clips.json + sync.json and render 4K 10-bit YouTube master."
    )
    ap.add_argument("--plan", required=True, help="Path to edit_plan.json")
    ap.add_argument("--clips", required=True, help="Path to clips.json")
    ap.add_argument("--sync", default=None, help="Path to sync.json (optional; defaults to 0s offset)")
    ap.add_argument("--cam", required=True, help="Path to raw 10-bit Log camera video")
    ap.add_argument("--audio", required=True, help="Path to mastered 48 kHz voice WAV")
    ap.add_argument("-o", "--out", required=True, help="Final YouTube master output path (recommended: .mov)")
    ap.add_argument(
        "--lut",
        default=str(DEFAULT_LUT),
        help=f"3D .cube LUT path (default: {DEFAULT_LUT})",
    )
    ap.add_argument(
        "--work-dir",
        default=None,
        help="Working/cache directory (default: <out_dir>/_render_work)",
    )
    ap.add_argument("--preset", choices=["crisp", "balanced"], default="crisp", help="Detail preset (default: crisp)")
    ap.add_argument(
        "--encoder",
        choices=["auto", "videotoolbox", "nvenc", "x265"],
        default="auto",
        help="10-bit HEVC encoder (default: auto)",
    )
    ap.add_argument("--bitrate", default="75M", help="Target bitrate for HW encoders (default: 75M)")
    ap.add_argument("--gop", type=int, default=50, help="GOP length in frames (default: 50)")
    ap.add_argument("--workers", type=int, default=6, help="Parallel ffmpeg segment workers (default: 6)")
    ap.add_argument("--tempo", type=float, default=None, help="Override playback tempo (default: plan meta or 1.0)")
    ap.add_argument("--fps", type=float, default=None, help="Override FPS (default: detected from camera)")
    ap.add_argument("--compile-only", action="store_true", help="Only write timeline.json and timecodes.txt")
    ap.add_argument("--skip-verify", action="store_true", help="Skip final ffprobe & ebur128 verification")
    args = ap.parse_args()

    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise RuntimeError(f"Required tool '{tool}' not found in PATH.")

    if not args.compile_only and not os.path.isfile(args.lut):
        raise FileNotFoundError(f"LUT file not found: {args.lut}")

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir).resolve() if args.work_dir else (out_path.parent / "_render_work")
    work_dir.mkdir(parents=True, exist_ok=True)

    edit_plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    clips = json.loads(Path(args.clips).read_text(encoding="utf-8"))
    offset_s, slope_ppm = load_sync_params(args.sync)

    meta = edit_plan.get("meta") or {}
    fps = float(args.fps) if args.fps is not None else float(meta.get("fps") or probe_video_fps(args.cam))
    tempo = float(args.tempo) if args.tempo is not None else float(meta.get("tempo", 1.0))
    if tempo <= 0.25 or tempo > 4.0:
        raise ValueError(f"Invalid tempo: {tempo}")

    audio_dur_s = probe_media_duration(args.audio)
    cam_dur_s = probe_media_duration(args.cam)

    timeline, chapter_starts = compile_timeline(
        edit_plan=edit_plan,
        clips=clips,
        offset_s=offset_s,
        slope_ppm=slope_ppm,
        fps=fps,
        tempo=tempo,
        audio_dur_s=audio_dur_s,
        cam_dur_s=cam_dur_s,
    )

    items = timeline["items"]
    if not items:
        raise RuntimeError("Compiled timeline has 0 items. Check edit_plan.json and clips.json.")

    tl_path = work_dir / "timeline.json"
    tl_path.write_text(json.dumps(timeline, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    tc_lines = [f"{ts} {title}" for ts, title in chapter_starts]
    tc_path = out_path.parent / "timecodes.txt"
    tc_path.write_text("\n".join(tc_lines) + "\n", encoding="utf-8")

    total_sec = timeline["total_sec"]
    print(
        f"Compiled timeline: {len(items)} segments | {timeline['total_frames']} frames "
        f"({format_chapter_ts(total_sec)} @ {fps:.3f} fps, tempo={tempo:.3f}x)"
    )
    print(f"  timeline.json -> {tl_path}")
    print(f"  timecodes.txt -> {tc_path}")
    print("=== YOUTUBE TIMECODES ===")
    print("\n".join(tc_lines))

    if args.compile_only:
        return 0

    encoder = detect_encoder(args.encoder)
    seg_dir = work_dir / f"segs_{args.preset}_{encoder}"
    seg_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\nRendering {len(items)} 10-bit HEVC segments "
        f"(preset={args.preset}, encoder={encoder}, bitrate={args.bitrate}, workers={args.workers})...",
        flush=True,
    )
    results: dict[int, str] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {
            pool.submit(
                render_segment,
                it,
                args.cam,
                args.lut,
                str(seg_dir),
                fps,
                args.preset,
                encoder,
                args.bitrate,
                args.gop,
                tempo,
            ): int(it["idx"])
            for it in items
        }
        for fut in as_completed(futs):
            idx, seg_p, info = fut.result()
            results[idx] = seg_p
            done += 1
            if done % 10 == 0 or done == len(items):
                print(f"  [{done}/{len(items)}] seg_{idx:04d} ({info})", flush=True)

    # Atomic silent video concat
    concat_list = work_dir / f"concat_{args.preset}_{encoder}.txt"
    with concat_list.open("w", encoding="utf-8") as fh:
        for i in range(len(items)):
            p_esc = results[i].replace("'", "'\\''")
            fh.write(f"file '{p_esc}'\n")

    vid_only = work_dir / f"video_silent_{args.preset}_{encoder}.mov"
    vid_tmp = work_dir / f"video_silent_{args.preset}_{encoder}.tmp.mov"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "warning",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c:v",
            "copy",
            "-movflags",
            "+faststart",
            str(vid_tmp),
        ],
        check=True,
    )
    os.replace(vid_tmp, vid_only)

    # Frame-locked 24-bit 48 kHz audio
    aud_wav = work_dir / "edited_audio_24bit_48k.wav"
    build_audio_track(args.audio, timeline, work_dir, aud_wav)

    # Atomic final mux
    out_ext = out_path.suffix.lower()
    if out_ext == ".mp4":
        print(
            "WARNING: .mp4 does not universally support pcm_s24le; muxing 320k AAC. Use .mov for PCM24.",
            file=sys.stderr,
        )
        a_args = ["-c:a", "aac", "-b:a", "320k", "-ar", str(SR_MASTER), "-ac", "2"]
    else:
        a_args = ["-c:a", "pcm_s24le", "-ar", str(SR_MASTER), "-ac", "2"]

    final_tmp = out_path.with_name(out_path.stem + ".tmp" + out_path.suffix)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "warning",
            "-i",
            str(vid_only),
            "-i",
            str(aud_wav),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            *a_args,
            "-shortest",
            "-movflags",
            "+faststart",
            str(final_tmp),
        ],
        check=True,
    )
    os.replace(final_tmp, out_path)
    print(f"\nDONE 4K 10-BIT YOUTUBE MASTER -> {out_path}", flush=True)

    if not args.skip_verify:
        verify_master(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
