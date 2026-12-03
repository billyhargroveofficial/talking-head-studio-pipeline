#!/usr/bin/env python3
"""Phrase-safe automatic pause trimmer & word-level transcriber.

Combines Silero VAD (frame-accurate speech probability) with word-level Whisper
transcription (`mlx-whisper` on Apple Silicon or `faster-whisper` on CPU/CUDA)
to slice a long talking-head take into clean, phrase-safe clips without clipping
soft consonant onsets/offsets.

Outputs:
    - clips.json      : Machine-readable clips with word-level timestamps
    - clips.txt       : Human-readable transcript index with clip IDs & durations
    - edit_plan.json  : Editable keep-all plan (drop stumbles by clip_id, add
                        trim_start_word / trim_end_word, or split into chapters)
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
from typing import Any

import numpy as np
import soundfile as sf


SR_16K = 16000
VAD_WINDOW_SAMPLES = 512  # 32 ms at 16 kHz (required by Silero VAD v5)


def decode_to_16k_mono(input_path: str, wav_out: str) -> tuple[np.ndarray, int]:
    """Decode any audio/video file to 16 kHz mono WAV and load as float32."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found in PATH.")
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        input_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SR_16K),
        "-c:a",
        "pcm_s16le",
        wav_out,
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed decoding '{input_path}': {err}")

    audio, sr = sf.read(wav_out, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio, sr


def compute_silero_vad_probs(audio_16k: np.ndarray) -> np.ndarray:
    """Compute per-frame (32 ms hop) Silero VAD speech probabilities in [0, 1].

    Tries `silero_vad` pip package first, then `torch.hub`, and falls back to an
    adaptive energy VAD with a clear warning if PyTorch is unavailable.
    """
    n_frames = len(audio_16k) // VAD_WINDOW_SAMPLES
    if n_frames == 0:
        return np.zeros(1, dtype=np.float32)

    try:
        import torch

        model = None
        try:
            from silero_vad import load_silero_vad

            model = load_silero_vad()
        except ImportError:
            model, _ = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                trust_repo=True,
                verbose=False,
            )

        model.eval()
        if hasattr(model, "reset_states"):
            model.reset_states()

        probs = np.zeros(n_frames, dtype=np.float32)
        trimmed = audio_16k[: n_frames * VAD_WINDOW_SAMPLES]
        tensor = torch.from_numpy(trimmed)
        with torch.no_grad():
            for i in range(n_frames):
                chunk = tensor[i * VAD_WINDOW_SAMPLES : (i + 1) * VAD_WINDOW_SAMPLES]
                probs[i] = float(model(chunk, SR_16K).item())
        return probs
    except Exception as exc:
        print(
            f"WARNING: Silero VAD unavailable ({exc}); falling back to adaptive energy VAD. "
            "Install `pip install torch silero-vad` for neural VAD.",
            file=sys.stderr,
        )
        frames = audio_16k[: n_frames * VAD_WINDOW_SAMPLES].reshape(n_frames, VAD_WINDOW_SAMPLES)
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        noise_floor = float(np.percentile(rms, 15))
        speech_ref = float(np.percentile(rms, 85))
        span = max(speech_ref - noise_floor, 1e-4)
        return np.clip((rms - noise_floor * 1.8) / (span * 0.45), 0.0, 1.0).astype(np.float32)


def detect_backend(requested: str) -> str:
    """Resolve ASR backend ('mlx' or 'faster-whisper')."""
    if requested != "auto":
        return requested
    try:
        import mlx_whisper  # noqa: F401

        return "mlx"
    except ImportError:
        pass
    try:
        import faster_whisper  # noqa: F401

        return "faster-whisper"
    except ImportError:
        pass
    raise RuntimeError(
        "No supported Whisper backend found. Install either:\n"
        "  - Apple Silicon: pip install mlx-whisper\n"
        "  - CPU / CUDA:    pip install faster-whisper"
    )


def transcribe_words(
    wav_16k_path: str,
    backend: str,
    model_name: str | None,
    language: str,
    initial_prompt: str | None,
) -> tuple[list[dict[str, Any]], str]:
    """Run word-level Whisper transcription and return normalized word records."""
    lang_arg = None if language == "auto" else language
    words: list[dict[str, Any]] = []
    detected_lang = language

    if backend == "mlx":
        try:
            import mlx_whisper
        except ImportError as exc:
            raise RuntimeError("Backend 'mlx' requires `pip install mlx-whisper`.") from exc

        repo = model_name or "mlx-community/whisper-large-v3-turbo"
        kwargs: dict[str, Any] = {
            "path_or_hf_repo": repo,
            "word_timestamps": True,
            "condition_on_previous_text": False,
        }
        if lang_arg is not None:
            kwargs["language"] = lang_arg
        if initial_prompt:
            kwargs["initial_prompt"] = initial_prompt

        res = mlx_whisper.transcribe(wav_16k_path, **kwargs)
        detected_lang = str(res.get("language") or language)
        for seg_idx, seg in enumerate(res.get("segments") or []):
            for w in seg.get("words") or []:
                token = str(w.get("word", "")).strip()
                if not token:
                    continue
                ws = float(w.get("start", seg.get("start", 0.0)))
                we = float(w.get("end", max(ws + 0.04, seg.get("end", ws + 0.04))))
                if we < ws:
                    we = ws + 0.04
                words.append(
                    {
                        "w": token,
                        "s": round(ws, 3),
                        "e": round(we, 3),
                        "p": round(float(w.get("probability", 1.0)), 3),
                        "seg": seg_idx,
                    }
                )

    elif backend == "faster-whisper":
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError("Backend 'faster-whisper' requires `pip install faster-whisper`.") from exc

        model_id = model_name or "large-v3-turbo"
        device = "auto"
        compute_type = "auto"
        try:
            import torch

            if torch.cuda.is_available():
                device = "cuda"
                compute_type = "float16"
            else:
                device = "cpu"
                compute_type = "int8"
        except ImportError:
            device = "cpu"
            compute_type = "int8"

        model = WhisperModel(model_id, device=device, compute_type=compute_type)
        segments, info = model.transcribe(
            wav_16k_path,
            language=lang_arg,
            word_timestamps=True,
            condition_on_previous_text=False,
            initial_prompt=initial_prompt or None,
            vad_filter=False,  # We apply our own consonant-safe Silero VAD envelope
        )
        detected_lang = str(getattr(info, "language", language) or language)
        for seg_idx, seg in enumerate(segments):
            for w in getattr(seg, "words", None) or []:
                token = str(getattr(w, "word", "")).strip()
                if not token:
                    continue
                ws = float(getattr(w, "start", seg.start))
                we = float(getattr(w, "end", max(ws + 0.04, seg.end)))
                if we < ws:
                    we = ws + 0.04
                words.append(
                    {
                        "w": token,
                        "s": round(ws, 3),
                        "e": round(we, 3),
                        "p": round(float(getattr(w, "probability", 1.0)), 3),
                        "seg": seg_idx,
                    }
                )
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    words.sort(key=lambda item: (item["s"], item["e"]))
    return words, detected_lang


def compute_rms_envelope(audio_16k: np.ndarray, hop_ms: float = 10.0) -> tuple[np.ndarray, float]:
    """Compute 10 ms RMS energy envelope for consonant-safe boundary refinement."""
    hop = max(1, int(round(SR_16K * hop_ms / 1000.0)))
    n_frames = len(audio_16k) // hop
    if n_frames == 0:
        return np.zeros(1, dtype=np.float32), hop / float(SR_16K)
    frames = audio_16k[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    return rms, hop / float(SR_16K)


def refine_consonant_edges(
    start_s: float,
    end_s: float,
    min_bound_s: float,
    max_bound_s: float,
    rms_env: np.ndarray,
    rms_hop_s: float,
    vad_probs: np.ndarray,
    vad_threshold: float,
    pad_pre: float,
    pad_post: float,
) -> tuple[float, float]:
    """Protect soft consonant onsets/offsets (e.g. s/sh/f/p/t/k) at clip edges.

    Starts from [start_s - pad_pre, end_s + pad_post] and walks outward up to an
    extra 120 ms (pre) / 140 ms (post) if the local energy or VAD probability is
    still elevated above silence floor, while strictly respecting neighbor bounds.
    """
    vad_hop_s = VAD_WINDOW_SAMPLES / float(SR_16K)
    i0 = max(0, int(start_s / rms_hop_s))
    i1 = min(len(rms_env), max(i0 + 1, int(end_s / rms_hop_s)))
    clip_ref_rms = float(np.percentile(rms_env[i0:i1], 80)) if i1 > i0 else 0.05
    # -36 dB relative to active speech (~0.016x) catches soft fricatives & plosive bursts
    energy_thr = max(clip_ref_rms * 0.016, 0.0025)

    # Pre-edge: walk earlier while speech/consonant tail is still active
    s = max(min_bound_s, start_s - pad_pre)
    max_extra_pre = max(min_bound_s, s - 0.12)
    while s > max_extra_pre:
        r_idx = min(len(rms_env) - 1, max(0, int(s / rms_hop_s)))
        v_idx = min(len(vad_probs) - 1, max(0, int(s / vad_hop_s)))
        if rms_env[r_idx] > energy_thr or vad_probs[v_idx] > vad_threshold * 0.65:
            s = max(max_extra_pre, s - rms_hop_s)
        else:
            break

    # Post-edge: walk later while trailing consonant/release is still active
    e = min(max_bound_s, end_s + pad_post)
    max_extra_post = min(max_bound_s, e + 0.14)
    while e < max_extra_post:
        r_idx = min(len(rms_env) - 1, max(0, int(e / rms_hop_s)))
        v_idx = min(len(vad_probs) - 1, max(0, int(e / vad_hop_s)))
        if rms_env[r_idx] > energy_thr or vad_probs[v_idx] > vad_threshold * 0.65:
            e = min(max_extra_post, e + rms_hop_s)
        else:
            break

    if e <= s + 0.05:
        e = min(max_bound_s, s + 0.15)
    return round(s, 3), round(e, 3)


def build_phrase_safe_clips(
    words: list[dict[str, Any]],
    audio_16k: np.ndarray,
    vad_probs: np.ndarray,
    min_pause: float,
    pad_pre: float,
    pad_post: float,
    vad_threshold: float,
) -> list[dict[str, Any]]:
    """Group words into phrase-safe clips split only on verified real pauses."""
    dur_s = len(audio_16k) / float(SR_16K)
    vad_hop_s = VAD_WINDOW_SAMPLES / float(SR_16K)
    rms_env, rms_hop_s = compute_rms_envelope(audio_16k, hop_ms=10.0)

    if not words:
        return []

    groups: list[list[dict[str, Any]]] = [[words[0]]]
    for prev_w, cur_w in zip(words, words[1:]):
        gap = cur_w["s"] - prev_w["e"]
        should_split = False
        if gap >= min_pause:
            # Verify the middle of the gap is truly silent according to Silero VAD
            mid_a = prev_w["e"] + min(0.10, gap * 0.25)
            mid_b = cur_w["s"] - min(0.08, gap * 0.25)
            va = max(0, int(mid_a / vad_hop_s))
            vb = min(len(vad_probs), max(va + 1, int(mid_b / vad_hop_s)))
            gap_probs = vad_probs[va:vb]
            silent_ratio = float(np.mean(gap_probs < vad_threshold)) if len(gap_probs) > 0 else 1.0
            if silent_ratio >= 0.65 or gap >= min_pause * 1.8:
                should_split = True

        if should_split:
            groups.append([cur_w])
        else:
            groups[-1].append(cur_w)

    clips: list[dict[str, Any]] = []
    for idx, grp in enumerate(groups):
        raw_s = grp[0]["s"]
        raw_e = grp[-1]["e"]
        prev_end = groups[idx - 1][-1]["e"] if idx > 0 else 0.0
        next_start = groups[idx + 1][0]["s"] if idx + 1 < len(groups) else dur_s

        # Never encroach past midpoint into an adjacent phrase
        min_bound = max(0.0, (prev_end + raw_s) * 0.5) if idx > 0 else 0.0
        max_bound = min(dur_s, (raw_e + next_start) * 0.5) if idx + 1 < len(groups) else dur_s

        s, e = refine_consonant_edges(
            start_s=raw_s,
            end_s=raw_e,
            min_bound_s=min_bound,
            max_bound_s=max_bound,
            rms_env=rms_env,
            rms_hop_s=rms_hop_s,
            vad_probs=vad_probs,
            vad_threshold=vad_threshold,
            pad_pre=pad_pre,
            pad_post=pad_post,
        )

        # Ensure strict monotonic non-overlapping boundaries with previous clip
        if clips and s < clips[-1]["e"]:
            mid = round((clips[-1]["e"] + s) * 0.5, 3)
            clips[-1]["e"] = mid
            clips[-1]["dur"] = round(clips[-1]["e"] - clips[-1]["s"], 3)
            s = mid

        text = " ".join(w["w"] for w in grp).strip()
        clips.append(
            {
                "id": idx,
                "s": s,
                "e": e,
                "dur": round(e - s, 3),
                "text": text,
                "words": grp,
            }
        )
    return clips


def format_ts(seconds: float) -> str:
    mm = int(seconds // 60)
    ss = seconds - mm * 60
    return f"{mm:02d}:{ss:05.2f}"


def write_outputs(
    clips: list[dict[str, Any]],
    out_dir: Path,
    source_audio: str,
    language: str,
    fps: float,
) -> None:
    """Write clips.json, clips.txt, and default keep-all edit_plan.json."""
    out_dir.mkdir(parents=True, exist_ok=True)

    clips_json_path = out_dir / "clips.json"
    clips_json_path.write_text(
        json.dumps(clips, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        f"[{c['id']:03d}] {format_ts(c['s'])}-{c['dur']:5.1f}s | {c['text']}"
        for c in clips
    ]
    clips_txt_path = out_dir / "clips.txt"
    clips_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Default keep-all edit plan ready for direct render OR manual trimming/chapters
    plan_clips = []
    for c in clips:
        preview = c["text"] if len(c["text"]) <= 90 else c["text"][:87] + "..."
        plan_clips.append(
            {
                "clip_id": c["id"],
                "text_preview": preview,
            }
        )

    edit_plan = {
        "meta": {
            "fps": fps,
            "tempo": 1.0,
            "source_audio": os.path.basename(source_audio),
            "language": language,
            "notes": (
                "Default keep-all edit plan. Remove entries to drop stumbles/repeats, "
                "add optional 'trim_start_word' / 'trim_end_word' for mid-clip cuts, "
                "and split clips into multiple 'chapters' for automatic YouTube timecodes."
            ),
        },
        "chapters": [
            {
                "num": 1,
                "title": "Main",
                "clips": plan_clips,
            }
        ],
    }
    plan_path = out_dir / "edit_plan.json"
    plan_path.write_text(
        json.dumps(edit_plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    total_speech = sum(c["dur"] for c in clips)
    print(f"Wrote {len(clips)} phrase-safe clips ({total_speech / 60:.2f} min kept):")
    print(f"  - {clips_json_path}")
    print(f"  - {clips_txt_path}")
    print(f"  - {plan_path}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Phrase-safe Silero VAD + word-level Whisper pause trimmer & transcriber."
    )
    ap.add_argument("--audio", required=True, help="Mastered or raw microphone audio/video file")
    ap.add_argument("--out-dir", default="timeline", help="Output directory (default: timeline)")
    ap.add_argument(
        "--backend",
        choices=["auto", "mlx", "faster-whisper"],
        default="auto",
        help="Whisper backend: auto (default) | mlx | faster-whisper",
    )
    ap.add_argument(
        "--model",
        default=None,
        help="Optional Whisper model ID (defaults: mlx-community/whisper-large-v3-turbo or large-v3-turbo)",
    )
    ap.add_argument(
        "--language",
        default="auto",
        help="Spoken language code (e.g. ru, en, auto; default: auto)",
    )
    ap.add_argument(
        "--initial-prompt",
        default=None,
        help="Optional domain glossary / prompt to improve technical term recognition",
    )
    ap.add_argument(
        "--min-pause",
        type=float,
        default=0.55,
        help="Minimum silence duration in seconds to split clips (default: 0.55)",
    )
    ap.add_argument(
        "--pad-pre",
        type=float,
        default=0.08,
        help="Minimum pre-speech safety padding in seconds (default: 0.08)",
    )
    ap.add_argument(
        "--pad-post",
        type=float,
        default=0.12,
        help="Minimum post-speech safety padding in seconds (default: 0.12)",
    )
    ap.add_argument(
        "--vad-threshold",
        type=float,
        default=0.40,
        help="Silero VAD speech probability threshold (default: 0.40)",
    )
    ap.add_argument(
        "--fps",
        type=float,
        default=25.0,
        help="Target timeline FPS recorded in edit_plan.json (default: 25)",
    )
    args = ap.parse_args()

    backend = detect_backend(args.backend)
    out_dir = Path(args.out_dir)

    with tempfile.TemporaryDirectory(prefix="vad_transcribe_") as tmpdir:
        wav_16k = os.path.join(tmpdir, "audio_16k.wav")
        print(f"[1/3] Decoding to 16 kHz mono WAV...", flush=True)
        audio_16k, _ = decode_to_16k_mono(args.audio, wav_16k)
        raw_dur = len(audio_16k) / float(SR_16K)
        print(f"      Duration: {raw_dur / 60:.2f} min ({raw_dur:.1f}s)", flush=True)

        print(f"[2/3] Running Silero VAD...", flush=True)
        vad_probs = compute_silero_vad_probs(audio_16k)

        print(f"[3/3] Transcribing with Whisper ({backend}, language={args.language})...", flush=True)
        words, detected_lang = transcribe_words(
            wav_16k_path=wav_16k,
            backend=backend,
            model_name=args.model,
            language=args.language,
            initial_prompt=args.initial_prompt,
        )
        print(f"      Recognized {len(words)} words (language={detected_lang})", flush=True)

    clips = build_phrase_safe_clips(
        words=words,
        audio_16k=audio_16k,
        vad_probs=vad_probs,
        min_pause=args.min_pause,
        pad_pre=args.pad_pre,
        pad_post=args.pad_post,
        vad_threshold=args.vad_threshold,
    )

    write_outputs(
        clips=clips,
        out_dir=out_dir,
        source_audio=args.audio,
        language=detected_lang,
        fps=args.fps,
    )
    if raw_dur > 0:
        kept_dur = sum(c["dur"] for c in clips)
        saved_pct = max(0.0, (1.0 - kept_dur / raw_dur) * 100.0)
        print(f"      Dead-air trimmed: {raw_dur - kept_dur:.1f}s ({saved_pct:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
