# talking-head-studio-pipeline

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](requirements.txt)
[![4K 10-bit HEVC SDR](https://img.shields.io/badge/Delivery-4K%2010--bit%20HEVC%20BT.709%20SDR-brightgreen.svg)](docs/CAPTURE_SETUP.md)
[![Audio 48 kHz PCM24](https://img.shields.io/badge/Audio-48%20kHz%2024--bit%20PCM%20%7C%20--13.7%20LUFS-orange.svg)](docs/EDGE_CASES.md)
[![Lint & Hygiene](https://github.com/billyhargroveofficial/talking-head-studio-pipeline/actions/workflows/lint.yml/badge.svg)](.github/workflows/lint.yml)

**Turn raw smartphone 10-bit Apple Log + a 50 cm USB microphone in an untreated room into a broadcast-grade 4K 10-bit SDR YouTube master with close-mic SM7B-style studio voice—with `0.000 s` A/V drift across 39-minute episodes.**

No vocoder "robot" artifacts. No "behind-the-wall" muffled highs. No `atadenoise` cut-edge grain flashes. No accidental YouTube HDR flags. Every DSP constant, Triton kernel, and FFmpeg filter graph in this repository was battle-tested and forensically measured on real 32–39 minute 4K production shoots.

---

## Measured Production Benchmarks

All numbers below come from our real 32–39 minute 4K 10-bit production run (smartphone Camera2 10-bit Apple Log + 50 cm USB condenser mic in an untreated bedroom):

| Metric | Before (Raw Capture) | After (Pipeline Output) | Measured Delta / Verification |
| --- | --- | --- | --- |
| **Wall Temporal Noise (std)** | `0.92` | **`0.32–0.43`** | **−55% to −65%** boiling sensor noise in motion |
| **Face Laplacian Sharpness** | `30.4` | **`50–66`** | **~2× sharper** eyes & beard without sharpening wall grain |
| **Studio Voice Loudness & Floor** | Untreated room, 50 cm USB mic | **`-13.7 LUFS`**, **`LRA 2.6 LU`**, **`Peak -2.1 dBFS`**, pause floor **`-120 dBFS`** | Broadcast-ready close-mic vocal velvet, zero vocoder coloration |
| **Fused Triton CUDA Mamba Scan** *(vs. official HF Space NVIDIA RE-USE)* | Pure PyTorch fallback: `270 s` / 12 s chunk (VRAM spill) | **`~6 s` / 12 s chunk (~2× realtime on RTX 3080 Ti)** | **~45× speedup**, Pearson **`corr = 0.99935`**, **`0.000 ms`** sample drift |
| **End-to-End A/V Sync** | Multi-clock camera + external USB mic | **`0.000 s` drift across 39 minutes** | Bit-pure `1.0×` direct PCM sample slicing + 12 ms cosine crossfades |
| **YouTube Delivery Master** | Raw 10-bit BT.2020 Full Range Log | **`3840×2160` 10-bit `HEVC Main 10 (hvc1)` `BT.709` SDR (`60–75 Mbps`) + `24-bit / 48 kHz PCM` `.mov`** | Triggers YouTube 4K `VP9`/`AV1` tier + clean 1-generation `PCM → Opus` |

---

## End-to-End Architecture

```text
  [Smartphone 4K 10-bit Apple Log]          [50 cm USB Mic (48 kHz / 24-bit PCM)]
     (BT.2020 Full Range, 25 fps)                   (Untreated Room, Raw)
                  |                                           |
                  +-------------------+   +-------------------+
                                      |   |
                                      v   v
  +===========================================================================+
  | STAGE 1: SYNC & PHRASE-SAFE VAD AUTO-EDIT  (edit/)                        |
  |  • Multi-window FFT cross-correlation sync (0.000 s drift over 39 min)    |
  |  • Silero VAD + Whisper / MLX Whisper word-timestamp clip segmentation    |
  |  • Bit-pure 1.0x PCM sample slicing + 12 ms raised-cosine crossfades      |
  +===========================================================================+
                  |                                           |
                  | (Frame-locked cut list)                   v
                  |         +=================================================+
                  |         | STAGE 2: 3-STAGE AI + DSP STUDIO VOICE (audio/) |
                  |         |  1. NVIDIA NemotronLabs RE-USE (48 kHz CUDA)    |
                  |         |     └─ Custom fused @triton.jit Mamba scan      |
                  |         |  2. DeepFilterNet3 (48 kHz chunked CPU/GPU)     |
                  |         |  3. W3 Surgical Master (48 kHz):                |
                  |         |     • 40 ms delayed tail-only dereverb          |
                  |         |     • Surgical room EQ + soft serial LA-2A/1176 |
                  |         |     • Warm tube/chest velvet (air_blend = 0)    |
                  |         |     • Class-balanced 2049-tap 1/3-oct match     |
                  |         |     • Calibrated de-esser + 8–16 kHz tail clean |
                  |         |     • -13.8 LUFS + 4x C1 soft-clip (-2.0 dBFS)  |
                  |         +=================================================+
                  |                                           |
                  +-------------------+   +-------------------+
                                      |   |
                                      v   v
  +===========================================================================+
  | STAGE 3: 10-BIT LOG DENOISE + LUT + 4K YOUTUBE MASTER  (video/)           |
  |  • 5-frame temporal lead-in & trim (eliminates cut-edge noise flash)      |
  |  • Pre-LUT 2-stage denoise: full-frame atadenoise + shadow-masked hqdn3d  |
  |  • 10-bit 3D LUT (luts/02F_AliveSkin_Cinema.cube) + luma-safe crispness   |
  |  • Native 1:1 4K framing + explicit BT.709 SDR tv-range VUI metadata      |
  |  • Output: 4K 10-bit HEVC Main 10 (hvc1, 60–75 Mbps) + 24-bit PCM .mov    |
  +===========================================================================+
                                      |
                                      v
  +===========================================================================+
  | STAGE 4: HONEST BEFORE/AFTER BREAKDOWN SHOWREELS  (video/ & scripts/)     |
  |  • Active-speech-RMS loudness-matched A/B audio toggle                    |
  |  • Synchronized split/before-after 4K cards + Unicode glyph verification  |
  +===========================================================================+
```

---

## Quickstart

### Prerequisites

- **FFmpeg ≥ 6.1** & `ffprobe` (compiled with `hevc_videotoolbox`, `hevc_nvenc`, or `libx265`, plus `atadenoise`, `hqdn3d`, and `lut3d`)
- **Python 3.11+**
- Optional CUDA GPU (Linux or Windows) for Stage 1 `NVIDIA NemotronLabs RE-USE` with the fused `@triton.jit` Mamba kernel

```bash
git clone https://github.com/billyhargroveofficial/talking-head-studio-pipeline.git
cd talking-head-studio-pipeline

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

See [`requirements.txt`](requirements.txt) for optional Stage 1 (CUDA + Triton + `mamba-ssm`), Stage 2 (`DeepFilterNet3`), and ASR (`mlx-whisper` / `faster-whisper`) installs.

---

### Stage 1 — Sync & VAD Auto-Edit

Align camera scratch audio to your external 48 kHz studio microphone via multi-window FFT cross-correlation, then generate phrase-safe VAD + ASR cut segments:

```bash
# 1a. Measure sample-accurate offset & clock drift between camera and USB mic
python3 edit/sync_av.py \
  --cam work/camera_log10.mp4 \
  --mic work/mic_raw_48k.wav \
  -o work/sync.json

# 1b. Transcribe + compute phrase-safe speech segments (zero clipped word tails)
python3 edit/vad_transcribe_clips.py \
  --audio work/mic_raw_48k.wav \
  --out-dir work/timeline \
  --fps 25
```

> **Why zero `atempo`?** Timeline audio is sliced at bit-pure `1.0×` in 48 kHz PCM sample space with 12 ms raised-cosine crossfades rather than FFmpeg `atempo` WSOLA stretching—eliminating granular vocal artifacts and holding `0.000 s` drift across 39-minute takes. See [`docs/EDGE_CASES.md#6`](docs/EDGE_CASES.md#6-atempo-phasegrain-artifacts-on-mastered-vocal-velvet--bit-pure-10x-direct-sample-slicing--12-ms-cosine-crossfades).

---

### Stage 2 — 3-Stage AI + Surgical DSP Studio Voice

Run the full 48 kHz restoration chain (`NemotronLabs RE-USE` → `DeepFilterNet3` → `W3 Surgical Master`) in one command, either locally on a CUDA GPU or with SSH GPU offload:

```bash
# All-in-one wrapper (local CUDA GPU)
./audio/run_voice_pipeline.sh \
  work/mic_raw_48k.wav \
  work/voice_master_48k.wav \
  --repo-dir /path/to/NVIDIA-NemotronLabs-RE-USE
```

Or run each stage independently for rapid iteration:

```bash
# 2a. Stage 1: NVIDIA NemotronLabs RE-USE (48 kHz CUDA + fused @triton.jit Mamba scan)
python3 audio/nemotron_reuse_triton.py \
  work/mic_raw_48k.wav \
  work/stage1_reuse_48k.wav \
  --repo-dir /path/to/NVIDIA-NemotronLabs-RE-USE \
  --chunk-s 12.0 --overlap-s 1.5

# 2b. Stage 2: DeepFilterNet3 (48 kHz chunked overlap-add, post_filter=False)
python3 audio/deepfilternet3_chunked.py \
  work/stage1_reuse_48k.wav \
  work/stage2_df3_48k.wav \
  --chunk-s 120.0 --overlap-s 2.0

# 2c. Stage 3: W3 Surgical Master (48 kHz, SM7B-style class-balanced target)
python3 audio/w3_surgical_master.py \
  work/stage2_df3_48k.wav \
  work/voice_master_48k.wav \
  --ref-spectra assets/sm7b_vocal_target_48k.npz \
  --target-lufs -13.8
```

Want to match your own favorite close-mic vocal reference? Build a custom `.npz` class-balanced spectral profile (`vowels 250–2500 Hz` + `consonants 3.5–12 kHz`) from any clean 48 kHz recording:

```bash
python3 audio/build_spectral_target.py \
  work/my_reference_mic_48k.wav \
  assets/my_custom_target_48k.npz
```

---

### Stage 3 — 10-bit Log Denoise + LUT + 4K YouTube Master

Apply pre-LUT 2-stage temporal + shadow-masked spatial denoising, the 10-bit Log → BT.709 `.cube` LUT (`luts/02F_AliveSkin_Cinema.cube`), explicit SDR Rec.709 VUI signaling, and mux your lossless 24-bit mastered voice into a YouTube-ready `.mov`:

```bash
# Option A: Full VAD-edited timeline render (parallel segment workers, 5-frame atadenoise lead-in,
#           bit-pure 1.0x direct PCM slicing + 12 ms cosine crossfades, auto ffprobe/ebur128 check)
python3 edit/render_timeline.py \
  --plan work/timeline/edit_plan.json \
  --clips work/timeline/clips.json \
  --sync work/sync.json \
  --cam work/camera_log10.mp4 \
  --audio work/voice_master_48k.wav \
  -o output/episode_4k10_master.mov \
  --preset crisp \
  --bitrate 75M \
  --gop 50

# Option B: Single continuous clip / test grading pass
./video/grade_10bit_youtube.sh \
  -i work/camera_log10.mp4 \
  -o output/clip_4k10_master.mov \
  --audio work/voice_master_48k.wav \
  --lut luts/02F_AliveSkin_Cinema.cube \
  --preset crisp \
  --encoder auto \
  --bitrate 75M \
  --gop 50
```

Supports `--encoder videotoolbox` (Apple Silicon), `--encoder nvenc` (NVIDIA 10-bit HEVC), and `--encoder x265` (software fallback). Every render stamps `yuv420p10le`, `hvc1`, `bt709` primaries/TRC/matrix, `tv` range, and `pcm_s24le` audio.

---

### Stage 4 — Honest Before/After Breakdown Showreels

Generate side-by-side or A/B breakdown reels to audit noise reduction, sharpness, color grade, and vocal restoration honestly:

- **Active-speech-RMS loudness matching:** Raw microphone audio and mastered vocal audio are normalized strictly over identical VAD-active speech frames (preventing the classic "+12 dB louder sounds better" illusion and fixing mono/stereo `3 dB` downmix traps).
- **Automated Unicode glyph validation:** Every title/overlay string is checked against the font's Unicode coverage before rendering so non-Latin scripts never render as `□□□` tofu boxes.

See the breakdown utilities in `video/` and `scripts/` (and [`docs/EDGE_CASES.md#12`](docs/EDGE_CASES.md#12-dishonest-ab-audio-comparisons--latin-only-font-glyph-boxes---active-rms-loudness-matching--unicode-glyph-check)).

---

## Documentation & Engineering Guides

- **[`docs/EDGE_CASES.md`](docs/EDGE_CASES.md)** — Deep postmortem of all **12 production edge cases** solved during real 40-minute 4K shoots (symptom, root cause, measured impact, and exact fix).
- **[`docs/CAPTURE_SETUP.md`](docs/CAPTURE_SETUP.md)** — Field capture & publishing guide: 10-bit Apple Log on Android (Camera2 ISP bypass, BT.2020 Full Range, 25 fps shutter lock), practical warm lighting, 50 cm USB mic gain staging, and YouTube Studio verification checklist.

---

## Repository Structure

```text
talking-head-studio-pipeline/
├── audio/
│   ├── nemotron_reuse_triton.py    # Stage 1: NVIDIA RE-USE + fused @triton.jit Mamba scan
│   ├── deepfilternet3_chunked.py   # Stage 2: 48 kHz overlap-add DeepFilterNet3 denoiser
│   ├── w3_surgical_master.py       # Stage 3: Surgical room EQ, 40 ms tail control, SM7B master
│   ├── build_spectral_target.py    # Build custom class-balanced 1/3-oct vocal target .npz
│   └── run_voice_pipeline.sh       # End-to-end 3-stage voice wrapper (local or SSH GPU offload)
├── edit/
│   ├── sync_av.py                  # Multi-window FFT cross-correlation A/V sync
│   ├── vad_transcribe_clips.py     # Silero VAD + Whisper phrase-safe auto-edit segmentation
│   └── render_timeline.py          # Parallel 4K 10-bit timeline renderer (5-frame lead-in + PCM24)
├── video/
│   └── grade_10bit_youtube.sh      # Pre-LUT 2-stage denoise + 10-bit LUT + 4K HEVC/PCM24 .mov
├── assets/
│   └── sm7b_vocal_target_48k.npz   # Frozen class-balanced 48 kHz studio vocal spectral target
├── luts/
│   └── 02F_AliveSkin_Cinema.cube   # 10-bit Apple Log -> BT.709 SDR cinema LUT
├── docs/
│   ├── EDGE_CASES.md               # 12 production postmortems with measured acoustic/video data
│   └── CAPTURE_SETUP.md            # Camera2 Log, lighting, 50 cm mic & YouTube checklist
├── .github/workflows/lint.yml      # Python compile, Bash syntax & privacy/secret hygiene CI
├── requirements.txt
└── LICENSE
```

---

## Attribution & Upstream Credits

This pipeline orchestrates and builds upon outstanding open-source research and media tooling:

- **NVIDIA NemotronLabs RE-USE** — 48 kHz neural speech restoration & dereverberation architecture (NVIDIA / Hugging Face).
- **DeepFilterNet3** — Low-complexity 48 kHz deep-filtering noise suppression (`Rikorose/DeepFilterNet`).
- **Silero VAD** — Lightweight ONNX voice activity detection (`snakers4/silero-vad`).
- **OpenAI Whisper & MLX Whisper** — Word-level ASR transcription for phrase-safe jump cuts (`openai/whisper`, `ml-explore/mlx-examples`).
- **FFmpeg** — 10-bit video filtering (`atadenoise`, `hqdn3d`, `lut3d`), hardware HEVC Main 10 encoding, and EBU R128 loudness metering.
- **OpenAI Triton** — GPU kernel compiler powering our fused `@triton.jit` Mamba selective scan kernel.

---

## License

Released under the [MIT License](LICENSE) © 2026 `billyhargroveofficial`. Upstream model weights and third-party libraries remain subject to their respective licenses.
