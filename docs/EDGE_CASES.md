# Engineering Postmortem: 12 Production Edge Cases Solved in Real 4K Talking-Head Shoots

Every fix documented below came from real 32–40 minute 4K 10-bit talking-head production runs—not synthetic 5-second toy clips. Each entry records the **symptom**, **root cause**, **measured impact**, and **exact fix** implemented in this pipeline.

---

## Table of Contents

1. [`atadenoise` Cut-Edge Noise Flicker → 5-Frame Temporal Lead-In & Trim](#1-atadenoise-cut-edge-noise-flicker--5-frame-temporal-lead-in--trim)
2. [Raw 10-bit Log Noise + `hevc_videotoolbox` SAO Smearing → 2-Stage Temporal + Shadow-Masked `hqdn3d` Before LUT](#2-raw-10-bit-log-noise--hevc_videotoolbox-sao-smearing--2-stage-temporal--shadow-masked-hqdn3d-before-lut)
3. [113% `CU` Digital Zooms Softening 4K & Magnifying ISO Grain → Native 1:1 4K Framing](#3-113-cu-digital-zooms-softening-4k--magnifying-iso-grain--native-11-4k-framing)
4. [10-bit SDR vs. Accidental YouTube HDR Signaling → Explicit `bt709` Primaries/TRC/Matrix + `tv` Range](#4-10-bit-sdr-vs-accidental-youtube-hdr-signaling--explicit-bt709-primariestrcmatrix--tv-range)
5. [YouTube 4K VP9/AV1 Bitrate Tier + 1-Generation Opus via Lossless 24-bit PCM `.mov`](#5-youtube-4k-vp9av1-bitrate-tier--1-generation-opus-via-lossless-24-bit-pcm-mov)
6. [`atempo` Phase/Grain Artifacts on Mastered Vocal Velvet → Bit-Pure `1.0x` Direct Sample Slicing + 12 ms Cosine Crossfades](#6-atempo-phasegrain-artifacts-on-mastered-vocal-velvet--bit-pure-10x-direct-sample-slicing--12-ms-cosine-crossfades)
7. [Windows `mamba_ssm` Missing `selective_scan_cuda` (VRAM Spill & 4.5 min/chunk) → Custom Fused `@triton.jit` Selective Scan Kernel](#7-windows-mamba_ssm-missing-selective_scan_cuda-vram-spill--45-minchunk--custom-fused-tritonjit-selective-scan-kernel)
8. [`0 ms` Subband Envelope Dereverb Cutting Steady Vowels (`-5.59 dB`) → `40 ms` Delayed Tail-Only Dereverb](#8-0-ms-subband-envelope-dereverb-cutting-steady-vowels--559-db--40-ms-delayed-tail-only-dereverb)
9. [`2.2 kHz` 2-Band Crossover / Upward AGC Destroying Cohesive Vocal Velvet → Single-Band Cohesive Surgical Mastering](#9-22-khz-2-band-crossover--upward-agc-destroying-cohesive-vocal-velvet--single-band-cohesive-surgical-mastering)
10. [Dead Split-Band De-Esser (`-26 dB` Threshold) & `8–16 kHz` Post-Stop Hiss Tails → Calibrated De-Esser + Post-Stop Tail Cleaner](#10-dead-split-band-de-esser--26-db-threshold--816-khz-post-stop-hiss-tails--calibrated-de-esser--post-stop-tail-cleaner)
11. [`aufr33_aggr` Redundancy After `DeepFilterNet3` (`corr = 0.9999974`, `-52.8 dB` Residual) → Pure 48 kHz 2-Neural-Stage Stack](#11-aufr33_aggr-redundancy-after-deepfilternet3-corr--09999974--528-db-residual--pure-48-khz-2-neural-stage-stack)
12. [Dishonest A/B Audio Comparisons & Latin-Only Font Glyph Boxes (`□□□`) → Active-RMS Loudness Matching & Unicode Glyph Check](#12-dishonest-ab-audio-comparisons--latin-only-font-glyph-boxes---active-rms-loudness-matching--unicode-glyph-check)

---

## 1. `atadenoise` Cut-Edge Noise Flicker → 5-Frame Temporal Lead-In & Trim

- **Symptom:** Right after every jump cut in a VAD auto-edited talking-head timeline, the first 2–4 frames flash with raw sensor grain before suddenly snapping clean on frame 5. On static painted walls behind the speaker, every cut creates a distracting "noise pop."
- **Root Cause:** FFmpeg's `atadenoise` (Adaptive Temporal Averaging Denoiser) builds its running temporal average across a window of neighboring frames. When each cut segment is trimmed *before* filtering, frame `0` has zero preceding history, so the temporal filter averages a tiny fraction of its nominal window and lets raw shot noise leak straight through.
- **Measured Impact:** Wall temporal standard deviation jumps from steady-state **`0.32–0.43`** back toward raw **`0.92`** on the opening frames of every edit cut—repeating dozens or hundreds of times across a 30–40 minute video.
- **Exact Fix:** Extend each segment's decode start earlier by **5 lead-in frames** (`0.20 s` at `25 fps`, clamped at `0.0 s` for the start of the recording) before feeding `atadenoise`, then drop exactly those 5 warm-up frames *after* temporal denoising (`trim=start_frame=5,setpts=PTS-STARTPTS`). Every edit cut now starts on a fully converged temporal buffer with zero grain flash.

---

## 2. Raw 10-bit Log Noise + `hevc_videotoolbox` SAO Smearing → 2-Stage Temporal + Shadow-Masked `hqdn3d` Before LUT

- **Symptom:** Grading raw smartphone 10-bit Apple Log straight through a Rec.709 `.cube` LUT turns subtle dark-wall sensor noise into boiling macro-blocks. Conversely, turning up global spatial denoising or letting hardware `hevc_videotoolbox` lean on aggressive Sample Adaptive Offset (SAO) smears eyes, skin pores, and beard texture into wax.
- **Root Cause:** Log transfer curves pack deep shadows into narrow code-value regions that get steeply stretched when converted to BT.709 display gamma. Once stretched by the LUT, shadow noise has higher contrast and blends into real midtone edges. Uniform spatial denoisers cannot remove boiling wall shadows without blurring sharp midtone facial texture.
- **Measured Impact:**
  - **Wall temporal noise std:** **`0.92` → `0.32–0.43`** (**−55% to −65%** boiling noise in motion).
  - **Face Laplacian sharpness:** **`30.4` → `50–66`** (**~2× sharper** eyes and beard with zero sharpened wall noise).
- **Exact Fix:** Run a **2-stage denoise in Log space BEFORE the 3D LUT**:
  1. **Full-frame gentle 10-bit `atadenoise`** to collapse independent frame-to-frame shot noise while preserving fine static detail.
  2. **Shadow-masked spatial `hqdn3d`** blended exclusively into low-luma shadow planes (via a soft luma mask) so dark walls become silky clean while lit skin, eyes, and beard stay 100% untouched.
  3. Apply the 10-bit Log → BT.709 `.cube` LUT (`lut3d`), add conservative midtone/highlight-protected detail enhancement, and encode at **`60–75 Mbps` 10-bit HEVC Main 10** so the encoder has ample bit budget without smearing texture via SAO.

---

## 3. 113% `CU` Digital Zooms Softening 4K & Magnifying ISO Grain → Native 1:1 4K Framing

- **Symptom:** A common talking-head editing trick—alternating `100%` wide cuts with `113%` digital close-up (`CU`) punch-ins to mask jump cuts—caused every punched-in shot to look noticeably softer and grainier than adjacent normal shots.
- **Root Cause:** Scaling a `~3398×1911` crop up to `3840×2160` resamples every pixel through a fractional interpolation kernel, discarding high-frequency detail while enlarging ISO noise clusters by `13%` linearly (`+28%` in pixel area). On 4K displays, the alternating sharpness and grain scale is immediately obvious.
- **Measured Impact:** Measurable loss in face Laplacian sharpness on `CU` segments and rhythmic background grain pumping across jump cuts.
- **Exact Fix:** Remove synthetic `113%` digital zoom punch-ins completely. Keep the camera at **native 1:1 4K pixel mapping (`3840×2160`)** end-to-end. Achieve framing variety and pacing through proper physical lens framing at shoot time, crisp phrase-safe cuts, screen captures, and B-roll/motion graphics overlays.

---

## 4. 10-bit SDR vs. Accidental YouTube HDR Signaling → Explicit `bt709` Primaries/TRC/Matrix + `tv` Range

- **Symptom:** Clean 10-bit `yuv420p10le` Rec.709 SDR masters uploaded to YouTube (or opened in QuickTime/Safari) rendered washed out, hyper-saturated, or falsely triggered YouTube's **HDR** badge with broken SDR tone-mapping.
- **Root Cause:** Smartphone 10-bit Log captures embed `bt2020` primaries, log/HLG transfer metadata, and `full` (`pc`) luminance range flags in their container/VUI headers. If FFmpeg copies stream metadata or omits explicit BT.709 VUI parameters when encoding 10-bit `HEVC Main 10`, players and YouTube's ingest pipeline misread the 10-bit file as HDR or apply incorrect `full ↔ limited` range expansion.
- **Measured Impact:** Crushed shadow toe or milky blacks in browsers and mismatched HDR/SDR playback across devices.
- **Exact Fix:** Explicitly stamp SDR Rec.709 metadata both inside the filter graph (`setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv`) and on the output stream (`-pix_fmt yuv420p10le -tag:v hvc1 -color_primaries bt709 -color_trc bt709 -colorspace bt709 -color_range tv`), verifying the final `.mov` with `ffprobe` before upload.

---

## 5. YouTube 4K VP9/AV1 Bitrate Tier + 1-Generation Opus via Lossless 24-bit PCM `.mov`

- **Symptom:** Uploading 1080p masters or lossy AAC MP4 files resulted in YouTube serving low-bitrate `avc1` (H.264) video with smeared fine text/beard edges and slightly metallic sibilants from double-lossy audio transcoding.
- **Root Cause:** YouTube assigns its highest bitrate allocation and modern `vp09` (VP9) / `av01` (AV1) encoders specifically to `2160p` (4K) uploads. Meanwhile, YouTube always re-encodes uploaded audio to `Opus` (and fallback AAC); feeding an already lossy AAC track forces a second psychoacoustic encoding generation (`PCM → AAC → Opus`).
- **Measured Impact:** Preserves ~2× sharper facial texture on published YouTube playback and eliminates generational pre-echo/sibilant smearing on mastered studio vocals.
- **Exact Fix:** Export the final YouTube delivery master as a **`.mov`** container holding:
  - **Video:** `3840×2160`, 10-bit `HEVC Main 10` (`hvc1`), `BT.709` SDR, `60–75 Mbps`
  - **Audio:** **Lossless `24-bit / 48 kHz PCM` (`pcm_s24le`)** stereo so YouTube performs a clean **1-generation `PCM → Opus`** encode.

---

## 6. `atempo` Phase/Grain Artifacts on Mastered Vocal Velvet → Bit-Pure `1.0x` Direct Sample Slicing + 12 ms Cosine Crossfades

- **Symptom:** Subtle robotic grain, transient smearing, and hollowed chest warmth appeared on otherwise pristine mastered audio whenever `atempo` was used for micro-speed adjustments or per-segment duration nudging.
- **Root Cause:** FFmpeg's `atempo` relies on WSOLA (Waveform Similarity Overlap-Add) time-domain splicing. Even near `1.0×` (`1.005×–1.05×`), WSOLA chops and overlaps short pitch frames, disrupting harmonic phase continuity—immediately exposed once room noise is gone and vocal compression brings forward rich low-mid harmonics.
- **Measured Impact:** Audible grainy modulation on sustained vowels and risk of cumulative floating-point duration rounding error over long episodes.
- **Exact Fix:** Ban `atempo` entirely from the vocal path. Run audio strictly at **bit-pure `1.0×`**, slice directly in 48 kHz floating-point PCM sample space aligned to exact cumulative video frame timestamps, and join cuts with **12 ms raised-cosine crossfades**. Measured end-to-end A/V sync across a 39-minute production edit: **`0.000 s` drift**.

---

## 7. Windows `mamba_ssm` Missing `selective_scan_cuda` (VRAM Spill & 4.5 min/chunk) → Custom Fused `@triton.jit` Selective Scan Kernel

- **Symptom:** Running NVIDIA NemotronLabs RE-USE (`mamba_ssm`) on Windows CUDA without compiled `selective_scan_cuda` C++ kernels fell back to PyTorch's reference Python loop (`selective_scan_ref`), taking **~270 seconds (4.5 minutes) per 12-second audio chunk** and spilling intermediate scan tensors out of 12 GB VRAM into slow system RAM.
- **Root Cause:** Official `mamba_ssm` CUDA wheels target Linux, and building `selective_scan_cuda` from source under Windows MSVC frequently breaks on CUDA/MSVC template incompatibilities. The fallback `selective_scan_ref` loops sequentially in eager Python over thousands of sequence steps, allocating massive intermediate `[B, D, L, N]` tensors.
- **Measured Impact:**
  - **Runtime per 12 s audio chunk (RTX 3080 Ti):** **`270 s` → `~6 s`** (**~45× speedup**, ~2× faster than realtime—turning a 15-hour render into ~20 minutes).
  - **Numerical fidelity vs. official Hugging Face Space NVIDIA RE-USE:** Pearson correlation **`r = 0.99935`**, sample timing drift **`0.000 ms`**.
- **Exact Fix:** Install `mamba-ssm` with `MAMBA_SKIP_CUDA_BUILD=TRUE`, install `triton-windows` (or `triton` on Linux), and monkey-patch `selective_scan_fn` with our custom fused **`@triton.jit` CUDA selective scan kernel** executing the recurrence in-register over the sequence length—paired with `12.0 s` chunks, `1.5 s` linear crossfades, and NVIDIA's exact anti-sweep fix.

---

## 8. `0 ms` Subband Envelope Dereverb Cutting Steady Vowels (`-5.59 dB`) → `40 ms` Delayed Tail-Only Dereverb

- **Symptom:** An earlier DSP mastering chain sounded subtly thinner and hissier during speech than the dry neural output feeding it, despite containing a "subband envelope dereverb" module intended to clean room tails.
- **Root Cause:** Stage-by-stage forensic auditing of the DSP code revealed that the dereverb's "40 ms+" lookback was actually using only the previous STFT frame (`5.33 ms`, effectively `0 ms` tail separation) with a decaying peak-hold (`maximum(tail_est, pwr)`). Sustained harmonic vowels triggered the peak-hold as if they were reverberation! Even on a perfectly steady test tone, steady-state attenuation was **`-4.91 dB`**. Because the filter stopped at `2600 Hz`, it carved **`-5.59 dB`** out of real vowel body (`300–2500 Hz`) while leaving `4–16 kHz` untouched—effectively lifting the relative high-frequency floor by **`+5.59 dB`** after loudness makeup.
- **Measured Impact:**
  - Old peak-hold dereverb: **`-5.59 dB`** vowel body cut (`300–2500 Hz`), driving **`+5.59 dB`** immediate relative HF floor rise (the single largest contributor to the old chain's `+7.89 / +7.04 dB` inter-harmonic HF rise and `+12.41 / +11.64 dB` rise in quiet gaps).
  - Fixed `40 ms` delayed average tail-control: **`0.0 dB`** steady-vowel loss while gently trimming true post-speech decay.
- **Exact Fix:** Replace the peak-hold dereverb with **`40 ms` delayed average tail-control** (`120–6500 Hz`, `strength = 0.22`, `max_cut = 2.5 dB`) that engages **only** when instantaneous band energy falls **> 6 dB below** its 40 ms delayed running mean. Sustained vowels pass through untouched.

---

## 9. `2.2 kHz` 2-Band Crossover / Upward AGC Destroying Cohesive Vocal Velvet → Single-Band Cohesive Surgical Mastering

- **Symptom:** Experimental chains using a `2.2 kHz` 2-band dynamics crossover, broadband parallel compression, or aggressive high-frequency spectral gating from `2.1 kHz` either broke vocal cohesion into an unnatural split midrange, pumped background hiss underneath speech, or sounded muffled ("speaking behind a wall").
- **Root Cause:**
  1. Placing a dynamics crossover at `2.2 kHz` splits right across core vocal formants (`F2`/`F3`), causing consonant energy and vowel body to move independently.
  2. Broadband parallel compression and upward AGC boost quiet gaps inside open VAD windows (forensic measurement showed `97.08%` of active speech frames sit at `VAD ≥ 0.999`, mean `0.97496`, so VAD cannot shield micro-pauses from parallel lift).
  3. Aggressive 2-pass HF spectral gating couldn't distinguish weak vocal harmonics from hiss—destroying natural vowel upper harmonics by **`-16.33 dB` at `9.59 kHz`**, **`-18.87 dB` at `10.76 kHz`**, and **`-24.70 dB` at `12.80 kHz`** relative to a studio close-mic reference.
  4. Truncating the minimum-phase spectral matching FIR to `513` taps introduced up to **`2.20 dB`** low-frequency error (peaking near `93.75 Hz`), and selecting the loudest `35%` of frames unconditioned on speech class conflated phonetic density with timbre.
- **Measured Impact:** Single-band cohesive surgical mastering achieved studio close-mic loudness and balance (**`-13.7 LUFS`**, **`LRA 2.6 LU`**, **`Peak -2.1 dBFS`**, pause floor **`-120 dBFS`**) with natural air and zero vocoder or "behind-the-wall" artifacts.
- **Exact Fix:** Standardize on a **single-band cohesive surgical mastering chain** in strict order:
  1. Surgical room EQ addressing measured room/boxy peaks (`HPF 72 Hz`, `+3.4 @ 106 Hz`, `-4.2 @ 148 Hz`, `+1.4 @ 265 Hz`, `+1.5 @ 500 Hz`, `-2.2 @ 635 Hz`, **`-1.8 @ 800 Hz`**, **`-2.2 @ 1270 Hz`**, `+1.5 @ 1430 Hz`, `-3.0 @ 2650 Hz`, `+1.5 @ 5.2 kHz`, `+1.8 @ 7.6 kHz`, `HighShelf +2.2 @ 11.5 kHz`).
  2. Gentle resonance smoothing (`max_cut = 2.0 dB`, `thresh = 6.0 dB`) so harmonic fundamentals aren't carved out.
  3. Soft serial compression (`LA-2A` `1.8:1` → `1176` `2.5:1`) + subtle SM7B tilt shelves (`+1.5 dB @ 120 Hz`, `-1.5 dB @ 10.5 kHz`).
  4. Warm tube + chest velvet (`chest_blend = 0.26`, **`air_blend = 0`**—no noisy HF exciter bus).
  5. **Class-balanced 1/3-octave 2049-tap minimum-phase spectral match** (separating vowels `250–2500 Hz` and consonants `3.5–12 kHz`, `strength = 0.55`, clamped to `[-4.0, +1.5 dB]`, with **zero positive boost allowed above `4 kHz`**).

---

## 10. Dead Split-Band De-Esser (`-26 dB` Threshold) & `8–16 kHz` Post-Stop Hiss Tails → Calibrated De-Esser + Post-Stop Tail Cleaner

- **Symptom:** Sharp `6–11 kHz` sibilants passed untouched through the de-esser, and quiet gaps immediately following speech stops (`15–150 ms`) exhibited a faint trailing `10–16 kHz` hiss.
- **Root Cause:** Forensic measurement pinpointed two independent bugs:
  1. The legacy split-band de-esser used a static **`-26 dBFS`** detector threshold, while the actual sidechain signal peaked at **`-25.935 dBFS`** across the entire recording—producing a maximum gain reduction of **`0.042 dB`** (completely inert!). Meanwhile consonants carried `+6.07` to `+9.24 dB` excess energy across `4.8–11.4 kHz`.
  2. On isolated phrase endings followed by `≥ 160 ms` of silence, VAD dilation (`±96 ms`), compressor release (`90 ms`), and expander release (`115 ms`) held the channel open, exposing a **`10–16 kHz` post-stop tail** measuring **`-59.44 dB`** (`15–50 ms`), **`-62.61 dB`** (`50–100 ms`), and **`-72.44 dB`** (`100–150 ms`) relative to vocal band energy—**`+14.90 dB`**, **`+18.11 dB`**, and **`+8.05 dB`** hotter than a real close-mic reference (`-74.34 / -80.72 / -80.49 dB`).
- **Measured Impact:** Eliminates harsh sibilant spikes and silences the `15–150 ms` high-frequency trailing fizz without dulling active speech.
- **Exact Fix:**
  1. Replace the hardcoded threshold with a **voice-calibrated post-match de-esser** (`5.2–12 kHz`, threshold dynamically tracked at **`voice_rms - 8 dB`**, `max_cut = 3.2 dB`).
  2. Add a targeted **`8–16 kHz` post-stop tail cleaner** (`max_cut = 6.5 dB`) gated to engage *strictly* `15–150 ms` after speech ends whenever broadband source energy drops **`< -45.5 dBFS`**, with an instant **`3 ms` release/re-open** on any fresh speech transient.

---

## 11. `aufr33_aggr` Redundancy After `DeepFilterNet3` (`corr = 0.9999974`, `-52.8 dB` Residual) → Pure 48 kHz 2-Neural-Stage Stack

- **Symptom:** A 3-neural-model stack (`Nemotron RE-USE → DeepFilterNet3 → aufr33_aggr`) added extra GPU/CPU runtime and forced a `48 kHz → 44.1 kHz → 48 kHz` sample-rate round-trip while producing virtually no audible change over `Nemotron RE-USE → DeepFilterNet3`.
- **Root Cause:** After `Nemotron RE-USE` removes room reverberation/distant-mic acoustics and `DeepFilterNet3` removes residual broadband noise natively at `48 kHz`, almost no noise profile remains that `aufr33_aggr` targets.
- **Measured Impact:** Stage-by-stage waveform forensics proved `DeepFilterNet3` vs. `DeepFilterNet3 + aufr33_aggr` had a correlation of **`r = 0.9999974`** after resampling, with a gain-compensated residual of **`-52.83 dB`** relative to the speech signal and `< 0.02 dB` change across all `1–16 kHz` inter-harmonic bands.
- **Exact Fix:** Remove `aufr33_aggr` completely. Keep a clean, native **`48 kHz` 2-neural-stage stack**:
  `NVIDIA NemotronLabs RE-USE (48 kHz CUDA)` → `DeepFilterNet3 (48 kHz CPU, post_filter=False)` → `Surgical DSP Master (48 kHz)`.

---

## 12. Dishonest A/B Audio Comparisons & Latin-Only Font Glyph Boxes (`□□□`) → Active-RMS Loudness Matching & Unicode Glyph Check

- **Symptom:** Two subtle QA failures repeatedly spoiled Before/After breakdown showreels:
  1. Raw 50 cm microphone recordings (typically `-26` to `-30 LUFS`) played next to `-13.8 LUFS` masters sounded dramatically worse mostly because of a 12–16 dB loudness jump; additionally, mixing arithmetic channel averaging in Python with FFmpeg's energy downmix silently introduced a **`3.0 dB`** measurement mismatch in automated scripts.
  2. Non-Latin titles or bilingual callouts (Cyrillic, accented European, CJK) rendered as missing-glyph tofu boxes (`□□□`) when using sleek Latin-only display fonts.
- **Root Cause:** Human auditory preference overwhelmingly favors the louder clip by even `0.5–1.0 dB`; meanwhile, integrated `LUFS` across whole clips is skewed differently by silent pauses (`-50 dBFS` room tone in Raw vs. `-120 dBFS` black floor in Master). For typography, Pillow and FFmpeg `drawtext` do not throw errors when a glyph is absent—they silently draw `.notdef` boxes.
- **Measured Impact:** Guarantees honest, apples-to-apples perceptual A/B demos (matching vocal loudness within `< 0.1 dB`) and eliminates visual typography defects across international languages.
- **Exact Fix:**
  1. Match Before/After demo audio strictly by **active-speech RMS** measured over the **exact same VAD-active speech mask** (using one consistent mono/stereo power convention across all tracks), so toggling Raw ↔ Master changes *only* acoustic quality—never perceived speech volume.
  2. Validate every character of every showreel overlay string against the candidate TTF/OTF font's Unicode `cmap` (or rendered glyph coverage) before rendering, automatically falling back to a verified multi-script font when any glyph is missing.
