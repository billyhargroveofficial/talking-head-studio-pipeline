# Field Capture & Publishing Setup Guide

This pipeline is engineered to turn a compact, untreated bedroom setup—a smartphone shooting **10-bit Apple Log** and an off-camera **USB condenser mic at ~50 cm**—into a sharp 4K 10-bit SDR YouTube broadcast with close-mic SM7B-style vocal warmth. Good capture discipline makes every downstream stage dramatically cleaner.

---

## 1. Camera: 10-bit Apple Log on Android (Camera2 ISP Bypass)

OEM stock camera apps aggressively oversharpen skin, apply temporal/spatial smearing that destroys hair and beard texture, pump auto-exposure, and bake 8-bit Rec.709 tone curves with clipped highlights. Bypassing the OEM ISP via a **Camera2 RAW / Direct Log** app (such as MotionCam Pro or mcpro24fps) unlocks genuine cinema-grade 10-bit capture.

### Recommended Capture Settings

| Parameter | Recommended Setting | Why |
| --- | --- | --- |
| **Pipeline** | Camera2 Direct Log / RAW-to-Log (ISP bypass) | Disables OEM sharpening halos, blotchy NR, and dynamic tone-mapping pumping |
| **Log Profile** | **Apple Log** (10-bit) | Smooth highlight roll-off and standard target for our Log → BT.709 `.cube` LUT |
| **Color Primaries** | **BT.2020** | Matches Apple Log wide-gamut color matrix prior to LUT conversion |
| **Color Range** | **Full Range (`pc`, 0–1023)** | Preserves full 10-bit shadow gradation before pre-LUT denoise & range mapping to `tv` |
| **Pixel Format / Codec** | 10-bit HEVC (`yuv420p10le`) or ProRes 422 HQ, high bitrate (`≥ 80–150 Mbps`) | Prevents macro-blocking in dark Log walls before grading |
| **Resolution** | Native **`3840×2160` (4K)** | Enables native **1:1 pixel mapping** with zero digital crop/upscale blur |
| **Frame Rate** | **25 fps** (50 Hz mains regions) or **30 fps** (60 Hz regions), **CFR locked** | Eliminates LED light banding and guarantees `0.000 s` A/V sync over 40+ min shoots |
| **Shutter Speed** | **180° rule**: `1/50 s` @ 25 fps (`1/60 s` @ 30 fps) | Natural motion blur and flicker-free indoor practical lamps |
| **ISO / WB / Focus** | **All Manual & Locked** (e.g., `3200–4500 K` WB, fixed focus) | Prevents color/exposure jumps across VAD jump cuts |
| **EIS / Digital Zoom** | **OFF** (`1.0×` native optical lens) | Avoids dynamic cropping, wobble, and magnified ISO grain |
| **Scratch Audio** | **Enabled** (internal phone mic) | Used purely as a guide track for sample-accurate FFT cross-correlation sync |

### Framing & Exposure Discipline

1. **Frame physically at 1:1 4K:** Position the camera at the exact final composition before hitting record. Do **not** plan on `113%` digital close-up punch-ins in post (see [`docs/EDGE_CASES.md#3`](EDGE_CASES.md#3-113-cu-digital-zooms-softening-4k--magnifying-iso-grain--native-11-4k-framing)).
2. **Expose Log slightly to the right (ETTR, without clipping):** Aim middle-gray / skin tones ~`+0.5` to `+1.0 EV` brighter than a flat SDR preview while protecting specular forehead/lamp highlights. Underexposed 10-bit Log walls sit deep in the sensor noise floor and boil once stretched through a Rec.709 LUT.
3. **Thermal stability for 40-minute takes:** Remove thick phone cases, turn off mobile data / Bluetooth / high screen brightness, and use external USB-PD power or a small MagSafe/clip-on cooler for long 4K 10-bit Log sessions so the phone never drops frames.

---

## 2. Practical Warm Room Lighting

You do not need an expensive studio—just controlled contrast and color separation:

- **Key Light (`4000–5000 K`, soft diffused):** Place a diffused LED panel or softbox at 30–45° off-axis, slightly above eye level, creating gentle shadow modeling across the face.
- **Practical Warm Background Lamps (`2700–3200 K`):** Place one or two warm tungsten/LED practical lamps behind you out of direct lens flare. The warm-background / neutral-key split gives immediate cinema depth and keeps shadow walls lifted above the camera's noise floor.
- **Subject-to-Wall Distance:** Sit at least **1.2–2.0 m** in front of the rear wall when room geometry allows. This creates natural lens falloff and prevents harsh key-light shadows on the wall.
- **Flicker Check:** Before recording a 40-minute lecture, shoot a 10-second test clip at your locked `1/50 s` (or `1/60 s`) shutter and inspect the background wall at 100% zoom for horizontal rolling bands.

---

## 3. 50 cm USB Mic Gain Staging & Room Acoustics

This pipeline is specifically tuned so a **cardioid USB condenser microphone placed ~50 cm away** (completely out of camera frame) in an untreated bedroom achieves close-mic studio presence without vocoder artifacts.

### Hardware & Recording Checklist

| Setting | Target | Notes |
| --- | --- | --- |
| **Distance & Angle** | **~45–55 cm**, aimed toward mouth/chest at 15–30° off-axis | Keeps mic off-camera and naturally reduces harsh plosives (`p`/`b`/`t`) |
| **Sample Rate & Bit Depth** | **48 kHz / 24-bit PCM** (`.wav`) | Matches the native `48 kHz` neural + DSP chain with zero sample-rate conversion |
| **Gain Staging (Peaks)** | Normal speech peaks **`-18` to `-12 dBFS`** | Leaves ≥12 dB headroom for laughs/emphasis; **never clip `0 dBFS`** |
| **Polar Pattern** | **Cardioid** (rear null pointed toward PC fans/monitors) | Rejects fan and keyboard noise acoustically before Stage 1 |
| **OS / Driver Processing** | **100% OFF** (no Voice Isolation, no AGC, no RNNoise, no limiter) | Stage 1 (`NemotronLabs RE-USE`) expects untouched acoustic tails; OS DSP causes pumping |
| **Desk Decoupling** | Boom arm + shock mount (or folded towel under desk stand) | Reduces structural rumble and softens early `~1.4 ms` desk-bounce comb filtering |

### Sync Slate Habit (Optional, Recommended)

Even though our FFT cross-correlation sync locks camera scratch audio to the USB mic automatically across 39+ minutes (`0.000 s` drift), a single crisp hand clap at the start of the recording provides an effortless visual sanity check if you ever inspect the timeline manually.

---

## 4. YouTube Studio Publishing Checklist

Before uploading the rendered master to YouTube Studio, verify every deliverable gate with `ffprobe` and `ffmpeg -af ebur128`:

### Technical Master Gates

- [ ] **Container:** `.mov` (QuickTime)
- [ ] **Resolution & Scan:** `3840×2160` progressive, native 1:1 framing
- [ ] **Video Codec & Bit Depth:** `hevc` (`hvc1` tag), `Main 10` (`yuv420p10le`), **`60–75 Mbps`**
- [ ] **SDR Color Metadata (No Accidental HDR!):**
  - `color_primaries=bt709`
  - `color_trc=bt709`
  - `colorspace=bt709`
  - `color_range=tv`
  - Zero `mastering_display_metadata` or `content_light_level` HDR side-data packets
- [ ] **Audio Stream:** `pcm_s24le`, `48000 Hz`, stereo (triggers clean 1-generation `PCM → Opus` inside YouTube)
- [ ] **Loudness & Dynamics (`ebur128`):**
  - Integrated Loudness: **`-13.8 ± 0.3 LUFS`** (measured production run: `-13.7 LUFS`)
  - True Peak: **`≤ -1.8 dBTP`** (measured: `-2.1 dBFS` / `-2.4 dBTP`)
  - Loudness Range (`LRA`): **`2.0–2.8 LU`** (measured: `2.6 LU`)
  - Pause Noise Floor: **`< -90 dBFS`** (measured: `-120 dBFS`)
- [ ] **A/V Sync Spot Check:** Verify lip sync at `00:01:00`, midpoint, and the final 60 seconds (`0.000 s` drift).

### Post-Upload Verification in YouTube Studio

1. **Wait for 4K processing to finish** before switching from Unlisted to Public (YouTube serves 360p/1080p `avc1` first; 4K `vp09`/`av01` finishes later).
2. **Right-click → Stats for Nerds** on the Unlisted preview:
   - **Codecs:** Confirm `vp09` or `av01` + `opus (251)`
   - **Viewport / Current Res:** Confirm `3840x2160@25` (or your locked fps)
   - **Volume / Normalized:** Confirm `Content loudness` is near `0.0 dB` (typically `-0.2` to `+0.3 dB`)
   - **Color:** Confirm standard SDR playback with **no** unintended `HDR` badge on the quality gear icon.
3. **Chapters & Subtitles:** Export chapter timestamps from the Stage 0 edit manifest / transcript (starting at `00:00`) and upload the clean SRT for accessibility and search indexing.
