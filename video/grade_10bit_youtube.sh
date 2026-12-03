#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# 10-bit Log -> Broadcast-Clean 4K 10-bit SDR YouTube Master (HEVC Main10 + PCM24)
#
# Verified 10-bit pipeline:
#   1. 9-frame temporal denoiser (atadenoise) BEFORE LUT
#   2. Shadow-masked spatial-temporal denoiser (hqdn3d strictly where Y < 410 in
#      10-bit Log, eliminating dark-wall boiling noise without softening skin)
#   3. 10-bit gbrp10le tetrahedral 3D LUT (default: 02F_AliveSkin_Cinema.cube)
#   4. Luma-only detail pass (CAS + optional subtle unsharp)
#   5. Strict 10-bit SDR BT.709 / TV range metadata (never triggers accidental
#      YouTube HDR), hvc1 tag, faststart, and lossless 24-bit 48 kHz PCM audio
#      for 1-generation YouTube Opus transcoding.
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

INPUT=""
OUTPUT=""
AUDIO=""
LUT="$REPO_ROOT/luts/02F_AliveSkin_Cinema.cube"
PRESET="crisp"
ENCODER="auto"
BITRATE="75M"
GOP="50"

usage() {
  cat <<'EOF'
Usage:
  ./video/grade_10bit_youtube.sh -i INPUT -o OUTPUT [options]

Required:
  -i, --input PATH       Input 10-bit Log video (e.g., Apple Log 10-bit MP4/MOV)
  -o, --output PATH      Output master path (recommended: .mov for PCM24 audio)

Options:
  --audio PATH           Optional external mastered WAV (48 kHz) to mux instead of camera audio
  --lut PATH             3D .cube LUT path (default: <repo>/luts/02F_AliveSkin_Cinema.cube)
  --preset NAME          Detail preset: crisp (default) | balanced
                           crisp    = cas=0.45 + unsharp=5:5:0.45:5:5:0.0 (luma only)
                           balanced = cas=0.38 (luma only)
  --encoder NAME         HEVC 10-bit encoder: auto (default) | videotoolbox | nvenc | x265
  --bitrate RATE         Target video bitrate for HW encoders (default: 75M)
  --gop N                GOP / keyframe interval in frames (default: 50, ~2s at 25fps)
  -h, --help             Show this help message

Examples:
  ./video/grade_10bit_youtube.sh -i raw_log10.mp4 -o master_4k10.mov
  ./video/grade_10bit_youtube.sh -i raw_log10.mp4 -o master_4k10.mov \
      --audio voice_mastered_48k.wav --preset crisp --encoder videotoolbox --bitrate 75M
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -i|--input)    INPUT="${2:?Missing value for $1}"; shift 2 ;;
    -o|--output)   OUTPUT="${2:?Missing value for $1}"; shift 2 ;;
    --audio)       AUDIO="${2:?Missing value for $1}"; shift 2 ;;
    --lut)         LUT="${2:?Missing value for $1}"; shift 2 ;;
    --preset)      PRESET="${2:?Missing value for $1}"; shift 2 ;;
    --encoder)     ENCODER="${2:?Missing value for $1}"; shift 2 ;;
    --bitrate)     BITRATE="${2:?Missing value for $1}"; shift 2 ;;
    --gop)         GOP="${2:?Missing value for $1}"; shift 2 ;;
    -h|--help)     usage; exit 0 ;;
    *)             echo "ERROR: Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$INPUT" || -z "$OUTPUT" ]]; then
  echo "ERROR: Both -i/--input and -o/--output are required." >&2
  usage >&2
  exit 2
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ERROR: ffmpeg is not installed or not in PATH." >&2
  exit 1
fi

if [[ ! -f "$INPUT" ]]; then
  echo "ERROR: Input video not found: $INPUT" >&2
  exit 1
fi

if [[ ! -f "$LUT" ]]; then
  echo "ERROR: LUT file not found: $LUT" >&2
  exit 1
fi

if [[ -n "$AUDIO" && ! -f "$AUDIO" ]]; then
  echo "ERROR: External audio file not found: $AUDIO" >&2
  exit 1
fi

case "$PRESET" in
  crisp)    SHARP_FILTER="cas=strength=0.45:planes=1,unsharp=5:5:0.45:5:5:0.0" ;;
  balanced) SHARP_FILTER="cas=strength=0.38:planes=1" ;;
  *)
    echo "ERROR: Invalid --preset '$PRESET' (expected: crisp | balanced)." >&2
    exit 2
    ;;
esac

# Auto-detect best available 10-bit HEVC encoder when --encoder auto
if [[ "$ENCODER" == "auto" ]]; then
  ENC_LIST="$(ffmpeg -hide_banner -encoders 2>/dev/null || true)"
  if [[ "$(uname -s)" == "Darwin" ]] && grep -q "hevc_videotoolbox" <<<"$ENC_LIST"; then
    ENCODER="videotoolbox"
  elif grep -q "hevc_nvenc" <<<"$ENC_LIST"; then
    ENCODER="nvenc"
  else
    ENCODER="x265"
  fi
fi

declare -a VENC_ARGS=()
OUT_PIX_FMT="p010le"

case "$ENCODER" in
  videotoolbox)
    OUT_PIX_FMT="p010le"
    VENC_ARGS=(
      -c:v hevc_videotoolbox -profile:v main10 -tag:v hvc1
      -b:v "$BITRATE" -pix_fmt p010le -g "$GOP"
    )
    ;;
  nvenc)
    OUT_PIX_FMT="p010le"
    VENC_ARGS=(
      -c:v hevc_nvenc -profile:v main10 -tier high -preset p6
      -rc vbr -cq 18 -b:v "$BITRATE" -maxrate "$BITRATE"
      -tag:v hvc1 -pix_fmt p010le -g "$GOP"
    )
    ;;
  x265)
    OUT_PIX_FMT="yuv420p10le"
    VENC_ARGS=(
      -c:v libx265 -profile:v main10 -preset slow -crf 15 -tag:v hvc1
      -pix_fmt yuv420p10le -g "$GOP"
      -x265-params "colorprim=bt709:transfer=bt709:colormatrix=bt709:range=limited:keyint=$GOP"
    )
    ;;
  *)
    echo "ERROR: Invalid --encoder '$ENCODER' (expected: auto | videotoolbox | nvenc | x265)." >&2
    exit 2
    ;;
esac

# Escape LUT path for ffmpeg filtergraph single-quoted value
LUT_ABS="$(cd "$(dirname "$LUT")" && pwd)/$(basename "$LUT")"
LUT_ESC="${LUT_ABS//\\/\\\\}"
LUT_ESC="${LUT_ESC//\'/\\\'}"
LUT_ESC="${LUT_ESC//:/\\:}"

mkdir -p "$(dirname "$OUTPUT")"

# Validate container compatibility for lossless PCM24 audio
OUT_EXT="${OUTPUT##*.}"
OUT_EXT_LOWER="$(tr '[:upper:]' '[:lower:]' <<<"$OUT_EXT")"
declare -a AENC_ARGS=()
if [[ "$OUT_EXT_LOWER" == "mp4" ]]; then
  echo "WARNING: .mp4 container does not universally support pcm_s24le; using 320k AAC. Use .mov for lossless 24-bit PCM." >&2
  AENC_ARGS=(-c:a aac -b:a 320k -ar 48000 -ac 2)
else
  AENC_ARGS=(-c:a pcm_s24le -ar 48000 -ac 2)
fi

FILTER_COMPLEX="\
[0:v]atadenoise=0a=0.018:0b=0.045:1a=0.030:1b=0.075:2a=0.030:2b=0.075:s=9:a=p,split=3[base][dn_in][m_in];\
[dn_in]hqdn3d=1.2:4.5:2.2:6.5[dn];\
[m_in]extractplanes=y,scale=iw/4:ih/4:flags=fast_bilinear,\
lut=c0='clip((410-val)/(410-256)*1023,0,1023)',\
gblur=sigma=3,split=2[m1][m2];\
[m1]scale=iw*4:ih*4:flags=bilinear:in_range=full:out_range=full[my];\
[m2]scale=iw*2:ih*2:flags=bilinear:in_range=full:out_range=full,split=2[mu][mv];\
[my][mu][mv]mergeplanes=format=yuv420p10le:map0s=0:map0p=0:map1s=1:map1p=0:map2s=2:map2p=0[mask];\
[base][dn][mask]maskedmerge=planes=7,\
scale=in_color_matrix=bt2020:in_range=full:out_range=full:flags=lanczos+accurate_rnd+full_chroma_int,\
format=gbrp10le,\
lut3d=file='${LUT_ESC}':interp=tetrahedral,\
scale=in_range=full:out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd+full_chroma_int,\
format=yuv420p10le,\
${SHARP_FILTER},\
format=${OUT_PIX_FMT},setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv[vout]"

declare -a INPUT_ARGS=(-i "$INPUT")
declare -a MAP_ARGS=(-map "[vout]" -map "0:a?")
declare -a EXTRA_ARGS=()

if [[ -n "$AUDIO" ]]; then
  INPUT_ARGS+=(-i "$AUDIO")
  MAP_ARGS=(-map "[vout]" -map "1:a:0")
  EXTRA_ARGS+=(-shortest)
fi

echo "Grading 10-bit Log -> 4K 10-bit SDR YouTube Master"
echo "  Input:   $INPUT"
echo "  Audio:   ${AUDIO:-<camera audio>}"
echo "  LUT:     $LUT_ABS"
echo "  Preset:  $PRESET ($SHARP_FILTER)"
echo "  Encoder: $ENCODER (bitrate=$BITRATE, gop=$GOP, pix_fmt=$OUT_PIX_FMT)"
echo "  Output:  $OUTPUT"

ffmpeg -y -hide_banner -loglevel warning -stats \
  "${INPUT_ARGS[@]}" \
  -filter_complex "$FILTER_COMPLEX" \
  "${MAP_ARGS[@]}" \
  "${VENC_ARGS[@]}" \
  -color_range tv -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
  "${AENC_ARGS[@]}" \
  "${EXTRA_ARGS[@]}" \
  -movflags +faststart \
  "$OUTPUT"

echo "Done -> $OUTPUT"
