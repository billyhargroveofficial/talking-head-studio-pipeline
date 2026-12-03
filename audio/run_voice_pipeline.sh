#!/usr/bin/env bash
set -euo pipefail

# End-to-end 3-stage studio vocal restoration & mastering pipeline:
#   Stage 1: NVIDIA NemotronLabs RE-USE (48 kHz dereverb + denoise via Triton CUDA or remote SSH GPU)
#   Stage 2: DeepFilterNet3 (48 kHz chunked overlap-add noise suppression)
#   Stage 3: W3_CodexA_PureSurgical (delayed tail-control, surgical EQ, serial comp,
#            class-balanced 1/3-oct match, de-esser, -13.8 LUFS, 4x C1 soft-clip)
#
# Local CUDA GPU example:
#   ./audio/run_voice_pipeline.sh raw_mic.wav master_48k.wav \
#       --repo-dir /path/to/NVIDIA-NemotronLabs-RE-USE
#
# Remote GPU SSH offload example (Linux/Windows CUDA box):
#   ./audio/run_voice_pipeline.sh raw_mic.wav master_48k.wav \
#       --remote-ssh user@gpu-host \
#       --remote-python /path/to/cuda-venv/bin/python \
#       --remote-repo /path/to/NVIDIA-NemotronLabs-RE-USE \
#       --remote-workdir /tmp/voice-pipeline

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
  cat <<'EOF'
Usage:
  run_voice_pipeline.sh <input_raw.wav> <output_master_48k.wav> [options]

Options:
  --work-dir DIR            Directory for intermediate WAV files (default: auto temp dir)
  --keep-temp               Keep intermediate WAV files when using an auto temp dir
  --repo-dir DIR            Local path to NVIDIA-NemotronLabs-RE-USE (env: NEMOTRON_REUSE_REPO)
  --device cuda|cpu         Device for local NemotronLabs RE-USE (default: cuda)
  --chunk-s FLOAT           Nemotron RE-USE chunk duration in seconds (default: 12.0)
  --overlap-s FLOAT         Nemotron RE-USE overlap duration in seconds (default: 1.5)

  --remote-ssh USER@HOST    Offload Stage 1 (Nemotron RE-USE) to a remote GPU host via SSH/SCP
                            (env: VOICE_REMOTE_SSH)
  --remote-os posix|windows Remote host OS style for paths/quoting (default: posix, env: VOICE_REMOTE_OS)
  --remote-python PATH      Python executable on remote host (env: VOICE_REMOTE_PYTHON, default: python3)
  --remote-repo PATH        NVIDIA-NemotronLabs-RE-USE repo path on remote host (env: VOICE_REMOTE_REPO)
  --remote-script PATH      Optional pre-installed nemotron_reuse_triton.py path on remote host
                            (default: uploads local audio/nemotron_reuse_triton.py into remote workdir)
  --remote-workdir PATH     Staging directory on remote host (env: VOICE_REMOTE_WORKDIR, default: /tmp/voice-reuse-stage)
  --ssh-key PATH            Optional SSH private key path (env: VOICE_SSH_KEY)

  --nemotron-python PATH    Local Python for Stage 1 (env: NEMOTRON_PYTHON, default: python3)
  --df3-python PATH         Local Python for Stage 2 DeepFilterNet3 (env: DF3_PYTHON, default: python3)
  --master-python PATH      Local Python for Stage 3 Mastering (env: MASTER_PYTHON, default: python3)

  --df3-chunk-s FLOAT       DeepFilterNet3 chunk size in seconds (default: 120.0)
  --df3-atten-lim-db FLOAT  Optional DeepFilterNet3 attenuation limit in dB
  --ref-spectra PATH        Custom 1/3-octave .npz spectral target for Stage 3
  --no-spectral-match       Disable Stage 3 spectral matching
  --target-lufs FLOAT       Stage 3 integrated loudness target in LUFS (default: -13.8)
  --silero-onnx PATH        Optional explicit path to silero_vad.onnx

  --skip-nemotron           Skip Stage 1 (feed input directly to Stage 2)
  --skip-df3                Skip Stage 2 (feed Stage 1 output directly to Stage 3)
  -h, --help                Show this help text
EOF
}

if [[ $# -lt 1 ]] || [[ "${1:-}" == "-h" ]] || [[ "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ $# -lt 2 ]]; then
  echo "ERROR: Both <input_raw.wav> and <output_master_48k.wav> are required." >&2
  usage >&2
  exit 2
fi

IN_WAV="$1"
OUT_WAV="$2"
shift 2

if [[ ! -f "$IN_WAV" ]]; then
  echo "ERROR: Input file does not exist: $IN_WAV" >&2
  exit 1
fi

WORK_DIR=""
KEEP_TEMP=0
REPO_DIR="${NEMOTRON_REUSE_REPO:-}"
DEVICE="cuda"
CHUNK_S="12.0"
OVERLAP_S="1.5"

REMOTE_SSH="${VOICE_REMOTE_SSH:-}"
REMOTE_OS="${VOICE_REMOTE_OS:-posix}"
REMOTE_PYTHON="${VOICE_REMOTE_PYTHON:-python3}"
REMOTE_REPO="${VOICE_REMOTE_REPO:-}"
REMOTE_SCRIPT="${VOICE_REMOTE_SCRIPT:-}"
REMOTE_WORKDIR="${VOICE_REMOTE_WORKDIR:-/tmp/voice-reuse-stage}"
SSH_KEY="${VOICE_SSH_KEY:-}"

NEMOTRON_PY="${NEMOTRON_PYTHON:-python3}"
DF3_PY="${DF3_PYTHON:-python3}"
MASTER_PY="${MASTER_PYTHON:-python3}"

DF3_CHUNK_S="120.0"
DF3_ATTEN_LIM=""
REF_SPECTRA=""
NO_SPECTRAL_MATCH=0
TARGET_LUFS="-13.8"
SILERO_ONNX=""

SKIP_NEMOTRON=0
SKIP_DF3=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --work-dir)          WORK_DIR="$2"; shift 2 ;;
    --keep-temp)         KEEP_TEMP=1; shift ;;
    --repo-dir)          REPO_DIR="$2"; shift 2 ;;
    --device)            DEVICE="$2"; shift 2 ;;
    --chunk-s)           CHUNK_S="$2"; shift 2 ;;
    --overlap-s)         OVERLAP_S="$2"; shift 2 ;;
    --remote-ssh)        REMOTE_SSH="$2"; shift 2 ;;
    --remote-os)         REMOTE_OS="$2"; shift 2 ;;
    --remote-python)     REMOTE_PYTHON="$2"; shift 2 ;;
    --remote-repo)       REMOTE_REPO="$2"; shift 2 ;;
    --remote-script)     REMOTE_SCRIPT="$2"; shift 2 ;;
    --remote-workdir)    REMOTE_WORKDIR="$2"; shift 2 ;;
    --ssh-key)           SSH_KEY="$2"; shift 2 ;;
    --nemotron-python)   NEMOTRON_PY="$2"; shift 2 ;;
    --df3-python)        DF3_PY="$2"; shift 2 ;;
    --master-python)     MASTER_PY="$2"; shift 2 ;;
    --df3-chunk-s)       DF3_CHUNK_S="$2"; shift 2 ;;
    --df3-atten-lim-db)  DF3_ATTEN_LIM="$2"; shift 2 ;;
    --ref-spectra)       REF_SPECTRA="$2"; shift 2 ;;
    --no-spectral-match) NO_SPECTRAL_MATCH=1; shift ;;
    --target-lufs)       TARGET_LUFS="$2"; shift 2 ;;
    --silero-onnx)       SILERO_ONNX="$2"; shift 2 ;;
    --skip-nemotron)     SKIP_NEMOTRON=1; shift ;;
    --skip-df3)          SKIP_DF3=1; shift ;;
    -h|--help)           usage; exit 0 ;;
    *)
      echo "ERROR: Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

AUTO_TMP=0
if [[ -z "$WORK_DIR" ]]; then
  WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/voice-pipeline.XXXXXX")"
  AUTO_TMP=1
else
  mkdir -p "$WORK_DIR"
fi

cleanup() {
  if [[ "$AUTO_TMP" -eq 1 && "$KEEP_TEMP" -eq 0 && -d "$WORK_DIR" ]]; then
    rm -rf "$WORK_DIR"
  fi
}
trap cleanup EXIT

STEM="$(basename "${IN_WAV%.*}")"
TAG="${STEM}_$$"
NEMOTRON_WAV="$WORK_DIR/${TAG}_nemotron.wav"
DF3_WAV="$WORK_DIR/${TAG}_df3.wav"

STAGE1_OUT="$IN_WAV"
if [[ "$SKIP_NEMOTRON" -eq 0 ]]; then
  if [[ -n "$REMOTE_SSH" ]]; then
    if [[ -z "$REMOTE_REPO" ]]; then
      echo "ERROR: --remote-repo (or VOICE_REMOTE_REPO) is required when using --remote-ssh." >&2
      exit 2
    fi

    SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=15)
    if [[ -n "$SSH_KEY" ]]; then
      SSH_OPTS+=(-i "$SSH_KEY")
    fi

    echo "=== [1/3] NVIDIA NemotronLabs RE-USE via remote SSH GPU ($REMOTE_SSH) ==="
    if [[ "$REMOTE_OS" == "windows" ]]; then
      REMOTE_WORKDIR_POSIX="${REMOTE_WORKDIR//\\//}"
      REMOTE_IN_SCP="${REMOTE_WORKDIR_POSIX}/${TAG}_in.wav"
      REMOTE_OUT_SCP="${REMOTE_WORKDIR_POSIX}/${TAG}_nemotron.wav"
      REMOTE_IN_ARG="${REMOTE_WORKDIR_POSIX//\//\\}\\${TAG}_in.wav"
      REMOTE_OUT_ARG="${REMOTE_WORKDIR_POSIX//\//\\}\\${TAG}_nemotron.wav"

      ssh "${SSH_OPTS[@]}" "$REMOTE_SSH" "New-Item -ItemType Directory -Force -Path '${REMOTE_WORKDIR}' | Out-Null"
      if [[ -z "$REMOTE_SCRIPT" ]]; then
        REMOTE_SCRIPT_SCP="${REMOTE_WORKDIR_POSIX}/nemotron_reuse_triton.py"
        REMOTE_SCRIPT_ARG="${REMOTE_WORKDIR_POSIX//\//\\}\\nemotron_reuse_triton.py"
        scp "${SSH_OPTS[@]}" "$SCRIPT_DIR/nemotron_reuse_triton.py" "${REMOTE_SSH}:${REMOTE_SCRIPT_SCP}"
      else
        REMOTE_SCRIPT_ARG="$REMOTE_SCRIPT"
      fi

      scp "${SSH_OPTS[@]}" "$IN_WAV" "${REMOTE_SSH}:${REMOTE_IN_SCP}"
      ssh "${SSH_OPTS[@]}" "$REMOTE_SSH" \
        "& '${REMOTE_PYTHON}' '${REMOTE_SCRIPT_ARG}' '${REMOTE_IN_ARG}' '${REMOTE_OUT_ARG}' --repo-dir '${REMOTE_REPO}' --chunk-s ${CHUNK_S} --overlap-s ${OVERLAP_S} --device ${DEVICE}"
      scp "${SSH_OPTS[@]}" "${REMOTE_SSH}:${REMOTE_OUT_SCP}" "$NEMOTRON_WAV"
      ssh "${SSH_OPTS[@]}" "$REMOTE_SSH" \
        "Remove-Item -Force -ErrorAction SilentlyContinue '${REMOTE_IN_ARG}','${REMOTE_OUT_ARG}'" || true
    else
      REMOTE_IN="${REMOTE_WORKDIR}/${TAG}_in.wav"
      REMOTE_OUT="${REMOTE_WORKDIR}/${TAG}_nemotron.wav"
      ssh "${SSH_OPTS[@]}" "$REMOTE_SSH" "mkdir -p $(printf '%q' "$REMOTE_WORKDIR")"

      if [[ -z "$REMOTE_SCRIPT" ]]; then
        REMOTE_SCRIPT_PATH="${REMOTE_WORKDIR}/nemotron_reuse_triton.py"
        scp "${SSH_OPTS[@]}" "$SCRIPT_DIR/nemotron_reuse_triton.py" "${REMOTE_SSH}:${REMOTE_SCRIPT_PATH}"
      else
        REMOTE_SCRIPT_PATH="$REMOTE_SCRIPT"
      fi

      scp "${SSH_OPTS[@]}" "$IN_WAV" "${REMOTE_SSH}:${REMOTE_IN}"
      ssh "${SSH_OPTS[@]}" "$REMOTE_SSH" \
        "$(printf '%q' "$REMOTE_PYTHON") $(printf '%q' "$REMOTE_SCRIPT_PATH") $(printf '%q' "$REMOTE_IN") $(printf '%q' "$REMOTE_OUT") --repo-dir $(printf '%q' "$REMOTE_REPO") --chunk-s $(printf '%q' "$CHUNK_S") --overlap-s $(printf '%q' "$OVERLAP_S") --device $(printf '%q' "$DEVICE")"
      scp "${SSH_OPTS[@]}" "${REMOTE_SSH}:${REMOTE_OUT}" "$NEMOTRON_WAV"
      ssh "${SSH_OPTS[@]}" "$REMOTE_SSH" \
        "rm -f $(printf '%q' "$REMOTE_IN") $(printf '%q' "$REMOTE_OUT")" || true
    fi
  else
    echo "=== [1/3] NVIDIA NemotronLabs RE-USE (local device=${DEVICE}) ==="
    NEM_ARGS=(
      "$SCRIPT_DIR/nemotron_reuse_triton.py"
      "$IN_WAV"
      "$NEMOTRON_WAV"
      "--chunk-s" "$CHUNK_S"
      "--overlap-s" "$OVERLAP_S"
      "--device" "$DEVICE"
    )
    if [[ -n "$REPO_DIR" ]]; then
      NEM_ARGS+=("--repo-dir" "$REPO_DIR")
    fi
    "$NEMOTRON_PY" "${NEM_ARGS[@]}"
  fi
  STAGE1_OUT="$NEMOTRON_WAV"
else
  echo "=== [1/3] Skipping NVIDIA NemotronLabs RE-USE (--skip-nemotron) ==="
fi

STAGE2_OUT="$STAGE1_OUT"
if [[ "$SKIP_DF3" -eq 0 ]]; then
  echo "=== [2/3] DeepFilterNet3 (48 kHz chunked OLA) ==="
  DF3_ARGS=(
    "$SCRIPT_DIR/deepfilternet3_chunked.py"
    "$STAGE1_OUT"
    "$DF3_WAV"
    "--chunk-s" "$DF3_CHUNK_S"
  )
  if [[ -n "$DF3_ATTEN_LIM" ]]; then
    DF3_ARGS+=("--atten-lim-db" "$DF3_ATTEN_LIM")
  fi
  "$DF3_PY" "${DF3_ARGS[@]}"
  STAGE2_OUT="$DF3_WAV"
else
  echo "=== [2/3] Skipping DeepFilterNet3 (--skip-df3) ==="
fi

echo "=== [3/3] W3_CodexA_PureSurgical Master (${TARGET_LUFS} LUFS, 48 kHz PCM24) ==="
MASTER_ARGS=(
  "$SCRIPT_DIR/w3_surgical_master.py"
  "$STAGE2_OUT"
  "$OUT_WAV"
  "--target-lufs" "$TARGET_LUFS"
)
if [[ "$NO_SPECTRAL_MATCH" -eq 1 ]]; then
  MASTER_ARGS+=("--no-spectral-match")
elif [[ -n "$REF_SPECTRA" ]]; then
  MASTER_ARGS+=("--ref-spectra" "$REF_SPECTRA")
fi
if [[ -n "$SILERO_ONNX" ]]; then
  MASTER_ARGS+=("--silero-onnx" "$SILERO_ONNX")
fi

"$MASTER_PY" "${MASTER_ARGS[@]}"
echo "=== COMPLETE: $OUT_WAV ==="
