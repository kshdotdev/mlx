#!/usr/bin/env bash
#
# Generate the L4 Whisper transcript goldens from the Swift reference CLI.
#
# For each fixture wav, run the built `mlx-audio-swift-stt` oracle with
# `--model openai/whisper-tiny --format json` and the file's language, and
# collect the result into
# packages/mlx_audio/test/goldens/e2e/whisper/<name>.json.
#
# A 45 s "tiled false-turn" wav is generated deterministically (make_tiled_wav.py)
# and committed under the whisper goldens dir; running the oracle over it
# exercises the >30 s multi-chunk path on the Swift side (the Dart e2e reads the
# same committed wav so both sides see byte-identical audio).
#
# Whisper-tiny is multilingual but this port (like the Swift) does NOT
# auto-detect the language — an unforced language yields degenerate output — so
# each file is transcribed with an explicit `--language` (en for the English
# fixtures, fr for the French one). The Dart e2e passes the SAME language.
#
# The oracle downloads openai/whisper-tiny to ITS OWN Hugging Face cache on the
# first run (~150 MB) — the first file will be slow. Run once and commit.
#
# Usage: tools/oracle_swift/dump_whisper_transcripts.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SWIFT_ROOT="$REPO_ROOT/references/mlx-audio-swift"
CLI="$SWIFT_ROOT/.build/release/mlx-audio-swift-stt"
MEDIA="$SWIFT_ROOT/Tests/media"
OUT="$REPO_ROOT/packages/mlx_audio/test/goldens/e2e/whisper"
MODEL="openai/whisper-tiny"
TILED_SECONDS=45

if [[ ! -x "$CLI" ]]; then
  echo "error: Swift oracle CLI not built at $CLI" >&2
  echo "build it: (cd $SWIFT_ROOT && swift build -c release --product mlx-audio-swift-stt)" >&2
  exit 1
fi

# Colocate the metallib next to the SwiftPM binary (see dump_transcripts.sh).
BIN_DIR="$(dirname "$(python3 -c "import os,sys;print(os.path.realpath(sys.argv[1]))" "$CLI")")"
METALLIB_SRC="$REPO_ROOT/packages/mlx/native/lib/mlx.metallib"
if [[ ! -f "$BIN_DIR/mlx.metallib" ]]; then
  if [[ -f "$METALLIB_SRC" ]]; then
    echo "colocating metallib: $METALLIB_SRC -> $BIN_DIR/mlx.metallib"
    cp "$METALLIB_SRC" "$BIN_DIR/mlx.metallib"
  else
    echo "warning: no metallib at $METALLIB_SRC; run 'make setup' first if the CLI crashes on metallib" >&2
  fi
fi

mkdir -p "$OUT"

# Generate the committed 45 s tiled false-turn wav from the 16 kHz fixture.
TILED_WAV="$OUT/false-turn-45s.wav"
python3 "$REPO_ROOT/tools/oracle_swift/make_tiled_wav.py" \
  "$MEDIA/false-turn.wav" "$TILED_WAV" --seconds "$TILED_SECONDS"

# "<name>:<lang>" — one explicit language per fixture.
SPECS=(
  "false-turn:en"
  "multi_speaker:en"
  "intention:en"
  "conversational_a:en"
  "conversational_fr:fr"
  "noisy_audio:en"
  "noisy_audio_target:en"
)

transcribe() { # <wav> <out-stem> <lang>
  echo ">> $(basename "$1")  (--language $3)"
  "$CLI" \
    --model "$MODEL" \
    --audio "$1" \
    --output-path "$2" \
    --format json \
    --language "$3" \
    --verbose
}

for spec in "${SPECS[@]}"; do
  name="${spec%%:*}"
  lang="${spec##*:}"
  wav="$MEDIA/$name.wav"
  [[ -f "$wav" ]] || { echo "error: missing fixture $wav" >&2; exit 1; }
  transcribe "$wav" "$OUT/$name" "$lang"
done

# The 45 s tiled false-turn (English), exercising the >30 s chunk path.
transcribe "$TILED_WAV" "$OUT/false-turn-45s" "en"

SWIFT_COMMIT="$(cd "$SWIFT_ROOT" && git rev-parse HEAD)"
cat >"$OUT/_meta.json" <<EOF
{
  "description": "L4 Whisper transcript goldens from the Swift reference CLI (mlx-audio-swift-stt, --format json, explicit --language per file).",
  "model": "$MODEL",
  "swift_repo_commit": "$SWIFT_COMMIT",
  "cli": "mlx-audio-swift-stt",
  "generated_by": "tools/oracle_swift/dump_whisper_transcripts.sh",
  "tiled_seconds": $TILED_SECONDS,
  "languages": {
    "false-turn": "en",
    "multi_speaker": "en",
    "intention": "en",
    "conversational_a": "en",
    "conversational_fr": "fr",
    "noisy_audio": "en",
    "noisy_audio_target": "en",
    "false-turn-45s": "en"
  },
  "files": [
    "false-turn.json",
    "multi_speaker.json",
    "intention.json",
    "conversational_a.json",
    "conversational_fr.json",
    "noisy_audio.json",
    "noisy_audio_target.json",
    "false-turn-45s.json"
  ]
}
EOF

echo "done -> $OUT"
