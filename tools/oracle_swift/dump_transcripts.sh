#!/usr/bin/env bash
#
# Generate L4 end-to-end transcript goldens from the Swift reference CLI.
#
# For each fixture wav in the Swift repo's Tests/media/, run the built
# `mlx-audio-swift-stt` oracle with `--format json` and collect the result into
# packages/mlx_audio/test/goldens/e2e/<name>.json. Also records the Swift repo
# commit hash and model repo in _meta.json so the goldens are reproducible.
#
# The oracle downloads the model to ITS OWN Hugging Face cache on first run
# (~2.3 GB) — the first file will be slow. Run once and commit the outputs.
#
# Usage: tools/oracle_swift/dump_transcripts.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SWIFT_ROOT="$REPO_ROOT/references/mlx-audio-swift"
CLI="$SWIFT_ROOT/.build/release/mlx-audio-swift-stt"
MEDIA="$SWIFT_ROOT/Tests/media"
OUT="$REPO_ROOT/packages/mlx_audio/test/goldens/e2e"
MODEL="mlx-community/parakeet-tdt-0.6b-v2"

if [[ ! -x "$CLI" ]]; then
  echo "error: Swift oracle CLI not built at $CLI" >&2
  echo "build it: (cd $SWIFT_ROOT && swift build -c release --product mlx-audio-swift-stt)" >&2
  exit 1
fi

# `swift build` does not compile MLX's Metal shaders (the metallib is produced
# only by Xcode's PrepareMetalShaders phase), so the SwiftPM binary cannot find
# its metallib at runtime and crashes with "Failed to load the default
# metallib". MLX searches for `mlx.metallib` colocated with the binary first, so
# reuse the one the Dart side's mlx-c build already produced (same mlx 0.31.1).
# Resolve the real binary directory (`.build/release` is a symlink on macOS,
# which lacks `readlink -f`, so use python for realpath).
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

WAVS=(
  false-turn
  multi_speaker
  intention
  conversational_a
  conversational_fr
  noisy_audio
  noisy_audio_target
)

for name in "${WAVS[@]}"; do
  wav="$MEDIA/$name.wav"
  if [[ ! -f "$wav" ]]; then
    echo "error: missing fixture $wav" >&2
    exit 1
  fi
  echo ">> $name.wav"
  "$CLI" \
    --model "$MODEL" \
    --audio "$wav" \
    --output-path "$OUT/$name" \
    --format json \
    --verbose
done

SWIFT_COMMIT="$(cd "$SWIFT_ROOT" && git rev-parse HEAD)"
cat >"$OUT/_meta.json" <<EOF
{
  "description": "L4 end-to-end transcript goldens from the Swift reference CLI (mlx-audio-swift-stt, --format json).",
  "model": "$MODEL",
  "swift_repo_commit": "$SWIFT_COMMIT",
  "cli": "mlx-audio-swift-stt",
  "generated_by": "tools/oracle_swift/dump_transcripts.sh",
  "files": [
    "false-turn.json",
    "multi_speaker.json",
    "intention.json",
    "conversational_a.json",
    "conversational_fr.json",
    "noisy_audio.json",
    "noisy_audio_target.json"
  ]
}
EOF

echo "done -> $OUT"
