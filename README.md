# mlx-audio-dart

A pure-Dart port of [mlx-audio-swift](https://github.com/Blaizzy/mlx-audio-swift),
running MLX models on Apple Silicon through Dart FFI bindings to
[mlx-c](https://github.com/ml-explore/mlx-c). Milestone 1 targets Parakeet and
Whisper speech-to-text (STT) and PocketTTS text-to-speech (TTS).

The monorepo holds `packages/mlx` (FFI bindings to mlx-c) and
`packages/mlx_audio` (audio models).

## Setup

```sh
make setup && make test
```

`make setup` builds the native mlx-c libraries and resolves Dart dependencies;
`make test` runs both packages' suites (network-free, under two minutes).

## Status

Works: **Parakeet-TDT and Whisper speech-to-text, and PocketTTS
text-to-speech, end-to-end.**

- **Parakeet-TDT** loads the real `mlx-community/parakeet-tdt-0.6b-v2`
  checkpoint (log-mel front-end → Conformer encoder → RNN-T predict/joint → TDT
  greedy decode) and transcribes audio.
- **Whisper** loads `openai/whisper-*` (HuggingFace layout, fp32) and
  `mlx-community/whisper-*-fp16` (OpenAI/mlx-whisper layout, fp16 safetensors),
  with a mel front-end → encoder → greedy KV-cache decode and >30 s tiled
  chunking. Weight-only mlx-community repos (no `tokenizer.json`) get their
  tokenizer from the sibling `openai/whisper-*` repo automatically, chosen by
  vocab size. **npz-only** mlx-community whisper repos (e.g.
  `mlx-community/whisper-tiny`, which ships only `weights.npz`) are
  **unsupported** — the loader reads `.safetensors` only, the same limitation as
  the Swift reference.
- **PocketTTS** loads the real `mlx-community/pocket-tts` checkpoint (FlowLM
  backbone + flow-matching latent sampler → Mimi neural codec) and synthesizes a
  24 kHz waveform from text with eight predefined voices. It reproduces the
  python oracle sample-for-sample under a fixed seed, and the closing end-to-end
  signal is a **round-trip**: PocketTTS synthesis → our own Parakeet ASR
  transcribes it back word-perfect (see `test/e2e_tts_test.dart`).

The STT models match the Swift reference CLI transcript on the 16 kHz fixtures
and stay within a 2% word error rate on resampled audio (see the `e2e` suites).

## Quick start

Transcribe a WAV with the CLI:

```sh
cd packages/mlx_audio
# Print the transcript to stdout (downloads the model on first run):
dart run mlx_audio:transcribe --audio path/to/audio.wav

# Or point --model at a local checkpoint directory, choose a format,
# and write to a file:
dart run mlx_audio:transcribe \
  --audio path/to/audio.wav \
  --model .cache/models/parakeet-tdt-0.6b-v2 \
  --format json --output-path out --verbose

# Whisper (multilingual): pass a whisper repo id or local dir, plus a
# --language hint (whisper-tiny has no auto-detect, so this is required for
# coherent output).
dart run mlx_audio:transcribe \
  --audio path/to/audio.wav --model openai/whisper-tiny --language en
```

`--format` is one of `txt` (default), `json`, `srt`, `vtt`. Without
`--output-path` the transcript prints to stdout.

Programmatically:

```dart
import 'package:mlx_audio/mlx_audio.dart';

final model = await STT.loadModel('mlx-community/parakeet-tdt-0.6b-v2');
final audio = await loadAudioMono16k('audio.wav');
final out = model.generate(audio);
print(out.text);
```

### Text-to-speech

Synthesize speech to a float32 WAV (24 kHz) with the `say` CLI:

```sh
cd packages/mlx_audio
# Downloads mlx-community/pocket-tts on first run, or point --model at a dir:
dart run mlx_audio:say --text "Hello from the Dart port." \
  --voice alba --output hello.wav --verbose
```

Voices (predefined): `alba` (default), `azelma`, `cosette`, `eponine`,
`fantine`, `javert`, `jean`, `marius`. `--verbose` prints load/generate ms,
frame count, RTFx, and peak memory.

**`--seed` is a port extension.** The Swift/python CLIs have no seed flag; MLX's
RNG draws are bit-identical across bindings of the same core version, so passing
`--seed N` makes a whole synthesis reproducible. Omit it for fresh output.

Programmatically:

```dart
import 'package:mlx_audio/mlx_audio.dart';

final tts = await TTS.loadModel('mlx-community/pocket-tts');
final out = tts.generate('Hello world.',
    voice: 'alba', params: const TtsGenerateParameters(seed: 42));
writeWavFloat32('hello.wav', out.samples, out.sampleRate);
```

**Caveats.** PocketTTS loads fp32/bf16 `.safetensors` only. The **quantized**
`mlx-community/pocket-tts-{4bit,8bit}` repos are **unsupported** — they store
packed (`.weight` `uint32` + `.scales`/`.biases`) tensors and a `quantization`
config block; this port builds dense layers and binds weights strictly, so a
quantized repo is rejected at load. Building quantization support is out of
scope for now (dequantizing to fp32 up front would be the smallest addition).

## Tests

```sh
make test        # both packages, network-free
make test-e2e    # L4 transcript parity vs the Swift oracle (loads the checkpoint)
make analyze
```
