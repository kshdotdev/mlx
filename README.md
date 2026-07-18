# mlx-audio-dart

A pure-Dart port of [mlx-audio-swift](https://github.com/Blaizzy/mlx-audio-swift),
running MLX models on Apple Silicon through Dart FFI bindings to
[mlx-c](https://github.com/ml-explore/mlx-c). Milestone 1 targets Parakeet
speech-to-text (STT).

The monorepo holds `packages/mlx` (FFI bindings to mlx-c) and
`packages/mlx_audio` (audio models).

## Setup

```sh
make setup && make test
```

`make setup` builds the native mlx-c libraries and resolves Dart dependencies;
`make test` runs both packages' suites (network-free, under two minutes).

## Status

Works: **Parakeet TDT speech-to-text, end-to-end.** The pipeline loads the real
`mlx-community/parakeet-tdt-0.6b-v2` checkpoint (log-mel front-end → Conformer
encoder → RNN-T predict/joint → TDT greedy decode) and transcribes audio,
matching the Swift reference CLI transcript on the 16 kHz fixtures and staying
within a 2% word error rate on resampled audio (see the `e2e` suite).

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

## Tests

```sh
make test        # both packages, network-free
make test-e2e    # L4 transcript parity vs the Swift oracle (loads the checkpoint)
make analyze
```
