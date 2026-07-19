# mlx_audio

On-device speech models for Apple Silicon, built on the
[`mlx`](https://pub.dev/packages/mlx) package: **Parakeet-TDT** and **Whisper**
speech-to-text (STT) and **PocketTTS** text-to-speech (TTS). A pure-Dart port of
[mlx-audio-swift](https://github.com/Blaizzy/mlx-audio-swift).

> **Platform:** macOS on Apple Silicon only. Requires the native `mlx-c`
> libraries — see the [monorepo README](https://github.com/kshdotdev/mlx) for
> the native build and the full model support matrix.

## Speech-to-text

```dart
import 'package:mlx_audio/mlx_audio.dart';

final model = await STT.loadModel('mlx-community/parakeet-tdt-0.6b-v2');
final audio = await loadAudioMono16k('audio.wav');
print(model.generate(audio).text);
```

Or from the CLI:

```sh
dart run mlx_audio:transcribe --audio audio.wav
```

## Text-to-speech

```dart
final tts = await TTS.loadModel('mlx-community/pocket-tts');
final out = tts.generate('Hello world.', voice: 'alba');
writeWavFloat32('hello.wav', out.samples, out.sampleRate);
```

```sh
dart run mlx_audio:say --text "Hello world." --voice alba --output hello.wav
```

See the [monorepo README](https://github.com/kshdotdev/mlx) for CLI options,
supported checkpoints, and the quantized-model support matrix.
