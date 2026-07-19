import 'dart:typed_data';

import 'package:mlx_audio/src/stt/parakeet/parakeet_audio.dart';
import 'package:mlx_audio/src/stt/parakeet/parakeet_config.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

void main() {
  // The parakeet-tdt-0.6b-v2 preprocessor config (log_zero_guard_value / preemph
  // absent from the JSON -> Swift defaults 2^-24 / 0.97).
  PreprocessConfig config() => PreprocessConfig(
        sampleRate: 16000,
        normalize: 'per_feature',
        windowSize: 0.025,
        windowStride: 0.01,
        window: 'hann',
        features: 128,
        nFft: 512,
        dither: 0,
      );

  group('parakeetLogMel == Swift ParakeetAudio mel (N-version numpy golden)', () {
    for (final name in [
      'mel_swift_falseturn2s',
      'mel_swift_falseturn_unaligned',
    ]) {
      test(name, () {
        final g = GoldenCase.load(name, subdir: 'parakeet');
        final audio = g.input(0).toFloat32List();
        final mel = parakeetLogMel(Float32List.fromList(audio), config());
        expect(mel.shape, equals(g.output(0).shape));
        expectAllClose(mel, g.output(0), atol: g.atol, rtol: g.rtol);
        mel.dispose();
        g.dispose();
      });
    }
  });

  test('parakeetLogMel returns [1, T, features]', () {
    final g = GoldenCase.load('mel_swift_falseturn2s', subdir: 'parakeet');
    final audio = g.input(0).toFloat32List();
    final mel = parakeetLogMel(Float32List.fromList(audio), config());
    expect(mel.shape.length, 3);
    expect(mel.shape[0], 1);
    expect(mel.shape[2], 128);
    mel.dispose();
    g.dispose();
  });
}
