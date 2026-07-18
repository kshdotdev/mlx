import 'dart:typed_data';

import 'package:mlx/mlx.dart';
import 'package:mlx_audio/src/stt/whisper/whisper_audio.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

void main() {
  group('whisperLogMel == mlx_whisper.log_mel_spectrogram', () {
    // The oracle returns [nFrames, nMels]; our whisperLogMel is [nMels, nFrames],
    // so transpose before comparing.
    for (final entry in <String, int>{
      'mel_falseturn2s': 80,
      'mel_falseturn2s_128': 128,
      'mel_synth2s': 80,
    }.entries) {
      test(entry.key, () {
        final g = GoldenCase.load(entry.key, subdir: 'whisper');
        final mel = whisperLogMel(g.input(0), nMels: entry.value);
        final melT = mel.transposed(<int>[1, 0]);
        expect(melT.shape, equals(g.output(0).shape));
        expectAllClose(melT, g.output(0), atol: g.atol, rtol: g.rtol);
        mel.dispose();
        melT.dispose();
        g.dispose();
      });
    }
  });

  test('pad/trim to the 30 s window (>30 s tiled input)', () {
    final g = GoldenCase.load('mel_padtrim', subdir: 'whisper');
    final tileCount = g.intParam('tileCount');
    final nMels = g.intParam('nMels');

    // Tile the 2 s clip on the host, then pad/trim + log-mel through the port.
    final clip = g.input(0).toFloat32List();
    final tiled = Float32List(clip.length * tileCount);
    for (var i = 0; i < tileCount; i++) {
      tiled.setRange(i * clip.length, (i + 1) * clip.length, clip);
    }
    final audio = MlxArray.fromFloat32(tiled, <int>[tiled.length]);
    final window = whisperPadOrTrim(audio);
    expect(window.shape, equals(<int>[480000])); // trimmed to 30 s window

    final mel = whisperLogMel(window, nMels: nMels);
    final melT = mel.transposed(<int>[1, 0]);
    expect(melT.shape, equals(<int>[3000, nMels]));
    expectAllClose(melT, g.output(0), atol: g.atol, rtol: g.rtol);

    audio.dispose();
    window.dispose();
    mel.dispose();
    melT.dispose();
    g.dispose();
  });

  group('whisperEncoderFeatures (Swift encoderFeaturesProduceCanonicalWindow)',
      () {
    test('5 s of zeros -> [1, 3000, 80]', () {
      final audio = zeros(<int>[5 * 16000]);
      final features = whisperEncoderFeatures(audio, nMels: 80);
      expect(features.shape, equals(<int>[1, 3000, 80]));
      // Whisper maps silence to the constant floor value (log10(1e-10) path):
      // (-10 + 4) / 4 = -1.5.
      final data = features.toFloat32List();
      expect(data.first, closeTo(-1.5, 1e-4));
      expect(data.last, closeTo(-1.5, 1e-4));
      audio.dispose();
      features.dispose();
    });

    test('padOrTrim right-pads a short clip to 480000', () {
      final audio = zeros(<int>[16000]); // 1 s
      final window = whisperPadOrTrim(audio);
      expect(window.shape, equals(<int>[480000]));
      audio.dispose();
      window.dispose();
    });
  });
}
