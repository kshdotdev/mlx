import 'dart:io';
import 'dart:typed_data';

import 'package:mlx_audio/mlx_audio.dart';
import 'package:mlx_audio/src/tts/pocket_tts/pocket_tts_speech.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

/// Fast, network-free coverage of the public TTS surface: parameter defaults,
/// output stats, and the [TTS.loadModel] family dispatch (positive on the
/// committed fixture, negative on a bogus config).
void main() {
  group('TtsGenerateParameters', () {
    test('defaults match the PocketTTS defaults', () {
      const p = TtsGenerateParameters();
      expect(p.temperature, 0.7);
      expect(p.maxTokens, isNull);
      expect(p.seed, isNull);
    });

    test('copyWith overrides only the given fields', () {
      const p = TtsGenerateParameters();
      final q = p.copyWith(seed: 42, maxTokens: 100);
      expect(q.temperature, 0.7);
      expect(q.maxTokens, 100);
      expect(q.seed, 42);
      // original unchanged
      expect(p.seed, isNull);
    });
  });

  group('TtsOutput', () {
    test('audioDuration and realTimeFactor derive from samples/timing', () {
      final out = TtsOutput(
        samples: Float32List(48000),
        sampleRate: 24000,
        frameCount: 25,
        generationTime: 1.0,
      );
      expect(out.audioDuration, 2.0); // 48000 / 24000
      expect(out.realTimeFactor, 2.0); // 2 s audio / 1 s wall
    });

    test('realTimeFactor is infinite when generationTime is 0', () {
      final out = TtsOutput(samples: Float32List(10), sampleRate: 24000);
      expect(out.realTimeFactor, double.infinity);
    });
  });

  group('TTS.loadModel dispatch', () {
    test('loads the PocketTTS fixture as a PocketTtsSpeech', () async {
      final dir = _fixtureDir();
      final model = await TTS.loadModel(dir.path);
      expect(model, isA<PocketTtsSpeech>());
      // Fixture Mimi sample rate (config.json).
      expect(model.sampleRate, 1920);
    });

    test('throws UnsupportedError naming the families on a non-TTS config',
        () async {
      final tmp = Directory.systemTemp.createTempSync('tts_api_test');
      addTearDown(() => tmp.deleteSync(recursive: true));
      File('${tmp.path}/config.json')
          .writeAsStringSync('{"model_type": "definitely_not_a_tts"}');

      await expectLater(
        TTS.loadModel(tmp.path),
        throwsA(isA<UnsupportedError>().having(
          (e) => e.message, 'message', contains('PocketTTS'))),
      );
    });
  });
}

Directory _fixtureDir() =>
    File(fixturePath('pocket_fixture/config.json')).parent;
