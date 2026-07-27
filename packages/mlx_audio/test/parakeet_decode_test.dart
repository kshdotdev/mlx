// End-to-end greedy TDT decode parity: `ParakeetTdtModel.generate` on the
// committed tdt_fixture + committed `in_audio` must reproduce the parakeet-mlx
// greedy-decode golden (token ids + start/duration frames + text + segments),
// bit-for-bit on the integer frames. Golden: goldens/parakeet/
// parakeet_decode_fixture.json (generator: tools/oracle/gen_decode_golden.py).
import 'dart:convert';
import 'dart:io';

import 'package:mlx_audio/mlx_audio.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

Directory _fixtureDir(String name) {
  for (final rel in <String>[
    'test/fixtures/$name',
    'packages/mlx_audio/test/fixtures/$name',
  ]) {
    if (Directory(rel).existsSync()) return Directory(rel);
  }
  throw StateError(
    'Could not find test/fixtures/$name from '
    '${Directory.current.path}.',
  );
}

Map<String, Object?> _loadDecodeGolden() {
  for (final rel in <String>[
    'test/goldens/parakeet/parakeet_decode_fixture.json',
    'packages/mlx_audio/test/goldens/parakeet/parakeet_decode_fixture.json',
  ]) {
    final f = File(rel);
    if (f.existsSync()) {
      return (jsonDecode(f.readAsStringSync()) as Map).cast<String, Object?>();
    }
  }
  throw StateError(
    'Could not find parakeet_decode_fixture.json. Regenerate '
    'with tools/oracle/gen_decode_golden.py.',
  );
}

void main() {
  group('ParakeetTdtModel.generate (fixture decode golden)', () {
    test('reproduces the parakeet-mlx greedy TDT decode', () async {
      final model = await ParakeetTdtModel.fromDirectory(
        _fixtureDir('tdt_fixture'),
      );
      addTearDown(model.close);

      // The decode golden runs on the exact same audio as the encode golden.
      final g = GoldenCase.load('fixture_encode', subdir: 'parakeet');
      final audio = g.named('in_audio').toFloat32List();
      g.dispose();

      final golden = _loadDecodeGolden();

      final output = model.generate(audio);

      // frame duration in seconds, config-derived (== golden time_ratio).
      final frameDur =
          model.encoderConfig.subsamplingFactor *
          model.preprocessConfig.hopLength /
          model.preprocessConfig.sampleRate;

      // Flatten decoded tokens in decode order (segments preserve order).
      final tokens = <AlignedToken>[
        for (final seg in output.segments!) ...?seg.tokens,
      ];

      final goldIds = (golden['token_ids']! as List).cast<int>();
      final goldStart = (golden['start_frames']! as List).cast<int>();
      final goldDur = (golden['duration_frames']! as List).cast<int>();

      expect(
        tokens.length,
        goldIds.length,
        reason: 'emitted token count mismatch',
      );

      for (var i = 0; i < goldIds.length; i++) {
        final tk = tokens[i];
        final startFrame = (tk.start / frameDur).round();
        final durFrame = (tk.duration / frameDur).round();
        expect(tk.id, goldIds[i], reason: 'token id mismatch at $i');
        expect(startFrame, goldStart[i], reason: 'start frame mismatch at $i');
        expect(durFrame, goldDur[i], reason: 'duration frame mismatch at $i');
      }

      // Full transcript.
      expect(output.text, golden['text']);

      // Segments (punctuation-split sentences) with integer start/end frames.
      final goldSegs = (golden['segments']! as List)
          .map((Object? e) => (e! as Map).cast<String, Object?>())
          .toList();
      expect(
        output.segments!.length,
        goldSegs.length,
        reason: 'segment count mismatch',
      );
      for (var i = 0; i < goldSegs.length; i++) {
        final seg = output.segments![i];
        expect(seg.text, goldSegs[i]['text'], reason: 'segment text at $i');
        expect(
          (seg.start / frameDur).round(),
          goldSegs[i]['start_frame'],
          reason: 'segment start frame at $i',
        );
        expect(
          (seg.end / frameDur).round(),
          goldSegs[i]['end_frame'],
          reason: 'segment end frame at $i',
        );
      }
    });

    test(
      'cancellation cleans up decode state and close is idempotent',
      () async {
        final model = await ParakeetTdtModel.fromDirectory(
          _fixtureDir('tdt_fixture'),
        );
        final g = GoldenCase.load('fixture_encode', subdir: 'parakeet');
        final audio = g.named('in_audio').toFloat32List();
        g.dispose();
        final cancellation = GenerationCancellationController();
        var observedDecode = false;

        expect(
          () => model.generate(
            audio,
            cancellationToken: cancellation.token,
            onProgress: (progress) {
              if (progress.stage == GenerationStage.decoding) {
                observedDecode = true;
                cancellation.cancel(
                  const GenerationCancellation(reason: 'superseded'),
                );
              }
            },
          ),
          throwsA(isA<GenerationCancelledException>()),
        );
        expect(observedDecode, isTrue);

        // Cancellation releases per-run caches without invalidating the model.
        expect(
          model.generate(
            audio,
            params: const SttGenerateParameters(maxTokens: 1),
          ),
          isA<SttOutput>(),
        );

        model.close();
        model.close();
        expect(model.isClosed, isTrue);
        expect(() => model.generate(audio), throwsStateError);
      },
    );
  });
}
