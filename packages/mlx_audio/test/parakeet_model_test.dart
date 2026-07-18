import 'dart:io';

import 'package:mlx_audio/mlx_audio.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

/// Locates a fixture DIRECTORY (`test/fixtures/<name>`) from either the package
/// dir or the repo root ([fixturePath] only resolves files).
Directory _fixtureDir(String name) {
  for (final rel in <String>[
    'test/fixtures/$name',
    'packages/mlx_audio/test/fixtures/$name',
  ]) {
    if (Directory(rel).existsSync()) return Directory(rel);
  }
  throw StateError('Could not find test/fixtures/$name from '
      '${Directory.current.path}.');
}

void main() {
  group('ParakeetTdtModel.fromDirectory (fixture)', () {
    test('strict update succeeds and config invariants hold', () async {
      final model = await ParakeetTdtModel.fromDirectory(
        _fixtureDir('tdt_fixture'),
      );

      // blankTokenId = vocabulary.count; joint out = vocab + 1 + durations.
      expect(model.vocabulary, <String>['▁', 'a', 'b', '.']);
      expect(model.blankTokenId, 4);
      expect(model.durations, <int>[0, 1, 2]);
      expect(model.maxSymbols, 4);
      expect(model.jointNetwork.numClasses, 4 + 1 + 3);
      expect(model.predictNetwork.numLayers, 2);

      // Every registered param was assigned (a strict update leaves none at the
      // zero-init sentinel shape mismatch); spot-check the shapes resolved.
      final params = model.parameters();
      expect(params['decoder.prediction.embed.weight']!.shape, <int>[5, 8]);
      expect(params['joint.joint_net.weight']!.shape, <int>[8, 8]);
      expect(params['encoder.pre_encode.conv0.weight']!.shape, <int>[16, 3, 3, 1]);
      expect(params['encoder.pre_encode.depthwise_layers.1.weight']!.shape,
          <int>[16, 3, 3, 1]);
    });

    test('encode() matches the parakeet-mlx encoder golden', () async {
      final model = await ParakeetTdtModel.fromDirectory(
        _fixtureDir('tdt_fixture'),
      );
      final g = GoldenCase.load('fixture_encode', subdir: 'parakeet');

      final audio = g.named('in_audio').toFloat32List();
      final result = model.encode(audio);

      expectAllClose(result.encoded, g.named('out_encoded'),
          atol: g.atol, rtol: g.rtol);
      expect(result.length.toInt32List(), g.named('out_length').toInt32List());

      result.dispose();
      g.dispose();
    });

    test('predict-net step matches the golden (non-blank token)', () async {
      final model = await ParakeetTdtModel.fromDirectory(
        _fixtureDir('tdt_fixture'),
      );
      final g = GoldenCase.load('fixture_pred_step', subdir: 'parakeet');

      final (pred, (hidden, cell)) = model.predictNetwork.step(
        g.named('in_token'),
        g.named('in_hidden'),
        g.named('in_cell'),
        blankId: model.blankTokenId,
      );

      expectAllClose(pred, g.named('out_pred'), atol: g.atol, rtol: g.rtol);
      expectAllClose(hidden, g.named('out_hidden'), atol: g.atol, rtol: g.rtol);
      expectAllClose(cell, g.named('out_cell'), atol: g.atol, rtol: g.rtol);

      pred.dispose();
      hidden.dispose();
      cell.dispose();
      g.dispose();
    });

    test('predict-net step masks the blank embedding (blank token)', () async {
      final model = await ParakeetTdtModel.fromDirectory(
        _fixtureDir('tdt_fixture'),
      );
      final g = GoldenCase.load('fixture_pred_step_blank', subdir: 'parakeet');

      final (pred, (hidden, cell)) = model.predictNetwork.step(
        g.named('in_token'),
        g.named('in_hidden'),
        g.named('in_cell'),
        blankId: model.blankTokenId,
      );

      expectAllClose(pred, g.named('out_pred'), atol: g.atol, rtol: g.rtol);
      expectAllClose(hidden, g.named('out_hidden'), atol: g.atol, rtol: g.rtol);
      expectAllClose(cell, g.named('out_cell'), atol: g.atol, rtol: g.rtol);

      pred.dispose();
      hidden.dispose();
      cell.dispose();
      g.dispose();
    });

    test('joint network matches the golden', () async {
      final model = await ParakeetTdtModel.fromDirectory(
        _fixtureDir('tdt_fixture'),
      );
      final g = GoldenCase.load('fixture_joint', subdir: 'parakeet');

      final logits =
          model.jointNetwork(g.named('in_enc'), g.named('in_pred'));
      expectAllClose(logits, g.named('out_logits'), atol: g.atol, rtol: g.rtol);

      logits.dispose();
      g.dispose();
    });

    test('a renamed checkpoint key makes the strict update throw', () async {
      await expectLater(
        ParakeetTdtModel.fromDirectory(_fixtureDir('tdt_fixture_badkey')),
        throwsA(
          isA<ArgumentError>().having(
            (ArgumentError e) => e.toString(),
            'message',
            allOf(contains('joint.pred.weight'), contains('renamed_weight')),
          ),
        ),
      );
    });
  });

  // Definitive remap-correctness test against the REAL 0.6B checkpoint. Skipped
  // by default (large download); run with `dart test -t weights --run-skipped`.
  group('ParakeetTdtModel.fromDirectory (real checkpoint)', () {
    test('strict update passes on parakeet-tdt-0.6b-v2', () async {
      const repo = 'mlx-community/parakeet-tdt-0.6b-v2';
      const url =
          'https://huggingface.co/$repo/resolve/main/model.safetensors';
      final cacheDir = Directory('.cache/models/parakeet-tdt-0.6b-v2');
      cacheDir.createSync(recursive: true);

      final weightsFile = File('${cacheDir.path}/model.safetensors');
      if (!weightsFile.existsSync()) {
        final res = await Process.run(
          'curl',
          <String>['-fSL', '-o', weightsFile.path, url],
        );
        expect(res.exitCode, 0,
            reason: 'download failed: ${res.stderr}');
      }

      // The real config.json is committed as a fixture; copy it in.
      File(fixturePath('parakeet_tdt_0_6b_v2_config.json'))
          .copySync('${cacheDir.path}/config.json');

      final model = await ParakeetTdtModel.fromDirectory(cacheDir);

      expect(model.vocabulary.length, 1024);
      expect(model.blankTokenId, 1024);
      expect(model.durations, <int>[0, 1, 2, 3, 4]);
      expect(model.jointNetwork.numClasses, 1024 + 1 + 5);
      expect(model.predictNetwork.numLayers, 2);
    }, tags: <String>['weights'], timeout: const Timeout(Duration(minutes: 10)));

    // First real transcription of the port: generate() on a real 16 kHz clip
    // with the real 0.6B TDT checkpoint. Prints the transcript + wall-clock.
    test('generate() transcribes false-turn.wav (real 0.6B TDT)', () async {
      const repo = 'mlx-community/parakeet-tdt-0.6b-v2';
      const url =
          'https://huggingface.co/$repo/resolve/main/model.safetensors';
      final cacheDir = Directory('.cache/models/parakeet-tdt-0.6b-v2');
      cacheDir.createSync(recursive: true);

      final weightsFile = File('${cacheDir.path}/model.safetensors');
      if (!weightsFile.existsSync()) {
        final res = await Process.run(
          'curl',
          <String>['-fSL', '-o', weightsFile.path, url],
        );
        expect(res.exitCode, 0, reason: 'download failed: ${res.stderr}');
      }
      File(fixturePath('parakeet_tdt_0_6b_v2_config.json'))
          .copySync('${cacheDir.path}/config.json');

      final loadWatch = Stopwatch()..start();
      final model = await ParakeetTdtModel.fromDirectory(cacheDir);
      loadWatch.stop();

      final audio = await loadAudioMono16k(fixturePath('false-turn.wav'));

      final genWatch = Stopwatch()..start();
      final output = model.generate(audio);
      genWatch.stop();

      final durationSeconds = audio.length / 16000.0;
      // ignore: avoid_print
      print('--- Parakeet-TDT 0.6B real-model smoke ---');
      // ignore: avoid_print
      print('audio: ${durationSeconds.toStringAsFixed(2)} s | '
          'load: ${loadWatch.elapsedMilliseconds} ms | '
          'generate: ${genWatch.elapsedMilliseconds} ms');
      // ignore: avoid_print
      print('transcript: ${output.text}');
      // ignore: avoid_print
      print('segments: ${output.segments?.length}');

      // Non-empty, all-ASCII, >= 5 words.
      expect(output.text.trim(), isNotEmpty);
      expect(output.text.codeUnits.every((int c) => c < 128), isTrue,
          reason: 'transcript should be all-ASCII English');
      final words =
          output.text.trim().split(RegExp(r'\s+')).where((String w) => w.isNotEmpty);
      expect(words.length, greaterThanOrEqualTo(5),
          reason: 'expected >= 5 words, got: ${output.text}');

      // Segments monotonic in time (start <= end; non-decreasing starts).
      final segments = output.segments!;
      expect(segments, isNotEmpty);
      var prevStart = double.negativeInfinity;
      for (final seg in segments) {
        expect(seg.start, lessThanOrEqualTo(seg.end));
        expect(seg.start, greaterThanOrEqualTo(prevStart),
            reason: 'segment starts must be non-decreasing');
        prevStart = seg.start;
      }
    }, tags: <String>['weights'], timeout: const Timeout(Duration(minutes: 10)));
  });
}
