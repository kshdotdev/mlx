// Parakeet quantized-load proof (Swift-faithful path), network-free.
//
// No upstream quantized Parakeet checkpoint exists, so this exercises a
// SYNTHETIC 4-bit fixture (tools/oracle/gen_parakeet_4bit_fixture.py: the
// committed float tdt_fixture, nn.quantize'd gs=64/bits=4 over the packable
// Linears). Proves: construction-time selection builds exactly the quantized
// modules the packed checkpoint expects (strict bind), the quantized encoder
// forward + greedy decode match the parakeet-mlx oracle, and the malformed
// (missing-.scales) case fails with an actionable validateQuantizedWeights
// error. Also the TTS-side guard: a quantized PocketTTS repo is rejected up
// front.
import 'dart:convert';
import 'dart:io';

import 'package:mlx/mlx.dart';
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
  throw StateError('Could not find test/fixtures/$name from '
      '${Directory.current.path}.');
}

Map<String, Object?> _loadJson(String rel) {
  for (final base in <String>['', 'packages/mlx_audio/']) {
    final f = File('$base$rel');
    if (f.existsSync()) {
      return (jsonDecode(f.readAsStringSync()) as Map).cast<String, Object?>();
    }
  }
  throw StateError('Could not find $rel from ${Directory.current.path}.');
}

void main() {
  group('ParakeetTdtModel.fromDirectory (4-bit fixture)', () {
    test('construction-time selection binds the packed keys strict', () async {
      final model =
          await ParakeetTdtModel.fromDirectory(_fixtureDir('tdt_fixture_4bit'));
      final leaves = model.leafModules();

      // The packable Linears (in-dim a multiple of 64) -> QuantizedLinear.
      for (final path in const <String>[
        'encoder.layers.0.self_attn.linear_q',
        'encoder.layers.0.self_attn.linear_pos',
        'encoder.layers.1.feed_forward1.linear1',
        'encoder.layers.1.feed_forward2.linear2',
        'encoder.pre_encode.out',
        'joint.enc',
      ]) {
        expect(leaves[path], isA<QuantizedLinear>(), reason: path);
      }
      // The in-dim-8 Linears and the token embedding stay float (not packable).
      expect(leaves['joint.pred'], isA<Linear>());
      expect(leaves['joint.pred'], isNot(isA<QuantizedLinear>()));
      expect(leaves['joint.joint_net'], isA<Linear>());
      expect(leaves['decoder.prediction.embed'], isA<Embedding>());
      // Convs / LSTM stay float.
      expect(leaves['encoder.pre_encode.conv0'], isA<Conv2d>());

      // Strict bind resolved the packed placeholders to real shapes.
      final params = model.parameters();
      expect(params['encoder.layers.0.self_attn.linear_q.weight']!.dtype,
          DType.uint32);
      expect(params['encoder.layers.0.self_attn.linear_q.scales']!.shape,
          <int>[64, 1]);
      expect(params['joint.enc.weight']!.shape, <int>[8, 8]); // [out, in*b/32]
    });

    test('quantized encoder forward matches the parakeet-mlx golden', () async {
      final model =
          await ParakeetTdtModel.fromDirectory(_fixtureDir('tdt_fixture_4bit'));
      final g = GoldenCase.load('fixture_encode_4bit', subdir: 'parakeet');

      final audio = g.named('in_audio').toFloat32List();
      final result = model.encode(audio);

      expectAllClose(result.encoded, g.named('out_encoded'),
          atol: g.atol, rtol: g.rtol);
      expect(result.length.toInt32List(), g.named('out_length').toInt32List());

      result.dispose();
      g.dispose();
    });

    test('quantized greedy decode matches the golden token ids + frames',
        () async {
      final model =
          await ParakeetTdtModel.fromDirectory(_fixtureDir('tdt_fixture_4bit'));
      final g = GoldenCase.load('fixture_encode_4bit', subdir: 'parakeet');
      final audio = g.named('in_audio').toFloat32List();
      g.dispose();

      final golden = _loadJson('test/goldens/parakeet/parakeet_decode_fixture_4bit.json');
      final expectedIds = (golden['token_ids'] as List).cast<num>().map((e) => e.toInt()).toList();
      final expectedStart = (golden['start_frames'] as List).cast<num>().map((e) => e.toInt()).toList();
      final expectedDur = (golden['duration_frames'] as List).cast<num>().map((e) => e.toInt()).toList();

      final output = model.generate(audio);
      final frameDur = model.encoderConfig.subsamplingFactor *
          model.preprocessConfig.hopLength /
          model.preprocessConfig.sampleRate;
      final tokens = <AlignedToken>[
        for (final seg in output.segments!) ...?seg.tokens,
      ];

      expect(tokens.map((t) => t.id).toList(), expectedIds,
          reason: 'quantized decode token ids must match the oracle exactly');
      expect(output.text, golden['text']);
      for (var i = 0; i < tokens.length; i++) {
        expect((tokens[i].start / frameDur).round(), expectedStart[i],
            reason: 'token $i start frame');
        expect((tokens[i].duration / frameDur).round(), expectedDur[i],
            reason: 'token $i duration frame');
      }
    });

    test('missing .scales companion -> actionable validateQuantizedWeights error',
        () async {
      await expectLater(
        ParakeetTdtModel.fromDirectory(_fixtureDir('tdt_fixture_4bit_badkey')),
        throwsA(isA<ArgumentError>().having(
          (e) => e.message,
          'message',
          allOf(contains('validateQuantizedWeights'),
              contains('encoder.pre_encode.out.scales')),
        )),
      );
    });
  });

  group('TTS quantized PocketTTS is rejected up front', () {
    test('a pocket config with a quantization block throws UnsupportedError',
        () async {
      final dir = Directory.systemTemp
          .createTempSync('pocket_quant_')
        ..createSync(recursive: true);
      addTearDown(() => dir.deleteSync(recursive: true));
      File('${dir.path}/config.json').writeAsStringSync(jsonEncode(
        <String, Object?>{
          'model_type': 'pocket_tts',
          'quantization': <String, Object?>{'group_size': 64, 'bits': 4},
        },
      ));

      await expectLater(
        TTS.loadModel(dir.path),
        throwsA(isA<UnsupportedError>().having(
          (e) => e.message,
          'message',
          allOf(contains('Quantized PocketTTS'),
              contains('mlx-community/pocket-tts')),
        )),
      );
    });
  });
}
