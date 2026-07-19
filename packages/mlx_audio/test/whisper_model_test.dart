/// Whisper model tests: dual-layout sanitize, sinusoid + causal-mask math, the
/// synthetic mlx-whisper-layout fixture (encoder / decoder-prefill / greedy KV
/// cache goldens from mlx-whisper), the strict-update negative test, and the
/// real openai/whisper-tiny load + transcript smoke (tagged `weights`).
library;

import 'dart:io';
import 'dart:typed_data';

import 'package:mlx/mlx.dart';
import 'package:mlx_audio/mlx_audio.dart'
    show STT, loadAudioMono16k, SttGenerateParameters;
import 'package:mlx_audio/src/stt/whisper/whisper_config.dart';
import 'package:mlx_audio/src/stt/whisper/whisper_layers.dart';
import 'package:mlx_audio/src/stt/whisper/whisper_model.dart';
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

WhisperModel _loadFixture(String name) {
  final dir = _fixtureDir(name);
  final config = WhisperConfig.fromJsonString(
    File('${dir.path}/config.json').readAsStringSync(),
  );
  final model = WhisperModel(config);
  model.loadWeights(dir);
  return model;
}

/// `logits[0, -1]` → 1-D `[vocab]`.
MlxArray _lastRow(MlxArray logits) {
  final t = logits.shape[1];
  final v = logits.shape[2];
  final slice = logits.sliceAxis(1, begin: t - 1, end: t);
  final row = slice.reshaped(<int>[v]);
  slice.dispose();
  return row;
}

int _argMaxInt(MlxArray row) {
  final am = argMax(row, axis: -1);
  final i = am.astype(DType.int32);
  am.dispose();
  final v = i.itemInt();
  i.dispose();
  return v;
}

void main() {
  group('WhisperModel.sanitize (HF layout, rule coverage)', () {
    test('drops proj_out, prepends model., transposes conv weights', () {
      // Synthetic HF-layout key/shape list (no `.blocks.` -> huggingFace).
      final raw = <String, MlxArray>{
        'proj_out.weight': zeros(<int>[120, 64]),
        'model.proj_out.weight': zeros(<int>[120, 64]),
        'encoder.conv1.weight': zeros(<int>[64, 80, 3]), // [out,in,k]
        'encoder.conv2.weight': zeros(<int>[64, 64, 3]),
        'encoder.conv1.bias': zeros(<int>[64]),
        'model.encoder.embed_positions.weight': zeros(<int>[60, 64]),
        'encoder.layers.0.self_attn.q_proj.weight': zeros(<int>[64, 64]),
        'decoder.layers.0.encoder_attn.k_proj.weight': zeros(<int>[64, 64]),
        'model.decoder.embed_tokens.weight': zeros(<int>[120, 64]),
      };
      final config = const WhisperConfig(numMelBins: 80, dModel: 64);

      final out = WhisperModel.sanitize(raw, config);
      final keys = out.keys.toSet();

      // proj_out (both spellings) dropped.
      expect(keys.contains('proj_out.weight'), isFalse);
      expect(keys.contains('model.proj_out.weight'), isFalse);

      // `model.` prepended for bare encoder./decoder. keys; existing kept.
      expect(keys, contains('model.encoder.conv1.weight'));
      expect(keys, contains('model.encoder.conv1.bias'));
      expect(keys, contains('model.encoder.embed_positions.weight'));
      expect(keys, contains('model.encoder.layers.0.self_attn.q_proj.weight'));
      expect(
          keys, contains('model.decoder.layers.0.encoder_attn.k_proj.weight'));
      expect(keys, contains('model.decoder.embed_tokens.weight'));

      // Conv weights transposed [out,in,k] -> [out,k,in]; bias untouched.
      expect(out['model.encoder.conv1.weight']!.shape, <int>[64, 3, 80]);
      expect(out['model.encoder.conv2.weight']!.shape, <int>[64, 3, 64]);
      expect(out['model.encoder.conv1.bias']!.shape, <int>[64]);
      // A non-conv passthrough keeps its shape.
      expect(out['model.encoder.layers.0.self_attn.q_proj.weight']!.shape,
          <int>[64, 64]);

      for (final v in out.values) {
        v.dispose();
      }
    });

    test('detectFormat: .blocks. => mlxWhisper, else huggingFace', () {
      final hf = <String, MlxArray>{'encoder.conv1.weight': zeros(<int>[1])};
      final mlx = <String, MlxArray>{
        'encoder.blocks.0.attn.query.weight': zeros(<int>[1]),
      };
      expect(WhisperModel.detectFormat(hf), WhisperWeightFormat.huggingFace);
      expect(WhisperModel.detectFormat(mlx), WhisperWeightFormat.mlxWhisper);
      hf.values.first.dispose();
      mlx.values.first.dispose();
    });
  });

  group('Whisper math primitives', () {
    test('whisperSinusoids matches the numpy reference (30, 8)', () {
      final g = GoldenCase.load('whisper_sinusoids', subdir: 'whisper');
      final actual = whisperSinusoids(30, 8);
      expectAllClose(actual, g.output(0), atol: g.atol, rtol: g.rtol);
      actual.dispose();
      g.dispose();
    });

    test('whisperCausalMask: 0 where col <= row+startPos, else -1e9', () {
      final mask = whisperCausalMask(tNew: 3, tTotal: 5, dtype: DType.float32);
      expect(mask.shape, <int>[3, 5]);
      final v = mask.toFloat32List();
      const n = -1e9;
      final expected = <double>[
        0, 0, 0, n, n, // abs pos 2: cols <= 2 allowed
        0, 0, 0, 0, n, // abs pos 3
        0, 0, 0, 0, 0, // abs pos 4
      ];
      for (var i = 0; i < expected.length; i++) {
        expect(v[i], expected[i], reason: 'mask[$i]');
      }
      mask.dispose();
    });
  });

  group('WhisperModel fixture (mlx-whisper layout)', () {
    test('strict update succeeds; synthesises enc pos-emb; drops '
        'alignment_heads', () {
      final model = _loadFixture('whisper_fixture');
      expect(model.config.vocabSize, 120);
      expect(model.config.dModel, 64);
      expect(model.config.encoderLayers, 2);
      expect(model.config.decoderLayers, 2);
      expect(model.config.maxSourcePositions, 60);
      expect(model.config.maxTargetPositions, 24);

      final params = model.parameters();
      // Synthesised encoder positional embedding (omitted from the checkpoint).
      expect(params['model.encoder.embed_positions.weight']!.shape,
          <int>[60, 64]);
      // Remapped block keys resolved to the HF names.
      expect(
          params['model.encoder.layers.0.self_attn.q_proj.weight']!.shape,
          <int>[64, 64]);
      expect(params['model.decoder.layers.1.encoder_attn.v_proj.weight']!.shape,
          <int>[64, 64]);
      expect(params['model.decoder.embed_tokens.weight']!.shape, <int>[120, 64]);
      // k_proj carries no bias.
      expect(params.containsKey('model.encoder.layers.0.self_attn.k_proj.bias'),
          isFalse);
      // alignment_heads dropped (never a registered param).
      expect(params.keys.any((String k) => k.contains('alignment_heads')),
          isFalse);
    });

    test('encoder forward matches the mlx-whisper golden', () {
      final model = _loadFixture('whisper_fixture');
      final g = GoldenCase.load('whisper_encoder', subdir: 'whisper');
      final out = model.encoder(g.input(0));
      expectAllClose(out, g.output(0), atol: g.atol, rtol: g.rtol);
      out.dispose();
      g.dispose();
    });

    test('decoder prefill logits match the golden', () {
      final model = _loadFixture('whisper_fixture');
      final g = GoldenCase.load('whisper_decoder_prefill', subdir: 'whisper');
      final caches = <WhisperLayerCache>[
        for (var i = 0; i < model.config.decoderLayers; i++)
          WhisperLayerCache(),
      ];
      final hidden = model.decoder(
        g.named('in_tokens'),
        startPosition: 0,
        encoderHidden: g.named('in_xa'),
        caches: caches,
      );
      final logits = model.decoder.projectToVocab(hidden);
      expectAllClose(logits, g.output(0), atol: g.atol, rtol: g.rtol);
      hidden.dispose();
      logits.dispose();
      for (final c in caches) {
        c.dispose();
      }
      g.dispose();
    });

    test('5-step greedy continuation matches tokens + per-step logits', () {
      final model = _loadFixture('whisper_fixture');
      final g = GoldenCase.load('whisper_decoder_greedy', subdir: 'whisper');
      final prompt = g.named('in_tokens');
      final xa = g.named('in_xa');
      final promptLen = prompt.shape[1];

      final caches = <WhisperLayerCache>[
        for (var i = 0; i < model.config.decoderLayers; i++)
          WhisperLayerCache(),
      ];

      var hidden = model.decoder(prompt, startPosition: 0,
          encoderHidden: xa, caches: caches);
      var full = model.decoder.projectToVocab(hidden);
      hidden.dispose();
      var cur = _lastRow(full);
      full.dispose();

      final tokens = <int>[];
      final rows = <MlxArray>[];
      const steps = 5;
      for (var step = 0; step < steps; step++) {
        rows.add(cur);
        final t = _argMaxInt(cur);
        tokens.add(t);
        final tokArr =
            MlxArray.fromInt32(Int32List.fromList(<int>[t]), <int>[1, 1]);
        hidden = model.decoder(tokArr,
            startPosition: promptLen + step, encoderHidden: xa, caches: caches);
        tokArr.dispose();
        final fl = model.decoder.projectToVocab(hidden);
        hidden.dispose();
        cur = _lastRow(fl);
        fl.dispose();
      }
      cur.dispose(); // the unused 6th row

      expect(tokens, g.named('out_token_ids').toInt32List());

      final stackedRows = stacked(rows, axis: 0); // [5, vocab]
      expectAllClose(stackedRows, g.named('out_step_logits'),
          atol: g.atol, rtol: g.rtol);

      stackedRows.dispose();
      for (final r in rows) {
        r.dispose();
      }
      for (final c in caches) {
        c.dispose();
      }
      g.dispose();
    });

    test('a renamed checkpoint key makes the strict update throw', () {
      expect(
        () => _loadFixture('whisper_fixture_badkey'),
        throwsA(
          isA<ArgumentError>().having(
            (ArgumentError e) => e.toString(),
            'message',
            allOf(
              contains('model.encoder.layer_norm.wght'),
              contains('model.encoder.layer_norm.weight'),
            ),
          ),
        ),
      );
    });
  });

  // Definitive dual-layout test against the REAL openai/whisper-tiny checkpoint
  // (HF layout, real keys) plus the first real transcript. Skipped by default
  // (~151 MB download); run with `dart test -t weights --run-skipped`.
  group('WhisperModel real openai/whisper-tiny', () {
    test('fromDirectory (HF layout) + generate() transcribes false-turn.wav',
        () async {
      const repo = 'openai/whisper-tiny';
      final cacheDir = Directory('.cache/models/whisper-tiny');
      cacheDir.createSync(recursive: true);
      const files = <String>[
        'config.json',
        'model.safetensors',
        'tokenizer.json',
        'tokenizer_config.json',
        'generation_config.json',
        'special_tokens_map.json',
      ];
      for (final name in files) {
        final f = File('${cacheDir.path}/$name');
        if (f.existsSync()) continue;
        final res = await Process.run('curl', <String>[
          '-fSL',
          '-o',
          f.path,
          'https://huggingface.co/$repo/resolve/main/$name',
        ]);
        expect(res.exitCode, 0, reason: 'download $name failed: ${res.stderr}');
      }

      final loadWatch = Stopwatch()..start();
      final model = await WhisperModel.fromDirectory(cacheDir);
      loadWatch.stop();

      final audio = await loadAudioMono16k(fixturePath('false-turn.wav'));

      final genWatch = Stopwatch()..start();
      final output = model.generate(
        audio,
        params: const SttGenerateParameters(language: 'en'),
      );
      genWatch.stop();

      final durationSeconds = audio.length / 16000.0;
      // ignore: avoid_print
      print('--- Whisper-tiny real-model smoke ---');
      // ignore: avoid_print
      print('audio: ${durationSeconds.toStringAsFixed(2)} s | '
          'load: ${loadWatch.elapsedMilliseconds} ms | '
          'generate: ${genWatch.elapsedMilliseconds} ms');
      // ignore: avoid_print
      print('transcript: ${output.text}');

      expect(output.text.trim(), isNotEmpty);
      expect(output.text.codeUnits.every((int c) => c < 128), isTrue,
          reason: 'transcript should be all-ASCII English');
      final words = output.text
          .trim()
          .split(RegExp(r'\s+'))
          .where((String w) => w.isNotEmpty);
      expect(words.length, greaterThanOrEqualTo(5),
          reason: 'expected >= 5 words, got: ${output.text}');
    }, tags: <String>['weights'], timeout: const Timeout(Duration(minutes: 10)));
  });

  // f16 end-to-end: mlx-community/whisper-tiny-fp16 ships F16 safetensors in the
  // OpenAI/mlx-whisper (`.blocks.`) layout with NO tokenizer.json. STT.loadModel
  // must (1) dispatch to Whisper, (2) load the f16 weights + synthesise the f16
  // encoder sinusoid (the f16 dtype cast), and (3) fetch the tokenizer from the
  // sibling openai/whisper-medium repo (vocab 51865). Skipped by default (real
  // download); run with `dart test -t weights --run-skipped`.
  group('WhisperModel real mlx-community/whisper-tiny-fp16 (f16 + fallback)',
      () {
    test('STT.loadModel dispatch + f16 mlx-whisper layout + tokenizer fallback '
        '+ generate', () async {
      final loaded = await STT.loadModel('mlx-community/whisper-tiny-fp16');
      final model = loaded as WhisperModel;

      final audio = await loadAudioMono16k(fixturePath('false-turn.wav'));
      final output = model.generate(
        audio,
        params: const SttGenerateParameters(language: 'en'),
      );

      // ignore: avoid_print
      print('--- Whisper-tiny-fp16 (f16) smoke ---\ntranscript: ${output.text}');

      expect(output.text.trim(), isNotEmpty);
      // f16 arithmetic differs slightly from fp32 but stays recognizable
      // English about a cast-iron skillet.
      final lower = output.text.toLowerCase();
      expect(lower.contains('skillet') || lower.contains('cast iron'), isTrue,
          reason: 'expected the f16 transcript to be coherent English, '
              'got: ${output.text}');
    }, tags: <String>['weights'], timeout: const Timeout(Duration(minutes: 10)));
  });
}
