/// Whisper model tests: dual-layout sanitize, sinusoid + causal-mask math, the
/// synthetic mlx-whisper-layout fixture (encoder / decoder-prefill / greedy KV
/// cache goldens from mlx-whisper), the strict-update negative test, and the
/// real openai/whisper-tiny load + transcript smoke (tagged `weights`).
library;

import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:mlx/mlx.dart';
import 'package:mlx_audio/mlx_audio.dart'
    show STT, loadAudioMono16k, normalizeTranscript, SttGenerateParameters;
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

  // Construction-time quantization selection (OUR EXTENSION). Network-free:
  // exercises the QuantizationContext-threaded constructors WITHOUT binding real
  // weights — just proves the RIGHT modules become quantized and the tied-head
  // projection routes correctly. The real numerics live in the weights-tagged
  // 4-bit e2e (whisper-tiny-mlx-4bit) and the Q1 quantized-layer goldens.
  group('WhisperModel quantized construction (context selection)', () {
    // A tiny whisper whose every in-dim is a multiple of the group size (so the
    // packed placeholders are constructible): d_model 64, ffn 256, both // 64.
    final tinyCfg = WhisperConfig.fromJson(const <String, Object?>{
      'model_type': 'whisper',
      'n_audio_state': 64,
      'n_audio_head': 2,
      'n_audio_layer': 2,
      'n_text_state': 64,
      'n_text_head': 2,
      'n_text_layer': 2,
      'n_mels': 80,
      'n_audio_ctx': 64,
      'n_text_ctx': 64,
      'n_vocab': 128,
    });

    // Every dense/embedding leaf path of the float model — the set a checkpoint
    // that quantized all Linears (+ the tied table) would carry `.scales` for.
    Set<String> densePaths(WhisperModel m, {required bool includeEmbedTokens}) {
      return <String>{
        for (final e in m.leafModules().entries)
          if (e.value is Linear ||
              (includeEmbedTokens && e.key == 'model.decoder.embed_tokens'))
            e.key,
      };
    }

    QuantizationContext ctxFor(WhisperConfig cfg,
        {required bool includeEmbedTokens}) {
      final scan = WhisperModel(cfg);
      final keys = densePaths(scan, includeEmbedTokens: includeEmbedTokens);
      return QuantizationContext(
        config: const PerLayerQuantization(
            defaultQuantization: Quantization(groupSize: 64, bits: 4)),
        scalesKeys: keys,
      );
    }

    test('attention + MLP Linears become QuantizedLinear; convs/norms stay float',
        () {
      final ctx = ctxFor(tinyCfg, includeEmbedTokens: false);
      final model = WhisperModel(tinyCfg, quant: ctx);
      final leaves = model.leafModules();

      // Every attention projection and MLP Linear -> QuantizedLinear.
      for (final path in const <String>[
        'model.encoder.layers.0.self_attn.q_proj',
        'model.encoder.layers.0.self_attn.k_proj',
        'model.encoder.layers.0.fc1',
        'model.encoder.layers.1.fc2',
        'model.decoder.layers.0.self_attn.v_proj',
        'model.decoder.layers.0.encoder_attn.out_proj',
        'model.decoder.layers.1.fc1',
      ]) {
        expect(leaves[path], isA<QuantizedLinear>(), reason: path);
      }
      // Convs, layer norms, and positional/token embeddings stay float.
      expect(leaves['model.encoder.conv1'], isA<Conv1d>());
      expect(leaves['model.encoder.layers.0.self_attn_layer_norm'],
          isA<LayerNorm>());
      expect(leaves['model.decoder.embed_tokens'], isA<Embedding>());
      expect(leaves['model.decoder.embed_positions'], isA<Embedding>());
      expect(leaves['model.decoder.embed_tokens'], isNot(isA<QuantizedEmbedding>()));
    });

    test('float tied head: projectToVocab uses the plain matmul path', () {
      final ctx = ctxFor(tinyCfg, includeEmbedTokens: false);
      final model = WhisperModel(tinyCfg, quant: ctx);
      final hidden = zeros(<int>[1, 3, tinyCfg.dModel]);
      final logits = model.decoder.projectToVocab(hidden);
      expect(logits.shape, <int>[1, 3, tinyCfg.vocabSize]);
      hidden.dispose();
      logits.dispose();
    });

    test('quantized tied head routes through QuantizedEmbedding.asLinear', () {
      // OUR EXTENSION: a checkpoint that also quantized the tied table.
      final ctx = ctxFor(tinyCfg, includeEmbedTokens: true);
      final model = WhisperModel(tinyCfg, quant: ctx);
      expect(model.decoder.embedTokens, isA<QuantizedEmbedding>());
      // asLinear on the packed table yields [.., vocab] (the float branch would
      // matmul against the packed [vocab, dims*bits/32] weight and shape-fail).
      final hidden = zeros(<int>[1, 3, tinyCfg.dModel]);
      final logits = model.decoder.projectToVocab(hidden);
      expect(logits.shape, <int>[1, 3, tinyCfg.vocabSize]);
      hidden.dispose();
      logits.dispose();
    });

    test('a plain (no-quant) config builds an all-float model', () {
      final model = WhisperModel(tinyCfg);
      expect(model.leafModules()['model.encoder.layers.0.fc1'], isA<Linear>());
      expect(model.leafModules()['model.encoder.layers.0.fc1'],
          isNot(isA<QuantizedLinear>()));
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

  // 4-BIT END-TO-END (OUR EXTENSION). mlx-community/whisper-tiny-mlx-4bit ships a
  // quantized `model.safetensors` (mlx-whisper `blocks.` layout + quantization
  // {bits:4, group_size:64}) with NO tokenizer.json (vocab 51865 ->
  // openai/whisper-medium fallback). fromDirectory must build QuantizedLinears
  // via the context, bind the packed keys strict, and transcribe — while the
  // loader's `*.safetensors` glob skips a bogus weights.npz we drop alongside
  // (the real repo ships a redundant one). Transcript parity vs the committed
  // python mlx-whisper oracle: normalized-exact. Skipped by default (~50 MB +
  // tokenizer); run with `dart test -t weights --run-skipped`.
  group('WhisperModel real mlx-community/whisper-tiny-mlx-4bit (4-bit e2e)', () {
    test('fromDirectory (quantized) + generate() matches the mlx-whisper oracle',
        () async {
      const repo = 'mlx-community/whisper-tiny-mlx-4bit';
      final cacheDir = Directory('.cache/models/whisper-tiny-4bit');
      cacheDir.createSync(recursive: true);
      // Only config + safetensors (the repo also ships a redundant weights.npz,
      // which we do NOT fetch).
      for (final name in const <String>['config.json', 'model.safetensors']) {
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
      // Drop a bogus weights.npz next to the safetensors: the loader's
      // `*.safetensors` glob must skip it (loadSafetensors would choke on this
      // content), so a successful load DEMONSTRATES the exclusion rather than
      // merely asserting it.
      File('${cacheDir.path}/weights.npz')
          .writeAsBytesSync(const <int>[0x50, 0x4b, 0x03, 0x04, 0, 0, 0, 0]);

      final modelBytes =
          File('${cacheDir.path}/model.safetensors').lengthSync();

      final loadWatch = Stopwatch()..start();
      // Strict quantized load: tokenizer fallback -> openai/whisper-medium
      // (n_vocab 51865). Packed keys bind via the construction-time context.
      final model = await WhisperModel.fromDirectory(cacheDir);
      loadWatch.stop();

      final audio = await loadAudioMono16k(fixturePath('false-turn.wav'));
      final genWatch = Stopwatch()..start();
      final output = model.generate(
        audio,
        params: const SttGenerateParameters(language: 'en', temperature: 0.0),
      );
      genWatch.stop();

      // Oracle: python mlx-whisper single-30s-window greedy decode
      // (without_timestamps) on the SAME quantized repo — apples-to-apples with
      // this port's Swift-faithful text-only decoder (the high-level
      // transcribe() re-windows per segment and would shift one token; see
      // doc/PORT_NOTES.md). Committed by tools/oracle/gen_whisper_4bit_oracle.py.
      final oracleFile =
          File('test/goldens/e2e/whisper/whisper_tiny_4bit_falseturn.json');
      final oracle = (jsonDecode(
              oracleFile.existsSync()
                  ? oracleFile.readAsStringSync()
                  : File('packages/mlx_audio/test/goldens/e2e/whisper/'
                          'whisper_tiny_4bit_falseturn.json')
                      .readAsStringSync()) as Map)
          .cast<String, Object?>();
      final oracleText = oracle['text'] as String;

      final audioSeconds = audio.length / model.sampleRate;
      // ignore: avoid_print
      print('--- Whisper-tiny-mlx-4bit (4-bit) e2e ---\n'
          'model.safetensors: ${(modelBytes / 1e6).toStringAsFixed(1)} MB | '
          'load: ${loadWatch.elapsedMilliseconds} ms | '
          'generate: ${genWatch.elapsedMilliseconds} ms | '
          'audio: ${audioSeconds.toStringAsFixed(2)} s | '
          'peak: ${output.peakMemoryUsage.toStringAsFixed(3)} GB\n'
          '  oracle: $oracleText\n'
          '  dart  : ${output.text}');

      // Both greedy on identical quantized weights -> normalized-exact.
      expect(normalizeTranscript(output.text), normalizeTranscript(oracleText),
          reason: 'quantized transcript must match the mlx-whisper oracle '
              'exactly (both greedy). oracle="$oracleText" '
              'dart="${output.text}"');
    }, tags: <String>['weights'], timeout: const Timeout(Duration(minutes: 15)));
  });
}
