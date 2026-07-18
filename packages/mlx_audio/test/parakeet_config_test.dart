import 'dart:io';

import 'package:mlx_audio/mlx_audio.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

void main() {
  group('ParakeetTdtConfig.parse (real parakeet-tdt-0.6b-v2 config)', () {
    late ParakeetTdtConfig config;

    setUpAll(() {
      final text =
          File(fixturePath('parakeet_tdt_0_6b_v2_config.json')).readAsStringSync();
      config = ParakeetTdtConfig.parse(text);
    });

    test('variant resolves to tdt', () {
      expect(config.variant, ParakeetVariant.tdt);
    });

    test('preprocessor fields', () {
      final p = config.preprocessor;
      expect(p.features, 128);
      expect(p.nFft, 512);
      expect(p.sampleRate, 16000);
      expect(p.window, 'hann');
      expect(p.normalize, 'per_feature');
      expect(p.winLength, 400); // int(0.025 * 16000)
      expect(p.hopLength, 160); // int(0.010 * 16000)
      // Absent in the config JSON -> Swift defaults.
      expect(p.preemph, closeTo(0.97, 1e-9));
      expect(p.padTo, 0);
    });

    test('encoder fields', () {
      final e = config.encoder;
      expect(e.featIn, 128);
      expect(e.nLayers, 24);
      expect(e.dModel, 1024);
      expect(e.nHeads, 8);
      expect(e.subsamplingFactor, 8);
      expect(e.selfAttentionModel, 'rel_pos');
      expect(e.subsampling, 'dw_striding');
      expect(e.convKernelSize, 9);
      expect(e.subsamplingConvChannels, 256);
      expect(e.posEmbMaxLen, 5000);
      expect(e.ffExpansionFactor, 4);
      expect(e.useBias, isFalse);
      expect(e.xscaling, isFalse);
      expect(e.causalDownsampling, isFalse);
    });

    test('decoder / joint surface fields', () {
      expect(config.decoder.vocabSize, 1024);
      expect(config.joint.numClasses, 1024);
      expect(config.joint.vocabulary.length, 1024);
      expect(config.joint.jointnet.encoderHidden, 1024);
    });

    test('tdt decoding fields', () {
      expect(config.decoding.modelType, 'tdt');
      expect(config.decoding.durations, [0, 1, 2, 3, 4]);
      expect(config.decoding.greedy?.maxSymbols, 10);
    });
  });

  group('ParakeetVariantResolver', () {
    test('rnnt target + tdt_durations -> tdt', () {
      expect(
        ParakeetVariantResolver.resolve(
          target: 'nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel',
          hasTdtDurations: true,
        ),
        ParakeetVariant.tdt,
      );
    });

    test('hybrid target + tdt_durations -> tdtCtc', () {
      expect(
        ParakeetVariantResolver.resolve(
          target:
              'nemo.collections.asr.models.hybrid_rnnt_ctc_bpe_models.EncDecHybridRNNTCTCBPEModel',
          hasTdtDurations: true,
        ),
        ParakeetVariant.tdtCtc,
      );
    });

    test('rnnt target without tdt_durations -> rnnt', () {
      expect(
        ParakeetVariantResolver.resolve(
          target: 'nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel',
          hasTdtDurations: false,
        ),
        ParakeetVariant.rnnt,
      );
    });

    test('ctc target -> ctc', () {
      expect(
        ParakeetVariantResolver.resolve(
          target: 'nemo.collections.asr.models.ctc_bpe_models.EncDecCTCModelBPE',
          hasTdtDurations: false,
        ),
        ParakeetVariant.ctc,
      );
    });

    test('unknown target throws', () {
      expect(
        () => ParakeetVariantResolver.resolve(
            target: 'some.unknown.Model', hasTdtDurations: false),
        throwsA(isA<ParakeetConfigException>()),
      );
    });
  });

  group('scrubConfigJson', () {
    test('replaces -Infinity / Infinity / NaN tokens with null', () {
      const raw = '{"a": -Infinity, "b": Infinity, "c": NaN, "d": 1.5}';
      final scrubbed = scrubConfigJson(raw);
      expect(scrubbed.contains('Infinity'), isFalse);
      expect(scrubbed.contains('NaN'), isFalse);
      // The scrubbed text must be valid JSON that decodes.
      expect(scrubbed, '{"a": null, "b": null, "c": null, "d": 1.5}');
    });

    test('parse tolerates -Infinity in the config text', () {
      // Mirrors real NeMo exports where non-standard float tokens live in
      // optimizer/augment blocks that the parser ignores; scrubbing turns them
      // into valid JSON so decoding of the fields we DO read still succeeds.
      const raw = '''
      {
        "target": "nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel",
        "model_defaults": {"tdt_durations": [0, 1, 2, 3, 4]},
        "optim": {"sched": {"min_lr": -Infinity, "warmup": NaN}},
        "preprocessor": {"sample_rate": 16000, "normalize": "per_feature",
          "window_size": 0.025, "window_stride": 0.01, "window": "hann",
          "features": 128, "n_fft": 512, "dither": 0.0},
        "encoder": {"feat_in": 128, "n_layers": 2, "d_model": 128, "n_heads": 4,
          "ff_expansion_factor": 4, "subsampling_factor": 8,
          "self_attention_model": "rel_pos", "subsampling": "dw_striding",
          "conv_kernel_size": 9, "subsampling_conv_channels": 32,
          "pos_emb_max_len": 5000},
        "decoder": {"blank_as_pad": true, "vocab_size": 1024,
          "prednet": {"pred_hidden": 640, "pred_rnn_layers": 1}},
        "joint": {"num_classes": 1024, "vocabulary": ["a", "b"],
          "jointnet": {"joint_hidden": 640, "activation": "relu",
            "encoder_hidden": 1024, "pred_hidden": 640}},
        "decoding": {"model_type": "tdt", "durations": [0, 1, 2, 3, 4],
          "greedy": {"max_symbols": 10}}
      }
      ''';
      final config = ParakeetTdtConfig.parse(raw);
      expect(config.variant, ParakeetVariant.tdt);
      expect(config.preprocessor.dither, 0.0);
    });
  });
}
