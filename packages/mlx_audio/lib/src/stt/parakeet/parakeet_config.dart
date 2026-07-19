/// Parakeet model configuration parsing.
///
/// Dart port of `ParakeetConfig.swift` (the config structs, variant resolver,
/// and TDT parser) plus the JSON scrubber from `ParakeetModel.swift`
/// (`normalizedConfigData`, ~line 934). Field names, defaults, and the variant
/// resolution rules follow the Swift 1:1; the JSON keys match a NeMo-exported
/// `config.json` (see `test/fixtures/parakeet_tdt_0_6b_v2_config.json`).
///
/// Only the TDT variant is fully constructed (that is the target for this port);
/// the [ParakeetVariant] enum stays extensible for the other NeMo families.
library;

import 'dart:convert';

import 'package:mlx/mlx.dart';

/// Which NeMo ASR family a `config.json` describes (ParakeetConfig.swift
/// `ParakeetVariant`).
enum ParakeetVariant { tdt, tdtCtc, rnnt, ctc }

/// Raised for an unsupported model target or a missing required config field
/// (ParakeetConfig.swift `ParakeetConfigError`).
class ParakeetConfigException implements Exception {
  ParakeetConfigException(this.message);
  final String message;
  @override
  String toString() => 'ParakeetConfigException: $message';
}

// --- Typed JSON accessors (strict-cast friendly) ----------------------------

int _int(Map<String, Object?> m, String key) => (m[key]! as num).toInt();

int? _intOrNull(Map<String, Object?> m, String key) =>
    (m[key] as num?)?.toInt();

double _double(Map<String, Object?> m, String key) =>
    (m[key]! as num).toDouble();

double _doubleOr(Map<String, Object?> m, String key, double fallback) =>
    (m[key] as num?)?.toDouble() ?? fallback;

int _intOr(Map<String, Object?> m, String key, int fallback) =>
    (m[key] as num?)?.toInt() ?? fallback;

bool _boolOr(Map<String, Object?> m, String key, {required bool fallback}) =>
    (m[key] as bool?) ?? fallback;

String _string(Map<String, Object?> m, String key) => m[key]! as String;

Map<String, Object?> _obj(Map<String, Object?> m, String key) =>
    (m[key]! as Map).cast<String, Object?>();

Map<String, Object?>? _objOrNull(Map<String, Object?> m, String key) {
  final v = m[key];
  return v is Map ? v.cast<String, Object?>() : null;
}

/// Preprocessor / feature-extraction config (ParakeetConfig.swift
/// `ParakeetPreprocessConfig`). Optional fields fall back to the Swift defaults.
class PreprocessConfig {
  PreprocessConfig({
    required this.sampleRate,
    required this.normalize,
    required this.windowSize,
    required this.windowStride,
    required this.window,
    required this.features,
    required this.nFft,
    required this.dither,
    this.padTo = 0,
    this.padValue = 0,
    this.preemph = 0.97,
    this.logZeroGuardValue = _defaultLogZeroGuard,
  });

  // 2^-24 — ParakeetConfig.swift:44 `pow(2, -24)`.
  static const double _defaultLogZeroGuard = 5.960464477539063e-08;

  final int sampleRate;
  final String normalize;
  final double windowSize;
  final double windowStride;
  final String window;
  final int features;
  final int nFft;
  final double dither;
  final int padTo;
  final double padValue;
  final double preemph;
  final double logZeroGuardValue;

  /// `int(windowSize * sampleRate)` (ParakeetConfig.swift:76).
  int get winLength => (windowSize * sampleRate).toInt();

  /// `int(windowStride * sampleRate)` (ParakeetConfig.swift:80).
  int get hopLength => (windowStride * sampleRate).toInt();

  factory PreprocessConfig.fromJson(Map<String, Object?> json) =>
      PreprocessConfig(
        sampleRate: _int(json, 'sample_rate'),
        normalize: _string(json, 'normalize'),
        windowSize: _double(json, 'window_size'),
        windowStride: _double(json, 'window_stride'),
        window: _string(json, 'window'),
        features: _int(json, 'features'),
        nFft: _int(json, 'n_fft'),
        dither: _double(json, 'dither'),
        padTo: _intOr(json, 'pad_to', 0),
        padValue: _doubleOr(json, 'pad_value', 0),
        preemph: _doubleOr(json, 'preemph', 0.97),
        logZeroGuardValue:
            _doubleOr(json, 'log_zero_guard_value', _defaultLogZeroGuard),
      );
}

/// Conformer encoder config (ParakeetConfig.swift `ParakeetConformerConfig`).
class EncoderConfig {
  EncoderConfig({
    required this.featIn,
    required this.nLayers,
    required this.dModel,
    required this.nHeads,
    required this.ffExpansionFactor,
    required this.subsamplingFactor,
    required this.selfAttentionModel,
    required this.subsampling,
    required this.convKernelSize,
    required this.subsamplingConvChannels,
    required this.posEmbMaxLen,
    this.causalDownsampling = false,
    this.useBias = true,
    this.xscaling = false,
    this.subsamplingConvChunkingFactor = 1,
  });

  final int featIn;
  final int nLayers;
  final int dModel;
  final int nHeads;
  final int ffExpansionFactor;
  final int subsamplingFactor;
  final String selfAttentionModel;
  final String subsampling;
  final int convKernelSize;
  final int subsamplingConvChannels;
  final int posEmbMaxLen;
  final bool causalDownsampling;
  final bool useBias;
  final bool xscaling;
  final int subsamplingConvChunkingFactor;

  factory EncoderConfig.fromJson(Map<String, Object?> json) => EncoderConfig(
        featIn: _int(json, 'feat_in'),
        nLayers: _int(json, 'n_layers'),
        dModel: _int(json, 'd_model'),
        nHeads: _int(json, 'n_heads'),
        ffExpansionFactor: _int(json, 'ff_expansion_factor'),
        subsamplingFactor: _int(json, 'subsampling_factor'),
        selfAttentionModel: _string(json, 'self_attention_model'),
        subsampling: _string(json, 'subsampling'),
        convKernelSize: _int(json, 'conv_kernel_size'),
        subsamplingConvChannels: _int(json, 'subsampling_conv_channels'),
        posEmbMaxLen: _int(json, 'pos_emb_max_len'),
        causalDownsampling:
            _boolOr(json, 'causal_downsampling', fallback: false),
        useBias: _boolOr(json, 'use_bias', fallback: true),
        xscaling: _boolOr(json, 'xscaling', fallback: false),
        subsamplingConvChunkingFactor:
            _intOr(json, 'subsampling_conv_chunking_factor', 1),
      );
}

/// Prediction-network (RNN-T decoder `prednet`) config surface
/// (NemoRNNTConfig.swift `NemoPredictNetworkConfig`). Fields only — the decoder
/// logic lives in Task 5b.
class PredictNetworkConfig {
  PredictNetworkConfig({
    required this.predHidden,
    required this.predRnnLayers,
    this.rnnHiddenSize,
  });

  final int predHidden;
  final int predRnnLayers;
  final int? rnnHiddenSize;

  factory PredictNetworkConfig.fromJson(Map<String, Object?> json) =>
      PredictNetworkConfig(
        predHidden: _int(json, 'pred_hidden'),
        predRnnLayers: _int(json, 'pred_rnn_layers'),
        rnnHiddenSize: _intOrNull(json, 'rnn_hidden_size'),
      );
}

/// Joint-network config surface (NemoRNNTConfig.swift `NemoJointNetworkConfig`).
class JointNetworkConfig {
  JointNetworkConfig({
    required this.jointHidden,
    required this.activation,
    required this.encoderHidden,
    required this.predHidden,
  });

  final int jointHidden;
  final String activation;
  final int encoderHidden;
  final int predHidden;

  factory JointNetworkConfig.fromJson(Map<String, Object?> json) =>
      JointNetworkConfig(
        jointHidden: _int(json, 'joint_hidden'),
        activation: _string(json, 'activation'),
        encoderHidden: _int(json, 'encoder_hidden'),
        predHidden: _int(json, 'pred_hidden'),
      );
}

/// RNN-T predict (decoder) config surface (NemoRNNTConfig.swift
/// `NemoPredictConfig`). Fields only — decoder logic is Task 5b.
class PredictConfig {
  PredictConfig({
    required this.blankAsPad,
    required this.vocabSize,
    required this.prednet,
  });

  final bool blankAsPad;
  final int vocabSize;
  final PredictNetworkConfig prednet;

  factory PredictConfig.fromJson(Map<String, Object?> json) => PredictConfig(
        blankAsPad: _boolOr(json, 'blank_as_pad', fallback: true),
        vocabSize: _int(json, 'vocab_size'),
        prednet: PredictNetworkConfig.fromJson(_obj(json, 'prednet')),
      );
}

/// Joint config surface (NemoRNNTConfig.swift `NemoJointConfig`).
class JointConfig {
  JointConfig({
    required this.numClasses,
    required this.vocabulary,
    required this.jointnet,
    this.numExtraOutputs = 0,
  });

  final int numClasses;
  final List<String> vocabulary;
  final JointNetworkConfig jointnet;
  final int numExtraOutputs;

  factory JointConfig.fromJson(Map<String, Object?> json) => JointConfig(
        numClasses: _int(json, 'num_classes'),
        vocabulary: (json['vocabulary']! as List).cast<String>(),
        jointnet: JointNetworkConfig.fromJson(_obj(json, 'jointnet')),
        numExtraOutputs: _intOr(json, 'num_extra_outputs', 0),
      );
}

/// Greedy decoding config (ParakeetConfig.swift `ParakeetGreedyConfig`).
class GreedyConfig {
  GreedyConfig({this.maxSymbols});
  final int? maxSymbols;

  factory GreedyConfig.fromJson(Map<String, Object?> json) =>
      GreedyConfig(maxSymbols: _intOrNull(json, 'max_symbols'));
}

/// TDT decoding config (ParakeetConfig.swift `ParakeetTDTDecodingConfig`).
class TdtDecodingConfig {
  TdtDecodingConfig({
    required this.modelType,
    required this.durations,
    this.greedy,
  });

  final String modelType;
  final List<int> durations;
  final GreedyConfig? greedy;

  factory TdtDecodingConfig.fromJson(Map<String, Object?> json) {
    final greedy = _objOrNull(json, 'greedy');
    return TdtDecodingConfig(
      modelType: _string(json, 'model_type'),
      durations: (json['durations']! as List)
          .map((Object? e) => (e! as num).toInt())
          .toList(),
      greedy: greedy == null ? null : GreedyConfig.fromJson(greedy),
    );
  }
}

/// Resolves the NeMo family from the config `target` string and the presence of
/// `model_defaults.tdt_durations` (ParakeetConfig.swift `ParakeetVariantResolver`).
class ParakeetVariantResolver {
  static ParakeetVariant resolve({
    required String target,
    required bool hasTdtDurations,
  }) {
    const rnntTarget =
        'nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel';
    const hybridTarget =
        'nemo.collections.asr.models.hybrid_rnnt_ctc_bpe_models.EncDecHybridRNNTCTCBPEModel';
    const ctcTarget =
        'nemo.collections.asr.models.ctc_bpe_models.EncDecCTCModelBPE';

    if (target == rnntTarget && hasTdtDurations) return ParakeetVariant.tdt;
    if (target == hybridTarget && hasTdtDurations) return ParakeetVariant.tdtCtc;
    if (target == rnntTarget && !hasTdtDurations) return ParakeetVariant.rnnt;
    if (target == ctcTarget) return ParakeetVariant.ctc;

    throw ParakeetConfigException('Unsupported Parakeet model target: $target');
  }
}

/// Replaces the non-standard JSON float tokens some NeMo exports emit
/// (`-Infinity`, `Infinity`, `NaN`) with `null` so `jsonDecode` accepts the
/// text. Port of ParakeetModel.swift `normalizedConfigData` (~line 940); the
/// replacement order matters — `-Infinity` before `Infinity` so it is not left
/// as `-null`.
String scrubConfigJson(String text) => text
    .replaceAll('-Infinity', 'null')
    .replaceAll('Infinity', 'null')
    .replaceAll('NaN', 'null');

/// The fully-parsed TDT model config (ParakeetConfig.swift `ParakeetTDTConfig`).
///
/// [parse] scrubs the raw text, decodes it, resolves the variant, and (for the
/// TDT family) builds this. Non-TDT variants resolve but are not constructed
/// here — this port targets TDT only.
class ParakeetTdtConfig {
  ParakeetTdtConfig({
    required this.variant,
    required this.preprocessor,
    required this.encoder,
    required this.decoder,
    required this.joint,
    required this.decoding,
    this.quantization,
  });

  final ParakeetVariant variant;
  final PreprocessConfig preprocessor;
  final EncoderConfig encoder;
  final PredictConfig decoder;
  final JointConfig joint;
  final TdtDecodingConfig decoding;

  /// The quantization block when the checkpoint is quantized, else `null`.
  ///
  /// Port of `ParakeetQuantizationConfig` (ParakeetModel.swift:1163-1195): the
  /// standard interleaved `quantization` object OR the flat `{group_size, bits}`
  /// fallback — both handled by [PerLayerQuantization.fromJson] via
  /// [parseQuantization]. (The config scrub already turned `-Infinity` etc. into
  /// `null` before this runs.)
  final PerLayerQuantization? quantization;

  /// Whether this config describes a quantized checkpoint.
  bool get isQuantized => quantization != null;

  static ParakeetTdtConfig parse(String jsonText) {
    final scrubbed = scrubConfigJson(jsonText);
    final map = (jsonDecode(scrubbed) as Map).cast<String, Object?>();

    final target = (map['target'] as String?) ?? '';
    final modelDefaults = _objOrNull(map, 'model_defaults');
    final hasTdt =
        modelDefaults != null && modelDefaults['tdt_durations'] != null;
    final variant =
        ParakeetVariantResolver.resolve(target: target, hasTdtDurations: hasTdt);

    if (variant != ParakeetVariant.tdt) {
      throw ParakeetConfigException(
        'ParakeetTdtConfig.parse only constructs the TDT variant (resolved '
        '$variant); other variants are not implemented.',
      );
    }

    final joint = _objOrNull(map, 'joint');
    if (joint == null) {
      throw ParakeetConfigException('Missing required Parakeet config field: joint');
    }

    return ParakeetTdtConfig(
      variant: variant,
      preprocessor: PreprocessConfig.fromJson(_obj(map, 'preprocessor')),
      encoder: EncoderConfig.fromJson(_obj(map, 'encoder')),
      decoder: PredictConfig.fromJson(_obj(map, 'decoder')),
      joint: JointConfig.fromJson(joint),
      decoding: TdtDecodingConfig.fromJson(_obj(map, 'decoding')),
      quantization: parseQuantization(map),
    );
  }
}
