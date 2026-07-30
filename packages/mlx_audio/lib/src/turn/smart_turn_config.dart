/// Smart Turn v3.2 configuration parsing.
///
/// Dart port of `SmartTurnConfig.swift`. The checkpoint's `config.json`
/// (`mlx-community/smart-turn-v3`, pinned by `smart_turn_weights.dart`) carries
/// two nested blocks — [SmartTurnEncoderConfig] (the Whisper-style encoder) and
/// [SmartTurnProcessorConfig] (the log-mel front-end) — plus three flat
/// compatibility keys the conversion script emits (`sample_rate`,
/// `max_audio_seconds`, `threshold`).
///
/// Every field is optional in JSON: the Swift `init(from:)` uses
/// `decodeIfPresent(...) ?? default`, so [fromJson] mirrors that with the same
/// defaults. When `processor_config` is absent it is SYNTHESIZED from the flat
/// keys and the encoder's mel-bin count, exactly as `SmartTurnConfig.swift`
/// does (SmartTurnConfig.swift:176-185).
library;

import 'dart:convert';

// --- Typed JSON accessors (strict-cast friendly) ----------------------------

int _int(Map<String, Object?> m, String key, int fallback) =>
    (m[key] as num?)?.toInt() ?? fallback;

double _double(Map<String, Object?> m, String key, double fallback) =>
    (m[key] as num?)?.toDouble() ?? fallback;

bool _bool(Map<String, Object?> m, String key, bool fallback) =>
    m[key] as bool? ?? fallback;

String _string(Map<String, Object?> m, String key, String fallback) =>
    m[key] as String? ?? fallback;

Map<String, Object?>? _map(Map<String, Object?> m, String key) {
  final v = m[key];
  if (v is! Map) return null;
  return v.cast<String, Object?>();
}

/// The Whisper-style audio encoder hyper-parameters
/// (`SmartTurnEncoderConfig`). Defaults match `mlx-community/smart-turn-v3`.
class SmartTurnEncoderConfig {
  const SmartTurnEncoderConfig({
    this.modelType = 'smart_turn_encoder',
    this.numMelBins = 80,
    this.maxSourcePositions = 400,
    this.dModel = 384,
    this.encoderAttentionHeads = 6,
    this.encoderLayers = 4,
    this.encoderFfnDim = 1536,
    this.kProjBias = false,
  });

  final String modelType;

  /// Mel bins fed to `conv1` — also the front-end's `nMels`.
  final int numMelBins;

  /// Learned positional-embedding rows: 800 mel frames stride-2 downsampled by
  /// `conv2` gives exactly 400 encoder positions.
  final int maxSourcePositions;

  final int dModel;
  final int encoderAttentionHeads;
  final int encoderLayers;
  final int encoderFfnDim;

  /// Whisper's `k_proj` carries no bias; kept configurable to match upstream.
  final bool kProjBias;

  /// Parses an `encoder_config` block; every key falls back to its default.
  factory SmartTurnEncoderConfig.fromJson(Map<String, Object?> json) =>
      SmartTurnEncoderConfig(
        modelType: _string(json, 'model_type', 'smart_turn_encoder'),
        numMelBins: _int(json, 'num_mel_bins', 80),
        maxSourcePositions: _int(json, 'max_source_positions', 400),
        dModel: _int(json, 'd_model', 384),
        encoderAttentionHeads: _int(json, 'encoder_attention_heads', 6),
        encoderLayers: _int(json, 'encoder_layers', 4),
        encoderFfnDim: _int(json, 'encoder_ffn_dim', 1536),
        kProjBias: _bool(json, 'k_proj_bias', false),
      );
}

/// The log-mel front-end hyper-parameters (`SmartTurnProcessorConfig`).
///
/// These are the knobs `smart_turn_dsp.dart` / `smart_turn_features.dart`
/// consume. The defaults are the 8 s @ 16 kHz Whisper-style window: 128000
/// samples in, `[80, 800]` features out.
class SmartTurnProcessorConfig {
  const SmartTurnProcessorConfig({
    this.samplingRate = 16000,
    this.maxAudioSeconds = 8,
    this.nFft = 400,
    this.hopLength = 160,
    this.nMels = 80,
    this.normalizeAudio = true,
    this.threshold = 0.5,
  });

  final int samplingRate;

  /// Analysis window in seconds; clips are left-padded / tail-trimmed to it.
  final int maxAudioSeconds;

  final int nFft;
  final int hopLength;
  final int nMels;

  /// `do_normalize` — z-norm the (already padded) buffer before the STFT.
  final bool normalizeAudio;

  /// Endpoint decision threshold on the model's sigmoid output.
  final double threshold;

  /// Samples in one analysis window (`maxAudioSeconds * samplingRate`) — 128000.
  int get maxSamples => maxAudioSeconds * samplingRate;

  /// Mel frames the encoder expects (`maxSamples / hopLength`) — 800.
  int get targetFrames => maxSamples ~/ hopLength;

  /// Parses a `processor_config` block; every key falls back to its default.
  factory SmartTurnProcessorConfig.fromJson(Map<String, Object?> json) =>
      SmartTurnProcessorConfig(
        samplingRate: _int(json, 'sampling_rate', 16000),
        maxAudioSeconds: _int(json, 'max_audio_seconds', 8),
        nFft: _int(json, 'n_fft', 400),
        hopLength: _int(json, 'hop_length', 160),
        nMels: _int(json, 'n_mels', 80),
        normalizeAudio: _bool(json, 'normalize_audio', true),
        threshold: _double(json, 'threshold', 0.5),
      );
}

/// Top-level Smart Turn checkpoint configuration (`SmartTurnConfig`).
class SmartTurnConfig {
  SmartTurnConfig({
    this.modelType = 'smart_turn',
    this.architecture = 'smart_turn',
    this.dtype = 'float32',
    this.encoderConfig = const SmartTurnEncoderConfig(),
    SmartTurnProcessorConfig? processorConfig,
    this.sampleRate = 16000,
    this.maxAudioSeconds = 8,
    this.threshold = 0.5,
  }) : processorConfig = processorConfig ??
            SmartTurnProcessorConfig(
              samplingRate: sampleRate,
              maxAudioSeconds: maxAudioSeconds,
              nMels: encoderConfig.numMelBins,
              threshold: threshold,
            );

  final String modelType;
  final String architecture;

  /// `float32` or `float16` — the weight/compute dtype the model runs in.
  final String dtype;

  final SmartTurnEncoderConfig encoderConfig;
  final SmartTurnProcessorConfig processorConfig;

  // Flat compatibility keys emitted by the conversion script. They seed
  // [processorConfig] when the nested block is missing.
  final int sampleRate;
  final int maxAudioSeconds;
  final double threshold;

  /// Parses a decoded `config.json` map.
  factory SmartTurnConfig.fromJson(Map<String, Object?> json) {
    final encoder = _map(json, 'encoder_config');
    final processor = _map(json, 'processor_config');
    return SmartTurnConfig(
      modelType: _string(json, 'model_type', 'smart_turn'),
      architecture: _string(json, 'architecture', 'smart_turn'),
      dtype: _string(json, 'dtype', 'float32'),
      encoderConfig: encoder == null
          ? const SmartTurnEncoderConfig()
          : SmartTurnEncoderConfig.fromJson(encoder),
      // null here routes through the constructor's synthesis from the flat
      // keys + numMelBins (SmartTurnConfig.swift:176-185).
      processorConfig: processor == null
          ? null
          : SmartTurnProcessorConfig.fromJson(processor),
      sampleRate: _int(json, 'sample_rate', 16000),
      maxAudioSeconds: _int(json, 'max_audio_seconds', 8),
      threshold: _double(json, 'threshold', 0.5),
    );
  }

  /// Parses raw `config.json` text.
  factory SmartTurnConfig.parse(String text) => SmartTurnConfig.fromJson(
      (jsonDecode(text) as Map).cast<String, Object?>());
}
