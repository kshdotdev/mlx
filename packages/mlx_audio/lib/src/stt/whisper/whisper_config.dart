/// Whisper model configuration parsing.
///
/// Dart port of `WhisperConfig.swift`. [WhisperConfig] resolves BOTH config
/// layouts Whisper ships in — the HuggingFace `transformers` keys
/// (`d_model`, `encoder_layers`, …) and the OpenAI / mlx-whisper keys
/// (`n_audio_state`, `n_audio_layer`, …) — via the exact fallback chains the
/// Swift `init(from:)` uses. [WhisperGenerationConfig] mirrors
/// `generation_config.json` (every field optional).
library;

import 'dart:convert';

import 'package:mlx/mlx.dart';

// --- Typed JSON accessors (strict-cast friendly) ----------------------------

int? _int(Map<String, Object?> m, String key) => (m[key] as num?)?.toInt();

bool? _bool(Map<String, Object?> m, String key) => m[key] as bool?;

String? _string(Map<String, Object?> m, String key) => m[key] as String?;

/// Returns the first non-null of [keys] read as an int, else [fallback].
int _firstInt(Map<String, Object?> m, List<String> keys, int fallback) {
  for (final k in keys) {
    final v = _int(m, k);
    if (v != null) return v;
  }
  return fallback;
}

Map<String, int>? _intMap(Map<String, Object?> m, String key) {
  final v = m[key];
  if (v is! Map) return null;
  return v
      .cast<String, Object?>()
      .map((k, val) => MapEntry(k, (val! as num).toInt()));
}

List<int>? _intList(Map<String, Object?> m, String key) {
  final v = m[key];
  if (v is! List) return null;
  return v.map((Object? e) => (e! as num).toInt()).toList();
}

/// Whisper model configuration (`WhisperConfig.swift`).
///
/// Field defaults match `openai/whisper-tiny`. [WhisperConfig.fromJson] applies
/// the dual-layout fallback chains — HF `transformers` keys first, then the
/// OpenAI/mlx-whisper `n_*` keys, then the default.
class WhisperConfig {
  const WhisperConfig({
    this.modelType = 'whisper',
    this.vocabSize = 51865,
    this.numMelBins = 80,
    this.dModel = 384,
    this.encoderLayers = 4,
    this.encoderAttentionHeads = 6,
    this.encoderFfnDim = 1536,
    this.maxSourcePositions = 1500,
    this.decoderLayers = 4,
    this.decoderAttentionHeads = 6,
    this.decoderFfnDim = 1536,
    this.maxTargetPositions = 448,
    this.bosTokenId = 50257,
    this.eosTokenId = 50257,
    this.padTokenId = 50257,
    this.decoderStartTokenId = 50258,
    this.scaleEmbedding = false,
    this.quantization,
  });

  final String modelType;
  final int vocabSize;
  final int numMelBins;

  final int dModel;
  final int encoderLayers;
  final int encoderAttentionHeads;
  final int encoderFfnDim;
  final int maxSourcePositions;

  final int decoderLayers;
  final int decoderAttentionHeads;
  final int decoderFfnDim;
  final int maxTargetPositions;

  final int bosTokenId;
  final int eosTokenId;
  final int padTokenId;
  final int decoderStartTokenId;

  final bool scaleEmbedding;

  /// The quantization block when the checkpoint is quantized, else `null`.
  ///
  /// OUR EXTENSION over the upstream Swift, which has no Whisper quant path.
  /// mlx-whisper 4-/8-bit repos carry a compact `quantization: {bits, group_size}`
  /// (no `mode` → affine default); the `quantization_config` alias is accepted
  /// too (the Swift's Cohere pattern). See doc/PORT_NOTES.md.
  final PerLayerQuantization? quantization;

  /// Whether this config describes a quantized checkpoint.
  bool get isQuantized => quantization != null;

  /// Parses a config map, applying the Swift `init(from:)` fallback chains.
  ///
  /// Chains (HF key → OpenAI/mlx key(s) → default):
  ///   vocab_size → n_vocab → 51865; num_mel_bins → n_mels → 80;
  ///   d_model → n_audio_state → n_text_state → 384;
  ///   encoder_layers → n_audio_layer → 4;
  ///   encoder_attention_heads → n_audio_head → 6;
  ///   encoder_ffn_dim → 4·dModel; max_source_positions → n_audio_ctx → 1500;
  ///   decoder_layers → n_text_layer → 4;
  ///   decoder_attention_heads → n_text_head → 6;
  ///   decoder_ffn_dim → 4·dModel; max_target_positions → n_text_ctx → 448.
  factory WhisperConfig.fromJson(Map<String, Object?> json) {
    final dModel = _firstInt(
        json, const ['d_model', 'n_audio_state', 'n_text_state'], 384);
    return WhisperConfig(
      modelType: _string(json, 'model_type') ?? 'whisper',
      vocabSize: _firstInt(json, const ['vocab_size', 'n_vocab'], 51865),
      numMelBins: _firstInt(json, const ['num_mel_bins', 'n_mels'], 80),
      dModel: dModel,
      encoderLayers:
          _firstInt(json, const ['encoder_layers', 'n_audio_layer'], 4),
      encoderAttentionHeads:
          _firstInt(json, const ['encoder_attention_heads', 'n_audio_head'], 6),
      encoderFfnDim: _firstInt(json, const ['encoder_ffn_dim'], 4 * dModel),
      maxSourcePositions:
          _firstInt(json, const ['max_source_positions', 'n_audio_ctx'], 1500),
      decoderLayers:
          _firstInt(json, const ['decoder_layers', 'n_text_layer'], 4),
      decoderAttentionHeads:
          _firstInt(json, const ['decoder_attention_heads', 'n_text_head'], 6),
      decoderFfnDim: _firstInt(json, const ['decoder_ffn_dim'], 4 * dModel),
      maxTargetPositions:
          _firstInt(json, const ['max_target_positions', 'n_text_ctx'], 448),
      bosTokenId: _firstInt(json, const ['bos_token_id'], 50257),
      eosTokenId: _firstInt(json, const ['eos_token_id'], 50257),
      padTokenId: _firstInt(json, const ['pad_token_id'], 50257),
      decoderStartTokenId:
          _firstInt(json, const ['decoder_start_token_id'], 50258),
      scaleEmbedding: _bool(json, 'scale_embedding') ?? false,
      quantization: parseQuantization(json),
    );
  }

  /// Convenience: parse from raw JSON text (`config.json`).
  factory WhisperConfig.fromJsonString(String text) =>
      WhisperConfig.fromJson((jsonDecode(text) as Map).cast<String, Object?>());
}

/// Whisper generation config (`generation_config.json`). Every field is
/// optional — `WhisperGenerationConfig.swift` decodes each with
/// `decodeIfPresent`.
class WhisperGenerationConfig {
  const WhisperGenerationConfig({
    this.isMultilingual,
    this.decoderStartTokenId,
    this.bosTokenId,
    this.eosTokenId,
    this.padTokenId,
    this.noTimestampsTokenId,
    this.prevSotTokenId,
    this.maxInitialTimestampIndex,
    this.maxLength,
    this.suppressTokens,
    this.beginSuppressTokens,
    this.langToId,
    this.taskToId,
  });

  final bool? isMultilingual;
  final int? decoderStartTokenId;
  final int? bosTokenId;
  final int? eosTokenId;
  final int? padTokenId;
  final int? noTimestampsTokenId;
  final int? prevSotTokenId;
  final int? maxInitialTimestampIndex;
  final int? maxLength;
  final List<int>? suppressTokens;
  final List<int>? beginSuppressTokens;
  final Map<String, int>? langToId;
  final Map<String, int>? taskToId;

  factory WhisperGenerationConfig.fromJson(Map<String, Object?> json) =>
      WhisperGenerationConfig(
        isMultilingual: _bool(json, 'is_multilingual'),
        decoderStartTokenId: _int(json, 'decoder_start_token_id'),
        bosTokenId: _int(json, 'bos_token_id'),
        eosTokenId: _int(json, 'eos_token_id'),
        padTokenId: _int(json, 'pad_token_id'),
        noTimestampsTokenId: _int(json, 'no_timestamps_token_id'),
        prevSotTokenId: _int(json, 'prev_sot_token_id'),
        maxInitialTimestampIndex: _int(json, 'max_initial_timestamp_index'),
        maxLength: _int(json, 'max_length'),
        suppressTokens: _intList(json, 'suppress_tokens'),
        beginSuppressTokens: _intList(json, 'begin_suppress_tokens'),
        langToId: _intMap(json, 'lang_to_id'),
        taskToId: _intMap(json, 'task_to_id'),
      );

  factory WhisperGenerationConfig.fromJsonString(String text) =>
      WhisperGenerationConfig.fromJson(
          (jsonDecode(text) as Map).cast<String, Object?>());
}

/// Whisper audio front-end constants (`WhisperAudioConfig` in
/// `WhisperConfig.swift`).
abstract final class WhisperAudioConfig {
  static const int sampleRate = 16000;
  static const int nFft = 400;
  static const int hopLength = 160;
  static const int chunkLengthSeconds = 30;
  static const int nFrames = 3000;
  static int get chunkLengthSamples => chunkLengthSeconds * sampleRate;
}
