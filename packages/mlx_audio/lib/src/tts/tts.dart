/// Public text-to-speech loader.
///
/// Dart port of `TTS.loadModel` (MLXAudioTTS/TTSModel.swift) + the
/// `resolveModelType` config sniffing. Given a repo id or a local directory, it
/// resolves/downloads the snapshot, reads `config.json` to determine the model
/// family, and constructs the matching model. One TTS family is implemented —
/// PocketTTS — mirroring the STT side's [STT.loadModel] structure; anything else
/// raises a clear [UnsupportedError].
library;

import 'dart:convert';
import 'dart:io';

import 'package:mlx/mlx.dart';

import '../core/hf_hub.dart';
import 'pocket_tts/pocket_tts_speech.dart';
import 'tts_model.dart';

/// The default PocketTTS repo (the `say` CLI's default model).
const String kSupportedTtsRepo = 'mlx-community/pocket-tts';

/// Entry point for loading a text-to-speech model.
abstract final class TTS {
  /// Loads a [TtsModel] from [repoIdOrPath].
  ///
  /// If [repoIdOrPath] is an existing directory it is used as-is; otherwise it
  /// is treated as a Hugging Face repo id and resolved/downloaded via
  /// [resolveOrDownloadModel]. `config.json` is then sniffed for the model type
  /// (the Swift `resolveModelType` chain: `model_type` → `architecture` →
  /// `model_version` → the repo name's leading component). A type — or the repo
  /// name, per the Swift `inferModelType` `contains` fallback — matching
  /// `pocket` loads [PocketTtsSpeech]; anything else throws [UnsupportedError].
  ///
  /// - [computeDtype]: float dtype applied to params after load (default f32;
  ///   the checkpoint is bf16, computed in fp32).
  /// - [hfToken]: bearer token for gated repos (else `HF_TOKEN` env).
  /// - [onProgress]: download progress callback (ignored for local dirs).
  static Future<TtsModel> loadModel(
    String repoIdOrPath, {
    DType computeDtype = DType.float32,
    String? hfToken,
    void Function(HubProgress)? onProgress,
  }) async {
    final dir = Directory(repoIdOrPath).existsSync()
        ? Directory(repoIdOrPath)
        : await resolveOrDownloadModel(
            repoIdOrPath,
            hfToken: hfToken,
            onProgress: onProgress,
          );

    final modelType = _resolveModelType(dir, repoIdOrPath);

    // Family sniff: the config-derived model type first, then the Swift
    // `inferModelType` repo-name `contains` fallback.
    final lowerType = modelType?.toLowerCase() ?? '';
    final lowerRepo = repoIdOrPath.toLowerCase();
    bool family(String needle) =>
        lowerType.contains(needle) || lowerRepo.contains(needle);

    if (family('pocket')) {
      // PocketTTS has no quantized path in this port (nor upstream): a quant
      // block would sail past construction and fail deep in the load with an
      // opaque shape error. Reject it up front with an actionable message.
      if (_hasQuantizationBlock(dir)) {
        throw UnsupportedError(
          'Quantized PocketTTS checkpoints are not supported. "$repoIdOrPath" '
          "carries a quantization block, but this port's PocketTTS path loads "
          'float weights only. Use the fp checkpoint $kSupportedTtsRepo instead. '
          '(Quantized loading is implemented for the STT families — Whisper and '
          'Parakeet — via STT.loadModel.)',
        );
      }
      return PocketTtsSpeech.fromDirectory(dir, computeDtype: computeDtype);
    }

    throw UnsupportedError(
      'Unsupported TTS model type "${modelType ?? 'unknown'}" for '
      '"$repoIdOrPath". This port implements three model families: PocketTTS '
      '(text-to-speech, e.g. $kSupportedTtsRepo, loaded here) plus Parakeet-TDT '
      'and Whisper (speech-to-text, via STT.loadModel).',
    );
  }

  /// Whether the dir's `config.json` carries a quantization block (either the
  /// `quantization` object or the `quantization_config` alias).
  static bool _hasQuantizationBlock(Directory dir) {
    final configFile = File('${dir.path}/config.json');
    if (!configFile.existsSync()) return false;
    try {
      final decoded = jsonDecode(configFile.readAsStringSync());
      if (decoded is Map) {
        return decoded['quantization'] is Map ||
            decoded['quantization_config'] is Map;
      }
    } on FormatException {
      // Unreadable config -> treat as non-quantized (the loader will surface
      // its own error).
    }
    return false;
  }

  /// Sniffs the model family from `config.json`, mirroring the Swift
  /// `ModelUtils.resolveModelType` fallback chain. Returns `null` only if the
  /// config is unreadable and the name yields nothing.
  static String? _resolveModelType(Directory dir, String repoIdOrPath) {
    final nameLeading = _leadingComponent(repoIdOrPath);

    final configFile = File('${dir.path}/config.json');
    if (configFile.existsSync()) {
      try {
        final decoded = jsonDecode(configFile.readAsStringSync());
        if (decoded is Map) {
          final t = (decoded['model_type'] as String?) ??
              (decoded['architecture'] as String?) ??
              (decoded['model_version'] as String?);
          if (t != null && t.trim().isNotEmpty) return t.trim();
        }
      } on FormatException {
        // Fall through to the name-derived type.
      }
    }
    return nameLeading;
  }

  /// The leading `-`-delimited component of a repo id or path's last segment,
  /// lowercased — e.g. `mlx-community/pocket-tts` → `pocket`.
  static String? _leadingComponent(String repoIdOrPath) {
    final trimmed = repoIdOrPath
        .replaceAll('\\', '/')
        .split('/')
        .where((String s) => s.isNotEmpty)
        .toList();
    if (trimmed.isEmpty) return null;
    final last = trimmed.last;
    final first = last.split('-').first;
    return first.isEmpty ? null : first.toLowerCase();
  }
}
