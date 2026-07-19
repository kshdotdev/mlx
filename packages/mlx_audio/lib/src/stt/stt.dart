/// Public speech-to-text loader.
///
/// Dart port of `STT.loadModel` (MLXAudioSTT.swift) + the `resolveModelType`
/// config sniffing (ModelUtils.swift). Given a repo id or a local directory, it
/// resolves/downloads the snapshot, reads `config.json` to determine the model
/// family, and constructs the matching model. Two families are implemented:
/// Parakeet-TDT (English) and Whisper (multilingual); anything else raises a
/// clear [UnsupportedError].
library;

import 'dart:convert';
import 'dart:io';

import 'package:mlx/mlx.dart';

import '../core/hf_hub.dart';
import 'parakeet/parakeet_model.dart';
import 'stt_model.dart';
import 'whisper/whisper_model.dart';

/// The default Parakeet-TDT repo (the CLI's default model).
const String kSupportedModelRepo = 'mlx-community/parakeet-tdt-0.6b-v2';

/// Entry point for loading a speech-to-text model.
abstract final class STT {
  /// Loads an [SttModel] from [repoIdOrPath].
  ///
  /// If [repoIdOrPath] is an existing directory it is used as-is; otherwise it
  /// is treated as a Hugging Face repo id and resolved/downloaded via
  /// [resolveOrDownloadModel]. `config.json` is then sniffed for the model type
  /// (mirroring the Swift `resolveModelType` chain: `model_type` →
  /// `architecture` → `model_version` → the repo name's leading component). A
  /// type (or repo name, per the Swift `inferModelType` `contains` fallback)
  /// matching `parakeet` loads [ParakeetTdtModel]; `whisper` loads
  /// [WhisperModel]; anything else throws [UnsupportedError] naming the resolved
  /// type and the supported families.
  ///
  /// - [computeDtype]: float dtype applied to Parakeet params after load
  ///   (default f32). Ignored for Whisper, which preserves the checkpoint dtype
  ///   (so fp16 repos stay fp16, matching the Swift).
  /// - [hfToken]: bearer token for gated repos (else `HF_TOKEN` env); also used
  ///   for the Whisper tokenizer fallback download.
  /// - [onProgress]: download progress callback (ignored for local dirs).
  static Future<SttModel> loadModel(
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

    if (family('parakeet')) {
      return ParakeetTdtModel.fromDirectory(dir, computeDtype: computeDtype);
    }
    if (family('whisper')) {
      return WhisperModel.fromDirectory(dir, hfToken: hfToken);
    }

    throw UnsupportedError(
      'Unsupported STT model type "${modelType ?? 'unknown'}" for '
      '"$repoIdOrPath". This port supports two families: Parakeet-TDT '
      '(e.g. $kSupportedModelRepo) and Whisper (openai/whisper-* fp32 and '
      'mlx-community/whisper-*-fp16 safetensors). npz-only mlx-community whisper '
      'repos are unsupported — same limitation as the Swift, which loads only '
      'safetensors.',
    );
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
  /// lowercased — e.g. `mlx-community/parakeet-tdt-0.6b-v2` → `parakeet`.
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
