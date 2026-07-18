/// Public speech-to-text loader.
///
/// Dart port of `STT.loadModel` (MLXAudioSTT.swift) + the `resolveModelType`
/// config sniffing (ModelUtils.swift). Given a repo id or a local directory, it
/// resolves/downloads the snapshot, reads `config.json` to determine the model
/// family, and constructs the matching model. Only the Parakeet-TDT family is
/// implemented in this port; anything else raises a clear [UnsupportedError].
library;

import 'dart:convert';
import 'dart:io';

import 'package:mlx/mlx.dart';

import '../core/hf_hub.dart';
import 'parakeet/parakeet_model.dart';
import 'stt_model.dart';

/// The one model repo this port supports end-to-end.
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
  /// type containing `parakeet` loads [ParakeetTdtModel]; anything else throws
  /// [UnsupportedError] naming the resolved type and the supported model.
  ///
  /// - [computeDtype]: float dtype applied to params after load (default f32).
  /// - [hfToken]: bearer token for gated repos (else `HF_TOKEN` env).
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

    if (modelType != null && modelType.toLowerCase().contains('parakeet')) {
      return ParakeetTdtModel.fromDirectory(dir, computeDtype: computeDtype);
    }

    throw UnsupportedError(
      'Unsupported STT model type "${modelType ?? 'unknown'}" for '
      '"$repoIdOrPath". This port currently supports only '
      '$kSupportedModelRepo (Parakeet-TDT).',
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
