/// Whisper tokenizer fallback download.
///
/// Dart port of `WhisperModel.downloadTokenizerAssets` (WhisperModel.swift:
/// 552-625). mlx-community Whisper repos ship weights only (no `tokenizer.json`);
/// when a checkpoint dir lacks one, the tokenizer is fetched from the sibling
/// `openai/whisper-*` repo chosen by vocab size, into an isolated
/// `<repo>_tokenizer_only` snapshot dir. Reuses [resolveOrDownloadModel] for the
/// list/download/resume/skip machinery.
library;

import 'dart:io';

import 'package:http/http.dart' as http;

import '../../core/hf_hub.dart';

/// The tokenizer assets the Swift fetches, in its exact order. `allSatisfy` over
/// this list (all present on disk) is the cache short-circuit.
const List<String> kWhisperTokenizerFiles = <String>[
  'tokenizer.json',
  'tokenizer_config.json',
  'special_tokens_map.json',
  'added_tokens.json',
  'vocab.json',
  'merges.txt',
  'normalizer.json',
  'generation_config.json',
];

/// The `openai/whisper-*` tokenizer repo whose vocabulary matches [vocabSize],
/// mirroring the Swift `switch vocabSize` (default → large-v3).
String whisperTokenizerRepoForVocab(int vocabSize) {
  switch (vocabSize) {
    case 51866:
      return 'openai/whisper-large-v3';
    case 51865:
      return 'openai/whisper-medium';
    case 51864:
      return 'openai/whisper-medium.en';
    default:
      return 'openai/whisper-large-v3';
  }
}

/// Downloads the Whisper tokenizer assets for a checkpoint of [vocabSize] into a
/// dedicated `<repo>_tokenizer_only` snapshot dir, returning that directory.
///
/// Mirrors the Swift: if every file in [kWhisperTokenizerFiles] is already on
/// disk, returns immediately WITHOUT any network I/O (so a cached second call is
/// free); otherwise fetches the list via [resolveOrDownloadModel] and verifies
/// `tokenizer.json` landed. [host]/[client]/[cacheRoot] are test seams.
Future<Directory> downloadWhisperTokenizer({
  required int vocabSize,
  String? hfToken,
  Directory? cacheRoot,
  String host = kDefaultHubHost,
  http.Client? client,
  void Function(HubProgress)? onProgress,
}) async {
  final repo = whisperTokenizerRepoForVocab(vocabSize);
  final base = snapshotDirectoryFor(repo, cacheRoot: cacheRoot);
  final destination = Directory('${base.path}_tokenizer_only');

  // Swift's `needed.allSatisfy(exists)` short-circuit — no network on a hit.
  final allPresent = kWhisperTokenizerFiles
      .every((String f) => File('${destination.path}/$f').existsSync());
  if (allPresent) return destination;

  destination.createSync(recursive: true);
  await resolveOrDownloadModel(
    repo,
    patterns: kWhisperTokenizerFiles,
    hfToken: hfToken,
    destination: destination,
    host: host,
    client: client,
    onProgress: onProgress,
  );

  if (!File('${destination.path}/tokenizer.json').existsSync()) {
    throw HubException(
      'Tokenizer fallback download from $repo did not include tokenizer.json.',
    );
  }
  return destination;
}
