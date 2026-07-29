/// Pure-Dart Hugging Face snapshot downloader.
///
/// Dart port of the resolve-or-download semantics from mlx-audio-swift's
/// `ModelUtils.resolveOrDownloadModel`, trimmed to what this port needs: list a
/// repo's file tree, filter by glob patterns, and stream the matching files into
/// a local cache with resume + atomic-rename safety.
///
/// Deliberately simpler than the `huggingface_hub` layout: snapshots live under
/// `$HOME/.cache/mlx-audio-dart/models/<repo with / -> -->/` (a flat mirror of
/// the repo), so there is no blobs/refs/snapshots symlink tree to corrupt and no
/// risk of clobbering another tool's `~/.cache/huggingface`.
library;

import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:crypto/crypto.dart' as crypto;
import 'package:http/http.dart' as http;

/// The default Hugging Face host. Overridable per call for testing.
const String kDefaultHubHost = 'https://huggingface.co';

/// Progress for an in-flight snapshot download.
class HubProgress {
  const HubProgress({
    required this.file,
    required this.completedFiles,
    required this.totalFiles,
    required this.receivedBytes,
    required this.totalBytes,
  });

  /// The repo-relative path of the file currently being fetched.
  final String file;

  /// Number of files fully downloaded (or already cached) so far.
  final int completedFiles;

  /// Total number of files selected for download.
  final int totalFiles;

  /// Bytes received for [file] so far.
  final int receivedBytes;

  /// Total bytes expected for [file] (from the tree listing).
  final int totalBytes;
}

/// Raised for any hub download failure with an actionable [message].
class HubException implements Exception {
  HubException(this.message);
  final String message;
  @override
  String toString() => 'HubException: $message';
}

/// Raised when a downloaded pinned file does not hash to its pinned [expected]
/// digest. Typed separately from [HubException] because it means something very
/// different: the bytes on the hub no longer match the compiled-in pin (repo
/// force-push, CDN corruption, or a tampered mirror), not a transport failure.
///
/// The offending temp file is deleted before this is thrown — nothing is left
/// behind under the final name.
class HubIntegrityException extends HubException {
  HubIntegrityException({
    required this.file,
    required this.expected,
    required this.actual,
  }) : super(
          'Pinned file "$file" hash mismatch: expected $expected, got $actual.',
        );

  /// The repo-relative path of the file that failed verification.
  final String file;

  /// The pinned lowercase-hex SHA-256 digest.
  final String expected;

  /// The lowercase-hex SHA-256 digest of the bytes actually downloaded.
  final String actual;
}

/// One file of a pinned repo revision.
///
/// Dart port of `SmartTurnWeights.PinnedFile` (SmartTurnWeights.swift:12-16).
/// [fileName] is the repo-relative path (as it appears in the tree listing),
/// [sha256] the expected lowercase-hex digest, [byteCount] the exact size.
class PinnedFile {
  const PinnedFile({
    required this.fileName,
    required this.sha256,
    required this.byteCount,
  });

  /// Repo-relative path, e.g. `model.safetensors`.
  final String fileName;

  /// Expected lowercase-hex SHA-256 of the file's bytes.
  final String sha256;

  /// Expected exact size in bytes; doubles as the warm-cache fast path.
  final int byteCount;
}

/// A repo pinned to an exact [revision], with a per-file hash manifest.
///
/// The pin is the contract: bumping a model means editing these constants and
/// re-validating (ectos `docs/upgrades.md` axis P), never floating `main`.
class PinnedRepo {
  const PinnedRepo({
    required this.repoId,
    required this.revision,
    required this.files,
  });

  /// The Hugging Face repo id, e.g. `mlx-community/smart-turn-v3`.
  final String repoId;

  /// The full commit SHA of the pinned revision.
  final String revision;

  /// Every file the pin covers, hashed.
  final List<PinnedFile> files;
}

/// One file entry from the repo tree listing.
class _HubFile {
  const _HubFile(this.path, this.size);
  final String path;
  final int size;
}

/// Resolves [repoId] from the local cache, downloading any missing/updated
/// files that match [patterns].
///
/// - [patterns]: glob patterns matched against each file's basename (`*` and
///   `?` wildcards). Defaults to weights + configs + text sidecars.
/// - [revision]: the git revision to resolve — a branch, tag, or (for a real
///   pin) a full commit SHA. Threaded into both the tree listing and every
///   download URL. Defaults to `main`, the floating channel.
/// - [pinned]: an integrity manifest for files that must match compiled-in
///   hashes (see [PinnedRepo]). Each pinned file is downloaded to a temp,
///   hashed, and only then renamed into place; a mismatch raises
///   [HubIntegrityException] and leaves nothing behind. A pinned file already
///   on disk at its exact [PinnedFile.byteCount] is taken as-is — the cheap
///   presence check the Swift `SmartTurnWeights.isDownloaded` uses, so a warm
///   cache never re-hashes 32 MB on launch — and any other size forces a
///   re-download. Pinned entries the [patterns] do not select are an error,
///   not a silent skip.
/// - [hfToken]: bearer token for gated/private repos; falls back to the
///   `HF_TOKEN` environment variable.
/// - [onProgress]: called as each file downloads and completes.
/// - [cacheRoot]: overrides the cache root (else `MLX_AUDIO_CACHE` env, else
///   `$HOME/.cache/mlx-audio-dart`). The snapshot lands at
///   `<root>/models/<repo with / -> -->`.
/// - [destination]: downloads directly into this directory instead of the
///   computed `<root>/models/<repo>` snapshot dir. Used by the Whisper
///   tokenizer fallback to isolate a `<repo>_tokenizer_only` dir (mirrors the
///   Swift `downloadTokenizerAssets`); [cacheRoot] is then ignored.
/// - [host]/[client]: test seams for the fake-server unit tests.
///
/// Returns the snapshot directory. Throws [HubException] on auth (401/403),
/// missing repo/file (404), or a post-download size mismatch, and
/// [HubIntegrityException] on a pinned-hash mismatch.
Future<Directory> resolveOrDownloadModel(
  String repoId, {
  List<String> patterns = const <String>['*.safetensors', '*.json', '*.txt'],
  String revision = 'main',
  List<PinnedFile>? pinned,
  String? hfToken,
  void Function(HubProgress)? onProgress,
  Directory? cacheRoot,
  Directory? destination,
  String host = kDefaultHubHost,
  http.Client? client,
}) async {
  final token = _resolveToken(hfToken);
  final modelDir = destination ?? _snapshotDir(repoId, cacheRoot);
  modelDir.createSync(recursive: true);
  final pins = <String, PinnedFile>{
    for (final file in pinned ?? const <PinnedFile>[]) file.fileName: file,
  };

  final ownClient = client == null;
  final httpClient = client ?? _newClient();
  try {
    final tree = await _listTree(httpClient, host, repoId, revision, token);
    final matchers = patterns.map(_globToRegExp).toList();
    final selected = tree
        .where((f) => matchers.any((r) => r.hasMatch(_basename(f.path))))
        .toList();

    // A pin that never gets downloaded verifies nothing, so a pinned file the
    // listing or the patterns dropped is a hard error rather than a quiet skip.
    final unmatched = pins.keys
        .where((name) => !selected.any((f) => f.path == name))
        .toList();
    if (unmatched.isNotEmpty) {
      throw HubException(
        'Pinned file(s) ${unmatched.join(', ')} are not in the "$repoId" tree '
        'at revision "$revision" (or were excluded by the patterns $patterns).',
      );
    }

    var completed = 0;
    for (final file in selected) {
      final pin = pins[file.path];
      final target = File('${modelDir.path}/${file.path}');
      target.parent.createSync(recursive: true);

      // Skip files already present at the expected size. For a pinned file the
      // pinned byte count is the authority, not the listing's.
      if (target.existsSync() &&
          target.lengthSync() == (pin?.byteCount ?? file.size)) {
        completed++;
        onProgress?.call(HubProgress(
          file: file.path,
          completedFiles: completed,
          totalFiles: selected.length,
          receivedBytes: file.size,
          totalBytes: file.size,
        ));
        continue;
      }

      await _downloadFile(
        client: httpClient,
        host: host,
        repoId: repoId,
        revision: revision,
        file: file,
        pinned: pin,
        target: target,
        token: token,
        onBytes: (int received) => onProgress?.call(HubProgress(
          file: file.path,
          completedFiles: completed,
          totalFiles: selected.length,
          receivedBytes: received,
          totalBytes: file.size,
        )),
      );

      completed++;
      onProgress?.call(HubProgress(
        file: file.path,
        completedFiles: completed,
        totalFiles: selected.length,
        receivedBytes: file.size,
        totalBytes: file.size,
      ));
    }

    return modelDir;
  } finally {
    if (ownClient) httpClient.close();
  }
}

http.Client _newClient() => http.Client();

String? _resolveToken(String? hfToken) {
  if (hfToken != null && hfToken.isNotEmpty) return hfToken;
  final env = Platform.environment['HF_TOKEN'];
  if (env != null && env.isNotEmpty) return env;
  return null;
}

/// The default snapshot directory for [repoId] (`<root>/models/<sub>`, where
/// `<sub>` is the repo id with `/` replaced by `--`). The root is [cacheRoot]
/// (else `MLX_AUDIO_CACHE`, else `$HOME/.cache/mlx-audio-dart`). Exposed so
/// callers (e.g. the Whisper tokenizer fallback) can derive sibling directories
/// without duplicating the cache-root resolution.
Directory snapshotDirectoryFor(String repoId, {Directory? cacheRoot}) =>
    _snapshotDir(repoId, cacheRoot);

Directory _snapshotDir(String repoId, Directory? cacheRoot) {
  final root = cacheRoot?.path ??
      Platform.environment['MLX_AUDIO_CACHE'] ??
      '${_home()}/.cache/mlx-audio-dart';
  final sub = repoId.replaceAll('/', '--');
  return Directory('$root/models/$sub');
}

String _home() =>
    Platform.environment['HOME'] ??
    Platform.environment['USERPROFILE'] ??
    Directory.systemTemp.path;

String _basename(String path) {
  final i = path.lastIndexOf('/');
  return i < 0 ? path : path.substring(i + 1);
}

/// Translates a shell glob (`*`, `?`) into an anchored [RegExp].
RegExp _globToRegExp(String glob) {
  final sb = StringBuffer('^');
  for (final ch in glob.split('')) {
    switch (ch) {
      case '*':
        sb.write('.*');
      case '?':
        sb.write('.');
      default:
        sb.write(RegExp.escape(ch));
    }
  }
  sb.write(r'$');
  return RegExp(sb.toString());
}

Map<String, String> _authHeaders(String? token) =>
    token == null ? <String, String>{} : <String, String>{
        'Authorization': 'Bearer $token',
      };

/// Lists a repo's files at [revision], following `Link: rel="next"` pagination.
Future<List<_HubFile>> _listTree(
  http.Client client,
  String host,
  String repoId,
  String revision,
  String? token,
) async {
  final files = <_HubFile>[];
  var url = '$host/api/models/$repoId/tree/$revision?recursive=true';
  var guard = 0;
  while (true) {
    if (guard++ > 10000) break;
    final resp = await client.get(Uri.parse(url), headers: _authHeaders(token));
    _throwForStatus(resp.statusCode, repoId, url);

    final decoded = jsonDecode(resp.body);
    if (decoded is! List) {
      throw HubException('Unexpected tree listing for "$repoId" at $url.');
    }
    for (final entry in decoded) {
      if (entry is! Map) continue;
      if (entry['type'] != 'file') continue;
      final path = entry['path'] as String?;
      if (path == null) continue;
      final lfs = entry['lfs'];
      final size = (lfs is Map ? (lfs['size'] as num?) : null)?.toInt() ??
          (entry['size'] as num?)?.toInt() ??
          0;
      files.add(_HubFile(path, size));
    }

    final next = _nextLink(resp.headers['link']);
    if (next == null) break;
    url = next;
  }
  return files;
}

/// Parses a `<url>; rel="next"` value out of an RFC 5988 `Link` header.
String? _nextLink(String? linkHeader) {
  if (linkHeader == null) return null;
  for (final part in linkHeader.split(',')) {
    final m = RegExp(r'<([^>]+)>\s*;\s*rel="?next"?').firstMatch(part.trim());
    if (m != null) return m.group(1);
  }
  return null;
}

/// Streams one file to disk with `.incomplete` temp + atomic rename, resuming
/// via `Range` if a temp already exists. When [pinned] is set the temp is
/// hashed before the rename, so a file only ever exists under its final name
/// once its bytes have been verified (temp → hash → rename, as in the Swift
/// `SmartTurnWeights.download`).
Future<void> _downloadFile({
  required http.Client client,
  required String host,
  required String repoId,
  required String revision,
  required _HubFile file,
  required PinnedFile? pinned,
  required File target,
  required String? token,
  required void Function(int received) onBytes,
}) async {
  final temp = File('${target.path}.incomplete');
  final existing = temp.existsSync() ? temp.lengthSync() : 0;

  final url = '$host/$repoId/resolve/$revision/${_encodePath(file.path)}';
  final resp = await _sendFollowingRedirects(
    client: client,
    uri: Uri.parse(url),
    token: token,
    rangeFrom: existing > 0 ? existing : null,
  );

  _throwForStatus(resp.statusCode, repoId, url);

  // 206 => the server honoured our Range; append. Anything else (200) => the
  // full body follows, so start the temp fresh.
  final resuming = resp.statusCode == HttpStatus.partialContent && existing > 0;
  var received = resuming ? existing : 0;
  final sink = temp.openWrite(
    mode: resuming ? FileMode.append : FileMode.write,
  );
  try {
    await for (final chunk in resp.stream) {
      sink.add(chunk);
      received += chunk.length;
      onBytes(received);
    }
  } finally {
    await sink.close();
  }

  final actual = temp.lengthSync();
  final expectedSize = pinned?.byteCount ?? file.size;
  if (expectedSize > 0 && actual != expectedSize) {
    // A wrong-sized pin can never be resumed into a correct file, so drop the
    // temp; an unpinned short read stays resumable.
    if (pinned != null) temp.deleteSync();
    throw HubException(
      'Downloaded "${file.path}" is $actual bytes but the '
      '${pinned != null ? 'pin' : 'listing'} reported $expectedSize; the '
      'download is incomplete or corrupt.',
    );
  }

  if (pinned != null) {
    final digest = await _sha256Hex(temp);
    if (digest != pinned.sha256) {
      temp.deleteSync();
      throw HubIntegrityException(
        file: file.path,
        expected: pinned.sha256,
        actual: digest,
      );
    }
  }

  if (target.existsSync()) target.deleteSync();
  temp.renameSync(target.path);
}

/// The lowercase-hex SHA-256 of [file], streamed so a multi-GB checkpoint never
/// lands in memory (the Swift reads 4 MiB at a time for the same reason).
Future<String> _sha256Hex(File file) async {
  crypto.Digest? digest;
  final sink = crypto.sha256.startChunkedConversion(
    ChunkedConversionSink<crypto.Digest>.withCallback(
      (List<crypto.Digest> digests) => digest = digests.single,
    ),
  );
  await for (final chunk in file.openRead()) {
    sink.add(chunk);
  }
  sink.close();
  return digest!.toString();
}

String _encodePath(String path) =>
    path.split('/').map(Uri.encodeComponent).join('/');

/// Issues a GET, manually following redirects. On a cross-host redirect (HF's
/// CDN) the `Authorization` header is dropped — the CDN URL is pre-signed and
/// forwarding a bearer token trips "multiple auth mechanisms" errors.
Future<http.StreamedResponse> _sendFollowingRedirects({
  required http.Client client,
  required Uri uri,
  required String? token,
  int? rangeFrom,
  int maxRedirects = 8,
}) async {
  var current = uri;
  var host = uri.host;
  for (var i = 0; i <= maxRedirects; i++) {
    final req = http.Request('GET', current)..followRedirects = false;
    if (token != null && current.host == host) {
      req.headers['Authorization'] = 'Bearer $token';
    }
    if (rangeFrom != null) req.headers['Range'] = 'bytes=$rangeFrom-';

    final resp = await client.send(req);
    final code = resp.statusCode;
    if (code == 301 || code == 302 || code == 303 || code == 307 ||
        code == 308) {
      final location = resp.headers['location'];
      // Drain the redirect body so the connection can be reused.
      await resp.stream.drain<void>();
      if (location == null) return resp;
      current = current.resolve(location);
      continue;
    }
    return resp;
  }
  throw HubException('Too many redirects fetching $uri.');
}

void _throwForStatus(int status, String repoId, String url) {
  if (status == 401 || status == 403) {
    throw HubException(
      'Access to "$repoId" was denied (HTTP $status). If this repo is gated or '
      'private, set the HF_TOKEN environment variable or pass hfToken.',
    );
  }
  if (status == 404) {
    throw HubException(
      'Repository or file not found for "$repoId" (HTTP 404 at $url). The repo, '
      'revision, or file does not exist.',
    );
  }
  if (status >= 400) {
    throw HubException('Hub request to $url failed with HTTP $status.');
  }
}
