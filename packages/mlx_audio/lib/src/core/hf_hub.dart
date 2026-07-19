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
/// missing repo/file (404), or a post-download size mismatch.
Future<Directory> resolveOrDownloadModel(
  String repoId, {
  List<String> patterns = const <String>['*.safetensors', '*.json', '*.txt'],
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

  final ownClient = client == null;
  final httpClient = client ?? _newClient();
  try {
    final tree = await _listTree(httpClient, host, repoId, token);
    final matchers = patterns.map(_globToRegExp).toList();
    final selected = tree
        .where((f) => matchers.any((r) => r.hasMatch(_basename(f.path))))
        .toList();

    var completed = 0;
    for (final file in selected) {
      final target = File('${modelDir.path}/${file.path}');
      target.parent.createSync(recursive: true);

      // Skip files already present at the expected size.
      if (target.existsSync() && target.lengthSync() == file.size) {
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
        file: file,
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

/// Lists a repo's files, following `Link: rel="next"` pagination.
Future<List<_HubFile>> _listTree(
  http.Client client,
  String host,
  String repoId,
  String? token,
) async {
  final files = <_HubFile>[];
  var url = '$host/api/models/$repoId/tree/main?recursive=true';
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
/// via `Range` if a temp already exists.
Future<void> _downloadFile({
  required http.Client client,
  required String host,
  required String repoId,
  required _HubFile file,
  required File target,
  required String? token,
  required void Function(int received) onBytes,
}) async {
  final temp = File('${target.path}.incomplete');
  final existing = temp.existsSync() ? temp.lengthSync() : 0;

  final url = '$host/$repoId/resolve/main/${_encodePath(file.path)}';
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
  if (file.size > 0 && actual != file.size) {
    throw HubException(
      'Downloaded "${file.path}" is $actual bytes but the listing reported '
      '${file.size}; the download is incomplete or corrupt.',
    );
  }

  if (target.existsSync()) target.deleteSync();
  temp.renameSync(target.path);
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
