import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:mlx_audio/mlx_audio.dart';
import 'package:test/test.dart';

/// A minimal fake of the Hugging Face hub for hf_hub.dart unit tests.
///
/// Serves the two endpoints the downloader uses:
///   * `GET /api/models/<repo>/tree/main` — a JSON file tree.
///   * `GET /<repo>/resolve/main/<path>`  — file bytes (with `Range` support).
///
/// No real network is involved: the server binds to `127.0.0.1:0`.
class _FakeHub {
  _FakeHub(this.files, {this.requireToken, this.notFound = false});

  /// path (relative, forward-slash) -> file bytes.
  final Map<String, Uint8List> files;

  /// If set, tree/resolve requests without `Authorization: Bearer <token>` 401.
  final String? requireToken;

  /// If true, the tree endpoint 404s.
  final bool notFound;

  HttpServer? _server;
  int get port => _server!.port;
  String get host => 'http://127.0.0.1:$port';

  /// Per-resolve-path request counter (asserts resume issues one extra request).
  final Map<String, int> resolveHits = <String, int>{};

  /// If true, resolve ignores Range and always returns the full body (200).
  bool ignoreRange = false;

  Future<void> start() async {
    _server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
    _server!.listen(_handle);
  }

  Future<void> stop() async => _server?.close(force: true);

  bool _authorized(HttpRequest req) {
    if (requireToken == null) return true;
    final auth = req.headers.value(HttpHeaders.authorizationHeader);
    return auth == 'Bearer $requireToken';
  }

  Future<void> _handle(HttpRequest req) async {
    final path = req.uri.path;
    if (path.contains('/tree/main')) {
      if (notFound) {
        req.response.statusCode = HttpStatus.notFound;
        await req.response.close();
        return;
      }
      if (!_authorized(req)) {
        req.response.statusCode = HttpStatus.unauthorized;
        await req.response.close();
        return;
      }
      final tree = <Map<String, Object?>>[
        for (final e in files.entries)
          <String, Object?>{
            'type': 'file',
            'path': e.key,
            'size': e.value.length,
            'oid': 'deadbeef',
          },
      ];
      req.response
        ..statusCode = HttpStatus.ok
        ..headers.contentType = ContentType.json
        ..write(jsonEncode(tree));
      await req.response.close();
      return;
    }

    final marker = '/resolve/main/';
    final idx = path.indexOf(marker);
    if (idx >= 0) {
      final rel = Uri.decodeComponent(path.substring(idx + marker.length));
      if (!_authorized(req)) {
        req.response.statusCode = HttpStatus.unauthorized;
        await req.response.close();
        return;
      }
      final bytes = files[rel];
      if (bytes == null) {
        req.response.statusCode = HttpStatus.notFound;
        await req.response.close();
        return;
      }
      resolveHits[rel] = (resolveHits[rel] ?? 0) + 1;

      final rangeHeader = req.headers.value(HttpHeaders.rangeHeader);
      var start = 0;
      if (rangeHeader != null && !ignoreRange) {
        final m = RegExp(r'bytes=(\d+)-').firstMatch(rangeHeader);
        if (m != null) start = int.parse(m.group(1)!);
      }
      if (start > 0) {
        req.response
          ..statusCode = HttpStatus.partialContent
          ..headers.set(HttpHeaders.contentRangeHeader,
              'bytes $start-${bytes.length - 1}/${bytes.length}')
          ..add(bytes.sublist(start));
      } else {
        req.response
          ..statusCode = HttpStatus.ok
          ..add(bytes);
      }
      await req.response.close();
      return;
    }

    req.response.statusCode = HttpStatus.notFound;
    await req.response.close();
  }
}

Uint8List _bytes(String s) => Uint8List.fromList(utf8.encode(s));

void main() {
  late Directory tmp;

  setUp(() {
    tmp = Directory.systemTemp.createTempSync('hfhub_test_');
  });
  tearDown(() {
    if (tmp.existsSync()) tmp.deleteSync(recursive: true);
  });

  test('happy path downloads matching files into the cache layout', () async {
    final hub = _FakeHub(<String, Uint8List>{
      'config.json': _bytes('{"model_type":"parakeet"}'),
      'model.safetensors': _bytes('WEIGHTS' * 100),
      'tokenizer.txt': _bytes('a\nb\nc\n'),
      'README.md': _bytes('ignore me'),
    });
    await hub.start();
    addTearDown(hub.stop);

    final progress = <HubProgress>[];
    final dir = await resolveOrDownloadModel(
      'acme/parakeet-demo',
      cacheRoot: tmp,
      host: hub.host,
      onProgress: progress.add,
    );

    // Cache layout: <root>/models/<repo with / -> -->/
    expect(dir.path, endsWith('models/acme--parakeet-demo'));
    expect(File('${dir.path}/config.json').existsSync(), isTrue);
    expect(File('${dir.path}/model.safetensors').existsSync(), isTrue);
    expect(File('${dir.path}/tokenizer.txt').existsSync(), isTrue);
    // README.md does not match the default patterns.
    expect(File('${dir.path}/README.md').existsSync(), isFalse);
    // Bytes are intact.
    expect(File('${dir.path}/model.safetensors').readAsBytesSync().length,
        ('WEIGHTS' * 100).length);
    // Progress was reported.
    expect(progress, isNotEmpty);
    expect(progress.last.completedFiles, 3);
    expect(progress.last.totalFiles, 3);
  });

  test('pattern filter honours a custom pattern list', () async {
    final hub = _FakeHub(<String, Uint8List>{
      'config.json': _bytes('{}'),
      'model.safetensors': _bytes('W'),
      'notes.txt': _bytes('x'),
    });
    await hub.start();
    addTearDown(hub.stop);

    final dir = await resolveOrDownloadModel(
      'acme/model',
      patterns: const <String>['*.json'],
      cacheRoot: tmp,
      host: hub.host,
    );

    expect(File('${dir.path}/config.json').existsSync(), isTrue);
    expect(File('${dir.path}/model.safetensors').existsSync(), isFalse);
    expect(File('${dir.path}/notes.txt').existsSync(), isFalse);
  });

  test('resumes a partial download from a .incomplete temp', () async {
    final full = _bytes('0123456789' * 50); // 500 bytes
    final hub = _FakeHub(<String, Uint8List>{'model.safetensors': full});
    await hub.start();
    addTearDown(hub.stop);

    // Pre-seed the cache dir with a half-written .incomplete temp.
    final modelDir = Directory('${tmp.path}/models/acme--m')
      ..createSync(recursive: true);
    final partial = full.sublist(0, 200);
    File('${modelDir.path}/model.safetensors.incomplete')
        .writeAsBytesSync(partial);

    final dir = await resolveOrDownloadModel(
      'acme/m',
      patterns: const <String>['*.safetensors'],
      cacheRoot: tmp,
      host: hub.host,
    );

    final out = File('${dir.path}/model.safetensors');
    expect(out.existsSync(), isTrue);
    expect(out.readAsBytesSync(), full);
    // The .incomplete temp was renamed away.
    expect(File('${modelDir.path}/model.safetensors.incomplete').existsSync(),
        isFalse);
    // Server saw a ranged (resume) request, not a full re-download.
    expect(hub.resolveHits['model.safetensors'], 1);
  });

  test('skips files already complete (size match)', () async {
    final full = _bytes('hello world');
    final hub = _FakeHub(<String, Uint8List>{'config.json': full});
    await hub.start();
    addTearDown(hub.stop);

    final modelDir = Directory('${tmp.path}/models/acme--m2')
      ..createSync(recursive: true);
    File('${modelDir.path}/config.json').writeAsBytesSync(full);

    await resolveOrDownloadModel(
      'acme/m2',
      patterns: const <String>['*.json'],
      cacheRoot: tmp,
      host: hub.host,
    );

    // Complete file is not re-fetched.
    expect(hub.resolveHits['config.json'], isNull);
  });

  test('401 raises an actionable error mentioning HF_TOKEN', () async {
    final hub = _FakeHub(
      <String, Uint8List>{'config.json': _bytes('{}')},
      requireToken: 'secret',
    );
    await hub.start();
    addTearDown(hub.stop);

    await expectLater(
      resolveOrDownloadModel('gated/repo', cacheRoot: tmp, host: hub.host),
      throwsA(isA<HubException>().having(
        (HubException e) => e.message,
        'message',
        contains('HF_TOKEN'),
      )),
    );
  });

  test('a valid token unlocks a gated repo', () async {
    final hub = _FakeHub(
      <String, Uint8List>{'config.json': _bytes('{"ok":true}')},
      requireToken: 'secret',
    );
    await hub.start();
    addTearDown(hub.stop);

    final dir = await resolveOrDownloadModel(
      'gated/repo',
      patterns: const <String>['*.json'],
      cacheRoot: tmp,
      host: hub.host,
      hfToken: 'secret',
    );
    expect(File('${dir.path}/config.json').existsSync(), isTrue);
  });

  test('404 on the tree raises a not-found error', () async {
    final hub = _FakeHub(<String, Uint8List>{}, notFound: true);
    await hub.start();
    addTearDown(hub.stop);

    await expectLater(
      resolveOrDownloadModel('missing/repo', cacheRoot: tmp, host: hub.host),
      throwsA(isA<HubException>().having(
        (HubException e) => e.message,
        'message',
        contains('not found'),
      )),
    );
  });
}
