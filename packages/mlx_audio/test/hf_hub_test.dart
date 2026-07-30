import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:crypto/crypto.dart' as crypto;
import 'package:mlx_audio/mlx_audio.dart';
import 'package:test/test.dart';

/// A minimal fake of the Hugging Face hub for hf_hub.dart unit tests.
///
/// Serves the two endpoints the downloader uses, at any revision:
///   * `GET /api/models/<repo>/tree/<rev>` — a JSON file tree.
///   * `GET /<repo>/resolve/<rev>/<path>`  — file bytes (with `Range` support).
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

  /// Revisions seen on the tree endpoint, in request order.
  final List<String> treeRevisions = <String>[];

  /// Revision seen on the resolve endpoint, per repo-relative path.
  final Map<String, String> resolveRevisions = <String, String>{};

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
    final tree = RegExp(r'/tree/([^/]+)$').firstMatch(path);
    if (tree != null) {
      treeRevisions.add(tree.group(1)!);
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
      final listing = <Map<String, Object?>>[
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
        ..write(jsonEncode(listing));
      await req.response.close();
      return;
    }

    final resolve = RegExp(r'/resolve/([^/]+)/(.+)$').firstMatch(path);
    if (resolve != null) {
      final rel = Uri.decodeComponent(resolve.group(2)!);
      resolveRevisions[rel] = resolve.group(1)!;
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
      if (rangeHeader != null) {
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

/// The lowercase-hex SHA-256 a pin has to carry for [bytes].
String _sha256(Uint8List bytes) => crypto.sha256.convert(bytes).toString();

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

  test('the default revision is main', () async {
    final hub = _FakeHub(<String, Uint8List>{'config.json': _bytes('{}')});
    await hub.start();
    addTearDown(hub.stop);

    await resolveOrDownloadModel(
      'acme/floating',
      patterns: const <String>['*.json'],
      cacheRoot: tmp,
      host: hub.host,
    );

    expect(hub.treeRevisions, <String>['main']);
    expect(hub.resolveRevisions['config.json'], 'main');
  });

  test('an explicit revision reaches both the tree and the resolve URL',
      () async {
    const revision = '74af1538ebace37b0fcc667a6a8a3d902d73eee0';
    final hub = _FakeHub(<String, Uint8List>{
      'config.json': _bytes('{}'),
      'model.safetensors': _bytes('W' * 16),
    });
    await hub.start();
    addTearDown(hub.stop);

    await resolveOrDownloadModel(
      'acme/pinned',
      revision: revision,
      cacheRoot: tmp,
      host: hub.host,
    );

    expect(hub.treeRevisions, <String>[revision]);
    expect(hub.resolveRevisions['config.json'], revision);
    expect(hub.resolveRevisions['model.safetensors'], revision);
  });

  test('a pinned repo round-trips when every hash matches', () async {
    final config = _bytes('{"model_type":"smart_turn_v3"}');
    final weights = _bytes('WEIGHTS' * 64);
    final hub = _FakeHub(<String, Uint8List>{
      'config.json': config,
      'model.safetensors': weights,
    });
    await hub.start();
    addTearDown(hub.stop);

    final dir = await resolveOrDownloadModel(
      'acme/pinned',
      revision: 'abc123',
      pinned: <PinnedFile>[
        PinnedFile(
          fileName: 'config.json',
          sha256: _sha256(config),
          byteCount: config.length,
        ),
        PinnedFile(
          fileName: 'model.safetensors',
          sha256: _sha256(weights),
          byteCount: weights.length,
        ),
      ],
      cacheRoot: tmp,
      host: hub.host,
    );

    expect(File('${dir.path}/config.json').readAsBytesSync(), config);
    expect(File('${dir.path}/model.safetensors').readAsBytesSync(), weights);
    // Every temp was renamed away.
    expect(File('${dir.path}/model.safetensors.incomplete').existsSync(),
        isFalse);
  });

  test('a sha256 mismatch raises HubIntegrityException and leaves no file',
      () async {
    final weights = _bytes('WEIGHTS' * 64);
    final wrong = '0' * 64;
    final hub = _FakeHub(<String, Uint8List>{'model.safetensors': weights});
    await hub.start();
    addTearDown(hub.stop);

    await expectLater(
      resolveOrDownloadModel(
        'acme/tampered',
        patterns: const <String>['*.safetensors'],
        pinned: <PinnedFile>[
          PinnedFile(
            fileName: 'model.safetensors',
            sha256: wrong,
            byteCount: weights.length,
          ),
        ],
        cacheRoot: tmp,
        host: hub.host,
      ),
      throwsA(isA<HubIntegrityException>()
          .having((HubIntegrityException e) => e.file, 'file',
              'model.safetensors')
          .having((HubIntegrityException e) => e.expected, 'expected', wrong)
          .having((HubIntegrityException e) => e.actual, 'actual',
              _sha256(weights))),
    );

    // Atomic: neither the final name nor the temp survives a failed verify, so
    // a retry starts clean instead of resuming a poisoned temp.
    final modelDir = Directory('${tmp.path}/models/acme--tampered');
    expect(File('${modelDir.path}/model.safetensors').existsSync(), isFalse);
    expect(File('${modelDir.path}/model.safetensors.incomplete').existsSync(),
        isFalse);
  });

  test('a pinned byte-count match skips the download', () async {
    final weights = _bytes('W' * 64);
    final hub = _FakeHub(<String, Uint8List>{'model.safetensors': weights});
    await hub.start();
    addTearDown(hub.stop);

    // Same size, different bytes: the warm-cache path is byte-count only (as in
    // the Swift `SmartTurnWeights.isDownloaded`), so it must not re-hash — and
    // must not re-fetch.
    final modelDir = Directory('${tmp.path}/models/acme--warm')
      ..createSync(recursive: true);
    File('${modelDir.path}/model.safetensors')
        .writeAsBytesSync(_bytes('X' * 64));

    await resolveOrDownloadModel(
      'acme/warm',
      patterns: const <String>['*.safetensors'],
      pinned: <PinnedFile>[
        PinnedFile(
          fileName: 'model.safetensors',
          sha256: _sha256(weights),
          byteCount: weights.length,
        ),
      ],
      cacheRoot: tmp,
      host: hub.host,
    );

    expect(hub.resolveHits['model.safetensors'], isNull);
  });

  test('a pinned byte-count mismatch re-downloads the file', () async {
    final weights = _bytes('W' * 64);
    final hub = _FakeHub(<String, Uint8List>{'model.safetensors': weights});
    await hub.start();
    addTearDown(hub.stop);

    // A truncated leftover under the final name (kill -9 mid-rename).
    final modelDir = Directory('${tmp.path}/models/acme--truncated')
      ..createSync(recursive: true);
    final target = File('${modelDir.path}/model.safetensors')
      ..writeAsBytesSync(weights.sublist(0, 10));

    await resolveOrDownloadModel(
      'acme/truncated',
      patterns: const <String>['*.safetensors'],
      pinned: <PinnedFile>[
        PinnedFile(
          fileName: 'model.safetensors',
          sha256: _sha256(weights),
          byteCount: weights.length,
        ),
      ],
      cacheRoot: tmp,
      host: hub.host,
    );

    expect(hub.resolveHits['model.safetensors'], 1);
    expect(target.readAsBytesSync(), weights);
  });

  test('a pin the patterns exclude is an error, not a silent skip', () async {
    final hub = _FakeHub(<String, Uint8List>{
      'config.json': _bytes('{}'),
      'model.safetensors': _bytes('W'),
    });
    await hub.start();
    addTearDown(hub.stop);

    await expectLater(
      resolveOrDownloadModel(
        'acme/partial',
        patterns: const <String>['*.json'],
        pinned: <PinnedFile>[
          const PinnedFile(
            fileName: 'model.safetensors',
            sha256: 'unused',
            byteCount: 1,
          ),
        ],
        cacheRoot: tmp,
        host: hub.host,
      ),
      throwsA(isA<HubException>().having(
        (HubException e) => e.message,
        'message',
        contains('model.safetensors'),
      )),
    );
  });
}
