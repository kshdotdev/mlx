/// TDD for the Whisper tokenizer fallback download (port of
/// `WhisperModel.downloadTokenizerAssets`): the vocab-size → repo mapping and
/// the `downloadWhisperTokenizer` flow against a fake Hugging Face hub — correct
/// repo per vocab size, the Swift file list requested, isolation into a
/// `<repo>_tokenizer_only` dir, a cached second call that hits no network, and a
/// hard error when the download omits `tokenizer.json`.
///
/// Network-free: the fake server binds to `127.0.0.1:0`.
library;

import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:mlx_audio/src/stt/whisper/whisper_fallback.dart';
import 'package:test/test.dart';

/// A minimal fake HF hub that records the repo it was asked about and counts
/// tree/resolve hits, so the "cached call hits no network" assertion is exact.
class _FakeHub {
  _FakeHub(this.files);

  /// path (relative, forward-slash) -> file bytes.
  final Map<String, Uint8List> files;

  HttpServer? _server;
  int get port => _server!.port;
  String get host => 'http://127.0.0.1:$port';

  int treeHits = 0;
  final Map<String, int> resolveHits = <String, int>{};
  final List<String> requestedRepos = <String>[];

  Future<void> start() async {
    _server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
    _server!.listen(_handle);
  }

  Future<void> stop() async => _server?.close(force: true);

  int get totalResolveHits =>
      resolveHits.values.fold(0, (int a, int b) => a + b);

  Future<void> _handle(HttpRequest req) async {
    final path = req.uri.path;
    final treeIdx = path.indexOf('/tree/main');
    if (treeIdx >= 0) {
      treeHits++;
      // /api/models/<repo>/tree/main -> capture <repo>.
      const prefix = '/api/models/';
      if (path.startsWith(prefix)) {
        requestedRepos.add(path.substring(prefix.length, treeIdx));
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

    const marker = '/resolve/main/';
    final idx = path.indexOf(marker);
    if (idx >= 0) {
      final rel = Uri.decodeComponent(path.substring(idx + marker.length));
      final bytes = files[rel];
      if (bytes == null) {
        req.response.statusCode = HttpStatus.notFound;
        await req.response.close();
        return;
      }
      resolveHits[rel] = (resolveHits[rel] ?? 0) + 1;
      req.response
        ..statusCode = HttpStatus.ok
        ..add(bytes);
      await req.response.close();
      return;
    }

    req.response.statusCode = HttpStatus.notFound;
    await req.response.close();
  }
}

Uint8List _bytes(String s) => Uint8List.fromList(utf8.encode(s));

/// The Swift file list, all present, so the cached short-circuit can trigger.
Map<String, Uint8List> _allTokenizerFiles() => <String, Uint8List>{
      for (final name in kWhisperTokenizerFiles) name: _bytes('$name-contents'),
    };

void main() {
  group('whisperTokenizerRepoForVocab (matches WhisperModel.swift)', () {
    test('51866 -> large-v3, 51865 -> medium, 51864 -> medium.en', () {
      expect(whisperTokenizerRepoForVocab(51866), 'openai/whisper-large-v3');
      expect(whisperTokenizerRepoForVocab(51865), 'openai/whisper-medium');
      expect(whisperTokenizerRepoForVocab(51864), 'openai/whisper-medium.en');
    });

    test('any other vocab size falls back to large-v3', () {
      expect(whisperTokenizerRepoForVocab(0), 'openai/whisper-large-v3');
      expect(whisperTokenizerRepoForVocab(99999), 'openai/whisper-large-v3');
    });
  });

  group('downloadWhisperTokenizer (fake hub)', () {
    late Directory tmp;
    setUp(() => tmp = Directory.systemTemp.createTempSync('whisper_fb_'));
    tearDown(() {
      if (tmp.existsSync()) tmp.deleteSync(recursive: true);
    });

    test('picks the vocab-size repo, downloads the Swift file list, isolates '
        'a _tokenizer_only dir', () async {
      final hub = _FakeHub(_allTokenizerFiles());
      await hub.start();
      addTearDown(hub.stop);

      final dir = await downloadWhisperTokenizer(
        vocabSize: 51865,
        cacheRoot: tmp,
        host: hub.host,
      );

      // vocab 51865 -> openai/whisper-medium; isolated dir suffix.
      expect(dir.path, endsWith('models/openai--whisper-medium_tokenizer_only'));
      expect(hub.requestedRepos, contains('openai/whisper-medium'));
      // Every file in the Swift list was fetched into the dir.
      for (final name in kWhisperTokenizerFiles) {
        expect(File('${dir.path}/$name').existsSync(), isTrue,
            reason: 'missing $name');
      }
      expect(hub.totalResolveHits, kWhisperTokenizerFiles.length);
    });

    test('a cached second call hits no network', () async {
      final hub = _FakeHub(_allTokenizerFiles());
      await hub.start();
      addTearDown(hub.stop);

      await downloadWhisperTokenizer(
          vocabSize: 51865, cacheRoot: tmp, host: hub.host);
      final treeAfterFirst = hub.treeHits;
      final resolveAfterFirst = hub.totalResolveHits;

      await downloadWhisperTokenizer(
          vocabSize: 51865, cacheRoot: tmp, host: hub.host);

      // No new tree listing and no new file fetches on the cached call.
      expect(hub.treeHits, treeAfterFirst);
      expect(hub.totalResolveHits, resolveAfterFirst);
    });

    test('throws when the download omits tokenizer.json', () async {
      final files = _allTokenizerFiles()..remove('tokenizer.json');
      final hub = _FakeHub(files);
      await hub.start();
      addTearDown(hub.stop);

      await expectLater(
        downloadWhisperTokenizer(
            vocabSize: 51864, cacheRoot: tmp, host: hub.host),
        throwsA(isA<Exception>()),
      );
    });
  });
}
