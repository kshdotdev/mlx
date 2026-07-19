import 'dart:convert';
import 'dart:io';

import 'package:mlx_audio/src/tts/pocket_tts/pocket_tts_text.dart';
import 'package:mlx_audio/src/tts/pocket_tts/pocket_tts_tokenizer.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

/// Loads the committed real `tokenizer.json` and validates the Dart unigram +
/// byte-fallback tokenizer against the SENTENCEPIECE golden (the model's real
/// tokenizer == the python oracle). HF `tokenizers` diverges from sentencepiece
/// on byte-fallback/newline/metaspace cases (it emits unk where sentencepiece
/// byte-falls-back); the port correctly reproduces sentencepiece, so the golden
/// `ids` field is the sentencepiece authority. See tokenizer_ids.json and the
/// task report for the documented oracle-vs-brief call.
void main() {
  final tok = PocketTtsTokenizer.fromJsonString(
      File(fixturePath('pocket_tokenizer/tokenizer.json')).readAsStringSync());

  final goldenText = File('${_goldensDir()}/tokenizer_ids.json').readAsStringSync();
  final golden = (jsonDecode(goldenText) as Map).cast<String, Object?>();
  final cases = (golden['cases'] as Map).cast<String, Object?>();

  test('vocab size matches n_bins (4000)', () {
    expect(tok.vocabSize, 4000);
  });

  for (final entry in cases.entries) {
    final name = entry.key;
    final c = (entry.value as Map).cast<String, Object?>();
    final text = c['text'] as String;
    final expectedIds =
        (c['ids'] as List).map((e) => (e as num).toInt()).toList();
    test('tokenizer ids match sentencepiece — $name', () {
      final ids = tok.encode(text);
      expect(ids, equals(expectedIds),
          reason: 'text=${jsonEncode(text)}\n'
              'got=$ids\nexp(sentencepiece)=$expectedIds');
    });
  }

  test('decode round-trips through metaspace + byte fallback', () {
    // ASCII text decodes back to the (space-normalized) original.
    final ids = tok.encode('Hello world');
    expect(tok.decode(ids), 'Hello world');
  });

  test('splitIntoBestSentences yields non-empty chunks', () {
    final chunks = splitIntoBestSentences(tok, 'Hello there. How are you?');
    expect(chunks, isNotEmpty);
    for (final ch in chunks) {
      expect(ch.trim(), isNotEmpty);
    }
  });
}

String _goldensDir() {
  for (final rel in [
    'test/goldens/pocket_tts',
    'packages/mlx_audio/test/goldens/pocket_tts',
  ]) {
    if (Directory(rel).existsSync()) return rel;
  }
  throw StateError('goldens/pocket_tts not found');
}
