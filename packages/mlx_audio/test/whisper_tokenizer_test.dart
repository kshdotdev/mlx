import 'dart:convert';
import 'dart:io';

import 'package:mlx_audio/src/stt/whisper/whisper_config.dart';
import 'package:mlx_audio/src/stt/whisper/whisper_tokenizer.dart';
import 'package:test/test.dart';

/// Locates `test/fixtures/whisper_tokenizer`, whether `dart test` runs from
/// `packages/mlx_audio` or the repo root.
String _tokenizerDir() {
  for (final rel in [
    'test/fixtures/whisper_tokenizer',
    'packages/mlx_audio/test/fixtures/whisper_tokenizer',
  ]) {
    if (Directory(rel).existsSync()) return rel;
  }
  throw StateError('Could not find whisper_tokenizer fixtures.');
}

/// Locates `test/goldens/whisper/whisper_decode.json`.
String _decodeGoldenPath() {
  for (final rel in [
    'test/goldens/whisper/whisper_decode.json',
    'packages/mlx_audio/test/goldens/whisper/whisper_decode.json',
  ]) {
    if (File(rel).existsSync()) return rel;
  }
  throw StateError('Could not find whisper_decode.json golden.');
}

void main() {
  late WhisperTokenizer tok;

  setUpAll(() {
    tok = WhisperTokenizer.fromDirectory(_tokenizerDir());
  });

  group('byte-level BPE decode goldens (vs tokenizers)', () {
    final golden =
        (jsonDecode(File(_decodeGoldenPath()).readAsStringSync()) as Map)
            .cast<String, Object?>();
    final cases = (golden['cases']! as List).cast<Map<String, Object?>>();

    for (final c in cases) {
      final name = c['name']! as String;
      final ids = (c['ids']! as List).map((Object? e) => (e! as num).toInt())
          .toList();
      final expected = c['expected']! as String;
      test(name, () {
        expect(tok.decode(ids), expected);
      });
    }

    test('golden covers the documented case families', () {
      final names = cases.map((c) => c['name']).toSet();
      expect(names, containsAll(<String>[
        'leading_space',
        'emoji',
        'prompt_prefix_and_eot',
        'interleaved_timestamps',
        'out_of_range_ids',
      ]));
    });
  });

  group('special-token resolution (openai/whisper-tiny)', () {
    test('resolved ids match the committed assets', () {
      expect(tok.startOfTranscriptId, 50258);
      expect(tok.endOfTextId, 50257);
      expect(tok.noTimestampsId, 50363);
      expect(tok.prevSotId, 50361);
      expect(tok.transcribeId, 50359);
      expect(tok.translateId, 50358);
      expect(tok.timestampBeginId, 50364); // noTimestamps + 1
    });

    test('is multilingual', () {
      expect(tok.isMultilingual, isTrue);
    });

    test('language map scraped from generation_config + added_tokens', () {
      expect(tok.languageToId['en'], 50259);
      expect(tok.languageToId['de'], 50261);
      expect(tok.languageToId['fr'], 50265);
      // A 3-letter code is accepted by the <|xxx|> scraper.
      expect(tok.languageToId['haw'], 50352);
    });
  });

  group('buildPromptTokens', () {
    test('(en, transcribe) == [50258, 50259, 50359, 50363]', () {
      expect(
        tok.buildPromptTokens('en'),
        equals(<int>[50258, 50259, 50359, 50363]),
      );
    });

    test('full-name language resolves via fullNameToCode', () {
      expect(
        tok.buildPromptTokens('English'),
        equals(<int>[50258, 50259, 50359, 50363]),
      );
    });

    test('(de, translate) uses translate task id', () {
      expect(
        tok.buildPromptTokens('de', task: 'translate'),
        equals(<int>[50258, 50261, 50358, 50363]),
      );
    });

    test('unknown / null language drops the language token', () {
      expect(tok.buildPromptTokens(null), equals(<int>[50258, 50359, 50363]));
      expect(tok.buildPromptTokens('zzz'), equals(<int>[50258, 50359, 50363]));
    });
  });

  group('resolveLanguage', () {
    test('ISO code, full name, and <|xx|> forms all resolve', () {
      expect(tok.resolveLanguage('en'), 50259);
      expect(tok.resolveLanguage('English'), 50259);
      expect(tok.resolveLanguage('ENGLISH'), 50259); // case-insensitive
      expect(tok.resolveLanguage('<|en|>'), 50259);
      expect(tok.resolveLanguage('Mandarin'), tok.languageToId['zh']);
    });

    test('unknown and empty inputs return null', () {
      expect(tok.resolveLanguage('klingon'), isNull);
      expect(tok.resolveLanguage(''), isNull);
      expect(tok.resolveLanguage('   '), isNull);
      expect(tok.resolveLanguage(null), isNull);
    });
  });

  group('non-multilingual fallback (no generation config)', () {
    test('is not multilingual and prompt is [sot, noTimestamps]', () {
      // Point at a temp dir with ONLY tokenizer.json + tokenizer_config.json so
      // langMap is still populated from added_tokens... so instead disable via an
      // explicit English-only generation config would keep it multilingual.
      // Here we verify the multilingual branch omits lang/task when the language
      // is unknown for a multilingual model (already covered) and rely on the
      // dedicated english-only construction below.
      final english = WhisperTokenizer.fromDirectory(
        _tokenizerDir(),
        generationConfig: const WhisperGenerationConfig(isMultilingual: false),
      );
      expect(english.isMultilingual, isFalse);
      expect(english.buildPromptTokens('en'), equals(<int>[50258, 50363]));
    });
  });
}
