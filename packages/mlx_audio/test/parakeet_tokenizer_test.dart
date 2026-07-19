// Ports the tokenizer oracle case from mlx-audio-swift
// `Tests/MLXAudioSTTTests.swift` (`tokenizerFiltersSpecialTokens`, ~:3091-3104):
// round-trip decode plus isSpecialToken decision rows, verbatim.
import 'package:mlx_audio/src/stt/parakeet/parakeet_tokenizer.dart';
import 'package:test/test.dart';

void main() {
  group('ParakeetTokenizer (ported Swift oracle)', () {
    const vocab = <String>[
      '<unk>',
      '<|nospeech|>',
      '<pad>',
      '<|startoftranscript|>',
      '<|pnc|>',
      '<|ru|>',
      '▁',
      'h',
      'e',
      'l',
      'o',
    ];

    test('decode filters special tokens and maps U+2581 to space', () {
      final tokens = <int>[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 10];
      expect(ParakeetTokenizer.decode(tokens, vocab), ' hello');
    });

    test('isSpecialToken decision rows', () {
      expect(ParakeetTokenizer.isSpecialToken(0, vocab), true); // <unk>
      expect(ParakeetTokenizer.isSpecialToken(2, vocab), true); // <pad>
      expect(ParakeetTokenizer.isSpecialToken(3, vocab), true); // <|start...|>
      expect(ParakeetTokenizer.isSpecialToken(5, vocab), true); // <|ru|>
      expect(ParakeetTokenizer.isSpecialToken(7, vocab), false); // h
      expect(ParakeetTokenizer.isSpecialToken(99, vocab), false); // out of range
    });

    test('out-of-range and negative ids are skipped by decode', () {
      expect(ParakeetTokenizer.decode(<int>[7, 99, 8, -1, 9, 9, 10], vocab),
          'hello');
    });

    test('a bare U+2581 decodes to a single space', () {
      expect(ParakeetTokenizer.decode(<int>[6], vocab), ' ');
    });
  });
}
