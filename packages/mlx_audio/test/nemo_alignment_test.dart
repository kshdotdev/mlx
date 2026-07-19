// Alignment assembly + merge tests. The Swift oracle suite has no direct
// NemoAlignment cases, so these are minimal construction/merge cases derived
// from the Swift `NemoAlignment` behavior (sentence splitting on punctuation,
// result trimming, token sorting, and the longest-contiguous merge).
import 'package:mlx_audio/src/stt/parakeet/nemo_alignment.dart';
import 'package:test/test.dart';

NemoAlignedToken tok(int id, String text, double start, [double dur = 0.1]) =>
    NemoAlignedToken(id: id, text: text, start: start, duration: dur);

void main() {
  group('tokensToSentences', () {
    test('closes a sentence on "." when the next token starts a word', () {
      final tokens = <NemoAlignedToken>[
        tok(1, 'Hi', 0.0),
        tok(2, '.', 0.1),
        tok(3, ' there', 0.2),
        tok(4, '!', 0.3),
      ];
      final sentences = NemoAlignment.tokensToSentences(tokens);
      expect(sentences.map((s) => s.text).toList(),
          <String>['Hi.', ' there!']);
    });

    test('a trailing "." closes the final sentence', () {
      final tokens = <NemoAlignedToken>[
        tok(1, 'ok', 0.0),
        tok(2, '.', 0.1),
      ];
      final sentences = NemoAlignment.tokensToSentences(tokens);
      expect(sentences.length, 1);
      expect(sentences.single.text, 'ok.');
    });

    test('"?" closes a sentence; a run with no terminal punctuation is one', () {
      expect(
        NemoAlignment.tokensToSentences(<NemoAlignedToken>[
          tok(1, 'why', 0.0),
          tok(2, '?', 0.1),
          tok(3, ' yes', 0.2),
        ]).map((s) => s.text).toList(),
        <String>['why?', ' yes'],
      );
    });
  });

  group('sentencesToResult', () {
    test('joins sentence texts and trims the whole transcript', () {
      final sentences = NemoAlignment.tokensToSentences(<NemoAlignedToken>[
        tok(1, ' Hello', 0.0),
        tok(2, '.', 0.1),
      ]);
      final result = NemoAlignment.sentencesToResult(sentences);
      expect(result.text, 'Hello.'); // leading space trimmed
      expect(result.sentences.length, 1);
    });
  });

  group('NemoAlignedSentence', () {
    test('sorts tokens by start and derives start/end/duration', () {
      final s = NemoAlignedSentence(text: 'ba', tokens: <NemoAlignedToken>[
        tok(2, 'a', 0.2, 0.1),
        tok(1, 'b', 0.0, 0.1),
      ]);
      expect(s.tokens.map((t) => t.id).toList(), <int>[1, 2]);
      expect(s.start, 0.0);
      expect(s.end, closeTo(0.3, 1e-12));
      expect(s.duration, closeTo(0.3, 1e-12));
    });
  });

  group('mergeLongestContiguous', () {
    test('non-overlapping sequences are concatenated', () {
      final a = <NemoAlignedToken>[tok(1, 'a', 0.0)];
      final b = <NemoAlignedToken>[tok(2, 'b', 0.5)];
      final merged =
          NemoAlignment.mergeLongestContiguous(a, b, overlapDuration: 0.2);
      expect(merged.map((t) => t.id).toList(), <int>[1, 2]);
    });

    test('stitches along the longest matching run through the overlap', () {
      final a = <NemoAlignedToken>[
        tok(1, 'a', 0.0),
        tok(2, 'b', 0.1),
        tok(3, 'c', 0.2),
      ];
      final b = <NemoAlignedToken>[
        tok(2, 'b', 0.1),
        tok(3, 'c', 0.2),
        tok(4, 'd', 0.3),
      ];
      final merged =
          NemoAlignment.mergeLongestContiguous(a, b, overlapDuration: 0.4);
      expect(merged.map((t) => t.id).toList(), <int>[1, 2, 3, 4]);
    });
  });
}
