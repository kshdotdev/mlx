import 'package:mlx_audio/mlx_audio.dart';
import 'package:test/test.dart';

void main() {
  group('normalizeTranscript', () {
    test('trims, collapses whitespace, lowercases', () {
      expect(
        normalizeTranscript('  The   Quick\tBrown\nFox  '),
        'the quick brown fox',
      );
    });

    test('strips terminal sentence punctuation', () {
      expect(normalizeTranscript('Hello world.'), 'hello world');
      expect(normalizeTranscript('Really?!'), 'really');
      expect(normalizeTranscript('one, two, three,'), 'one, two, three');
    });

    test('keeps interior punctuation', () {
      expect(normalizeTranscript("It's a test."), "it's a test");
    });

    test('empty stays empty', () {
      expect(normalizeTranscript('   '), '');
    });
  });

  group('wordErrorRate', () {
    test('identical strings score 0', () {
      expect(wordErrorRate('the quick brown fox', 'the quick brown fox'), 0.0);
    });

    test('single substitution over 4 words = 0.25', () {
      expect(wordErrorRate('the quick brown fox', 'the quick brown cat'), 0.25);
    });

    test('single deletion over 4 words = 0.25', () {
      expect(wordErrorRate('the quick brown fox', 'the quick brown'), 0.25);
    });

    test('single insertion over 4 words = 0.25', () {
      expect(
        wordErrorRate('the quick brown fox', 'the quick brown fox jumps'),
        0.25,
      );
    });

    test('case- and punctuation-insensitive', () {
      expect(wordErrorRate('The quick, brown fox.', 'the quick brown fox'), 0.0);
    });

    test('two empty inputs score 0', () {
      expect(wordErrorRate('', ''), 0.0);
    });

    test('empty reference with non-empty hypothesis is non-zero', () {
      expect(wordErrorRate('', 'a b'), greaterThan(0.0));
    });

    test('completely different sentence of equal length scores 1', () {
      expect(wordErrorRate('a b c', 'x y z'), 1.0);
    });
  });
}
