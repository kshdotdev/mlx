import 'dart:io';

import 'package:mlx_audio/src/tts/pocket_tts/pocket_tts_text.dart';
import 'package:mlx_audio/src/tts/pocket_tts/pocket_tts_tokenizer.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

/// Unit tests for `prepare_text_prompt` and `split_into_best_sentences`
/// behaviour (python-oracle semantics).
void main() {
  test('prepareTextPrompt capitalizes, appends period, guesses frames', () {
    final (t, guess) = prepareTextPrompt('hello world');
    // <=4 words -> guess 3; <5 words -> 8-space prefix; capitalize + append '.'.
    expect(guess, 3);
    expect(t, '${' ' * 8}Hello world.');
  });

  test('prepareTextPrompt keeps long prompts unprefixed, guess 1', () {
    final (t, guess) =
        prepareTextPrompt('this is a longer sentence with many words');
    expect(guess, 1);
    expect(t.startsWith(' ' * 8), isFalse);
    expect(t, 'This is a longer sentence with many words.');
  });

  test('prepareTextPrompt does not double-append punctuation', () {
    final (t, _) = prepareTextPrompt('Already done!');
    expect(t.endsWith('!'), isTrue);
    expect(t.endsWith('.'), isFalse);
  });

  test('prepareTextPrompt collapses newlines and double spaces', () {
    final (t, _) = prepareTextPrompt('Line one\nline two  spaced');
    expect(t.contains('\n'), isFalse);
    expect(t.contains('  '), isFalse);
  });

  test('prepareTextPrompt rejects empty input', () {
    expect(() => prepareTextPrompt('   '), throwsArgumentError);
  });

  test('splitIntoBestSentences returns the whole single sentence as one chunk',
      () {
    final tok = PocketTtsTokenizer.fromJsonString(
        File(fixturePath('pocket_tokenizer/tokenizer.json')).readAsStringSync());
    final chunks =
        splitIntoBestSentences(tok, 'Hello, this is a test of the PocketTTS model.');
    expect(chunks.length, 1);
  });
}
