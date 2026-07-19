/// PocketTTS text preparation + sentence chunking.
///
/// Dart port of the python oracle `mlx_audio.tts.models.pocket_tts.pocket_tts`
/// `prepare_text_prompt` / `split_into_best_sentences` (which the Swift
/// `PocketTTSTextUtils.swift` mirrors). Where the two references differ, the
/// **python oracle wins** (goldens are the authority):
///   * `split_into_best_sentences` drops the FIRST id of `encode(".!...?")`
///     (`_, *end = ...tolist()`) — the leading-metaspace artifact — whereas the
///     Swift keeps all of them. This port drops it, matching python.
///   * word counting uses python `str.split()` semantics (split on whitespace
///     runs, drop empties), not Swift's `split(separator:" ")`.
library;

import 'pocket_tts_tokenizer.dart';

/// python `str.split()` (with no sep): split on whitespace runs, drop empties.
///
/// The single word-count helper shared by `prepare_text_prompt` here and the
/// generate loop's per-chunk length estimate ([pocket_tts_model.dart]); python
/// uses `str.split()` semantics (whitespace runs, empties dropped), **not**
/// Swift's `split(separator: " ")` — see doc/PORT_NOTES.md.
int wordCount(String text) =>
    text.split(RegExp(r'\s+')).where((s) => s.isNotEmpty).length;

final RegExp _alnum = RegExp(r'^[\p{L}\p{N}]$', unicode: true);

/// Prepares [text] and returns the prepared string plus the `framesAfterEos`
/// guess. Port of python `prepare_text_prompt`.
///
/// Throws [ArgumentError] on empty input.
(String, int) prepareTextPrompt(String text) {
  var t = text.trim();
  if (t.isEmpty) {
    throw ArgumentError('Text prompt cannot be empty');
  }
  t = t.replaceAll('\n', ' ').replaceAll('\r', ' ').replaceAll('  ', ' ');

  final numberOfWords = wordCount(t);
  final framesAfterEosGuess = numberOfWords <= 4 ? 3 : 1;

  // Capitalize the first character when it is not already uppercase (python
  // `if not text[0].isupper()`).
  final firstCp = t.runes.first;
  final first = String.fromCharCode(firstCp);
  final firstIsUpper = first.toLowerCase() != first; // has a distinct lower form
  if (!firstIsUpper) {
    t = first.toUpperCase() + t.substring(first.length);
  }

  // Append '.' when the last character is alphanumeric.
  final lastCp = t.runes.last;
  final last = String.fromCharCode(lastCp);
  if (_alnum.hasMatch(last)) {
    t = '$t.';
  }

  if (wordCount(t) < 5) {
    t = '${' ' * 8}$t';
  }
  return (t, framesAfterEosGuess);
}

/// Splits [textToGenerate] into sentence-boundary chunks of at most
/// `maxNbTokensInChunk` (50) tokens. Port of python `split_into_best_sentences`.
List<String> splitIntoBestSentences(
    PocketTtsTokenizer tokenizer, String textToGenerate) {
  final (prepared, _) = prepareTextPrompt(textToGenerate);
  final cleaned = prepared.trim();

  final tokens = tokenizer.encode(cleaned);
  // python `_, *end_of_sentence_tokens = tokenizer(".!...?").tokens[0].tolist()`
  // — drop the leading metaspace-merged id.
  final endEncoded = tokenizer.encode('.!...?');
  final endOfSentenceTokens =
      endEncoded.length > 1 ? endEncoded.sublist(1).toSet() : <int>{};

  if (tokens.isEmpty) return <String>[cleaned];

  final endOfSentenceIndices = <int>[0];
  var previousWasEnd = false;
  for (var idx = 0; idx < tokens.length; idx++) {
    if (endOfSentenceTokens.contains(tokens[idx])) {
      previousWasEnd = true;
    } else {
      if (previousWasEnd) endOfSentenceIndices.add(idx);
      previousWasEnd = false;
    }
  }
  endOfSentenceIndices.add(tokens.length);

  final nbTokensAndSentences = <(int, String)>[];
  for (var i = 0; i < endOfSentenceIndices.length - 1; i++) {
    final start = endOfSentenceIndices[i];
    final end = endOfSentenceIndices[i + 1];
    final slice = tokens.sublist(start, end);
    nbTokensAndSentences.add((end - start, tokenizer.decode(slice)));
  }

  const maxNbTokensInChunk = 50;
  final chunks = <String>[];
  var current = '';
  var currentCount = 0;
  for (final (count, sentence) in nbTokensAndSentences) {
    if (current.isEmpty) {
      current = sentence;
      currentCount = count;
      continue;
    }
    if (currentCount + count > maxNbTokensInChunk) {
      chunks.add(current.trim());
      current = sentence;
      currentCount = count;
    } else {
      current = '$current $sentence';
      currentCount += count;
    }
  }
  if (current.isNotEmpty) chunks.add(current.trim());
  return chunks;
}
