/// Parakeet id→piece detokenizer.
///
/// Dart port of `ParakeetTokenizer.swift`. Maps token ids to their SentencePiece
/// surface form, turning the `▁` (U+2581) word-boundary marker into a space and
/// dropping special tokens (`<|…|>`, `<unk>`, `<pad>`) and out-of-range ids.
///
/// Difference vs the parakeet-mlx oracle: parakeet-mlx's `tokenizer.decode` does
/// only the `▁`→space replacement with no special-token filtering (blank is
/// filtered upstream by the decode loop). The Swift port — and this port — add
/// [isSpecialToken] filtering so control/`<unk>`/`<pad>` pieces never leak into
/// the transcript. On vocabularies without special pieces (e.g. the test
/// fixture) the two are identical.
library;

/// Detokenizer helpers mirroring the Swift `ParakeetTokenizer` enum namespace.
abstract final class ParakeetTokenizer {
  /// Whether the piece at [tokenId] is a special token: a `<|…|>` control token,
  /// `<unk>`, or `<pad>`. Out-of-range ids are not special (mirrors the Swift
  /// bounds guard).
  static bool isSpecialToken(int tokenId, List<String> vocabulary) {
    if (tokenId < 0 || tokenId >= vocabulary.length) return false;
    final piece = vocabulary[tokenId];
    return (piece.startsWith('<|') && piece.endsWith('|>')) ||
        piece == '<unk>' ||
        piece == '<pad>';
  }

  /// Decodes [tokens] to text against [vocabulary]: `▁`→space, special tokens
  /// and out-of-range ids skipped, pieces concatenated.
  static String decode(List<int> tokens, List<String> vocabulary) {
    final parts = <String>[];
    for (final token in tokens) {
      if (token < 0 || token >= vocabulary.length) continue;
      if (isSpecialToken(token, vocabulary)) continue;
      parts.add(vocabulary[token].replaceAll('▁', ' '));
    }
    return parts.join();
  }
}
