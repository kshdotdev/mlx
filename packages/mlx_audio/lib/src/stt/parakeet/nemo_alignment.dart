/// Aligned-token → sentence → result assembly for the NeMo RNN-T family.
///
/// Dart port of `NemoAlignment.swift`. Pure host-side data structures and
/// list logic (no MLX): the decode loop produces [NemoAlignedToken]s with
/// second-valued `start`/`duration`, and this module groups them into sentences
/// (punctuation-driven splitting) and finalizes a [NemoAlignedResult].
///
/// The two chunk-merge helpers ([NemoAlignment.mergeLongestContiguous],
/// [NemoAlignment.mergeLongestCommonSubsequence]) are ported for fidelity with
/// the Swift; they are used only by the multi-chunk transcription path (not the
/// single whole-clip `generate` this phase targets).
library;

/// One decoded token with its aligned time span in seconds
/// (`NemoAlignedToken`). `start`/`duration` are mutable to mirror the Swift
/// value-type `var` fields (the chunk path offsets `start`).
class NemoAlignedToken {
  NemoAlignedToken({
    required this.id,
    required this.text,
    required this.start,
    required this.duration,
  });

  final int id;
  final String text;
  double start;
  double duration;

  /// End time in seconds (`start + duration`).
  double get end => start + duration;
}

/// A sentence: its concatenated text and the tokens it spans, sorted by start
/// time (`NemoAlignedSentence`).
class NemoAlignedSentence {
  NemoAlignedSentence({required this.text, required List<NemoAlignedToken> tokens})
      : tokens = (List<NemoAlignedToken>.of(tokens)
          ..sort((a, b) => a.start.compareTo(b.start)));

  final String text;
  final List<NemoAlignedToken> tokens;

  double get start => tokens.isEmpty ? 0 : tokens.first.start;
  double get end => tokens.isEmpty ? 0 : tokens.last.end;
  double get duration => end - start;
}

/// The final transcription: trimmed full text plus its sentences
/// (`NemoAlignedResult`).
class NemoAlignedResult {
  NemoAlignedResult({required String text, required this.sentences})
      : text = text.trim();

  final String text;
  final List<NemoAlignedSentence> sentences;
}

/// Raised when [NemoAlignment.mergeLongestContiguous] finds no strong overlap
/// between two chunk token sequences (`NemoAlignmentError.noStrongOverlap`).
class NemoAlignmentError implements Exception {
  const NemoAlignmentError(this.message);
  final String message;
  @override
  String toString() => 'NemoAlignmentError: $message';

  static const NemoAlignmentError noStrongOverlap =
      NemoAlignmentError('no strong overlap');
}

/// Assembly helpers mirroring the Swift `NemoAlignment` enum namespace.
abstract final class NemoAlignment {
  /// Groups [tokens] into sentences, closing a sentence after terminal
  /// punctuation (port of `tokensToSentences`).
  static List<NemoAlignedSentence> tokensToSentences(
      List<NemoAlignedToken> tokens) {
    final sentences = <NemoAlignedSentence>[];
    var current = <NemoAlignedToken>[];

    for (var i = 0; i < tokens.length; i++) {
      final token = tokens[i];
      current.add(token);
      if (_shouldCloseSentence(token, i, tokens)) {
        final text = current.map((t) => t.text).join();
        sentences.add(NemoAlignedSentence(text: text, tokens: current));
        current = <NemoAlignedToken>[];
      }
    }

    if (current.isNotEmpty) {
      final text = current.map((t) => t.text).join();
      sentences.add(NemoAlignedSentence(text: text, tokens: current));
    }

    return sentences;
  }

  /// Joins sentence texts and finalizes a [NemoAlignedResult] (port of
  /// `sentencesToResult`).
  static NemoAlignedResult sentencesToResult(
      List<NemoAlignedSentence> sentences) {
    return NemoAlignedResult(
      text: sentences.map((s) => s.text).join(),
      sentences: sentences,
    );
  }

  /// Merges two overlapping chunk token sequences along their longest contiguous
  /// matching run (port of `mergeLongestContiguous`). Throws
  /// [NemoAlignmentError.noStrongOverlap] when the match is too weak.
  static List<NemoAlignedToken> mergeLongestContiguous(
    List<NemoAlignedToken> a,
    List<NemoAlignedToken> b, {
    required double overlapDuration,
  }) {
    if (a.isEmpty) return b;
    if (b.isEmpty) return a;

    final aEnd = a[a.length - 1].end;
    final bStart = b[0].start;
    if (aEnd <= bStart) return <NemoAlignedToken>[...a, ...b];

    final overlapA = a.where((t) => t.end > bStart - overlapDuration).toList();
    final overlapB = b.where((t) => t.start < aEnd + overlapDuration).toList();
    final enoughPairs = overlapA.length ~/ 2;

    if (overlapA.length < 2 || overlapB.length < 2) {
      final cutoff = (aEnd + bStart) / 2;
      return <NemoAlignedToken>[
        ...a.where((t) => t.end <= cutoff),
        ...b.where((t) => t.start >= cutoff),
      ];
    }

    var best = <(int, int)>[];
    for (var i = 0; i < overlapA.length; i++) {
      for (var j = 0; j < overlapB.length; j++) {
        if (!_matches(overlapA[i], overlapB[j],
            overlapDuration: overlapDuration / 2)) {
          continue;
        }
        final chain = <(int, int)>[];
        var k = i;
        var l = j;
        while (k < overlapA.length &&
            l < overlapB.length &&
            _matches(overlapA[k], overlapB[l],
                overlapDuration: overlapDuration / 2)) {
          chain.add((k, l));
          k += 1;
          l += 1;
        }
        if (chain.length > best.length) {
          best = chain;
        }
      }
    }

    if (best.length < enoughPairs) {
      throw NemoAlignmentError.noStrongOverlap;
    }

    final aStart = a.length - overlapA.length;
    final indicesA = best.map((p) => aStart + p.$1).toList();
    final indicesB = best.map((p) => p.$2).toList();

    return _stitch(a, b, best.length, indicesA, indicesB);
  }

  /// Merges two overlapping chunk token sequences along their longest common
  /// subsequence (port of `mergeLongestCommonSubsequence`).
  static List<NemoAlignedToken> mergeLongestCommonSubsequence(
    List<NemoAlignedToken> a,
    List<NemoAlignedToken> b, {
    required double overlapDuration,
  }) {
    if (a.isEmpty) return b;
    if (b.isEmpty) return a;

    final aEnd = a[a.length - 1].end;
    final bStart = b[0].start;
    if (aEnd <= bStart) return <NemoAlignedToken>[...a, ...b];

    final overlapA = a.where((t) => t.end > bStart - overlapDuration).toList();
    final overlapB = b.where((t) => t.start < aEnd + overlapDuration).toList();

    List<NemoAlignedToken> cutoffMerge() {
      final cutoff = (aEnd + bStart) / 2;
      return <NemoAlignedToken>[
        ...a.where((t) => t.end <= cutoff),
        ...b.where((t) => t.start >= cutoff),
      ];
    }

    if (overlapA.length < 2 || overlapB.length < 2) {
      return cutoffMerge();
    }

    final rows = overlapA.length + 1;
    final cols = overlapB.length + 1;
    final dp = List<List<int>>.generate(
        rows, (_) => List<int>.filled(cols, 0), growable: false);

    for (var i = 1; i < rows; i++) {
      for (var j = 1; j < cols; j++) {
        if (_matches(overlapA[i - 1], overlapB[j - 1],
            overlapDuration: overlapDuration / 2)) {
          dp[i][j] = dp[i - 1][j - 1] + 1;
        } else {
          dp[i][j] = dp[i - 1][j] > dp[i][j - 1] ? dp[i - 1][j] : dp[i][j - 1];
        }
      }
    }

    final pairs = <(int, int)>[];
    var i = overlapA.length;
    var j = overlapB.length;
    while (i > 0 && j > 0) {
      if (_matches(overlapA[i - 1], overlapB[j - 1],
          overlapDuration: overlapDuration / 2)) {
        pairs.add((i - 1, j - 1));
        i -= 1;
        j -= 1;
      } else if (dp[i - 1][j] > dp[i][j - 1]) {
        i -= 1;
      } else {
        j -= 1;
      }
    }
    final orderedPairs = pairs.reversed.toList();

    if (orderedPairs.isEmpty) {
      return cutoffMerge();
    }

    final aStart = a.length - overlapA.length;
    final indicesA = orderedPairs.map((p) => aStart + p.$1).toList();
    final indicesB = orderedPairs.map((p) => p.$2).toList();

    return _stitch(a, b, orderedPairs.length, indicesA, indicesB);
  }

  /// Shared tail of the two merge helpers: emit `a`'s prefix, then interleave the
  /// matched anchors filling each gap with whichever side has more tokens, then
  /// append `b`'s tail (mirrors the identical Swift stitching block).
  static List<NemoAlignedToken> _stitch(
    List<NemoAlignedToken> a,
    List<NemoAlignedToken> b,
    int count,
    List<int> indicesA,
    List<int> indicesB,
  ) {
    final merged = <NemoAlignedToken>[];
    merged.addAll(a.sublist(0, indicesA[0]));

    for (var idx = 0; idx < count; idx++) {
      final ia = indicesA[idx];
      final ib = indicesB[idx];
      merged.add(a[ia]);

      if (idx < count - 1) {
        final nextA = indicesA[idx + 1];
        final nextB = indicesB[idx + 1];
        final gapA = a.sublist(ia + 1, nextA);
        final gapB = b.sublist(ib + 1, nextB);
        merged.addAll(gapB.length > gapA.length ? gapB : gapA);
      }
    }

    merged.addAll(b.sublist(indicesB[indicesB.length - 1] + 1));
    return merged;
  }

  static bool _shouldCloseSentence(
    NemoAlignedToken token,
    int index,
    List<NemoAlignedToken> allTokens,
  ) {
    final text = token.text;
    if (text.contains('!') ||
        text.contains('?') ||
        text.contains('。') ||
        text.contains('？') ||
        text.contains('！')) {
      return true;
    }
    if (text.contains('.')) {
      if (index == allTokens.length - 1) return true;
      return allTokens[index + 1].text.contains(' ');
    }
    return false;
  }

  static bool _matches(
    NemoAlignedToken lhs,
    NemoAlignedToken rhs, {
    required double overlapDuration,
  }) {
    return lhs.id == rhs.id && (lhs.start - rhs.start).abs() < overlapDuration;
  }
}
