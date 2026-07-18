/// Text comparison helpers for transcript parity checks.
///
/// Two small, self-contained utilities used by the L4 end-to-end parity suite:
///   * [normalizeTranscript] — a documented normalizer for exact-match
///     comparison (trim, collapse whitespace, lowercase, strip terminal
///     punctuation).
///   * [wordErrorRate] — a word-level Levenshtein error rate.
library;

/// Normalizes a transcript for exact-match comparison.
///
/// The steps, in order: trim surrounding whitespace, lowercase, collapse every
/// run of internal whitespace to a single space, then strip terminal (trailing)
/// sentence punctuation (`. , ! ? ; :`). Interior punctuation is preserved, so
/// `"It's a test."` becomes `"it's a test"`.
String normalizeTranscript(String s) {
  var t = s.trim().toLowerCase();
  t = t.replaceAll(RegExp(r'\s+'), ' ');
  t = t.replaceAll(RegExp(r'[.,!?;:]+$'), '');
  return t.trim();
}

/// Word-level error rate between a [reference] and a [hypothesis].
///
/// Both sides are tokenized on whitespace after lowercasing and stripping
/// punctuation from each token's edges, then compared with a Levenshtein edit
/// distance (insertions + deletions + substitutions) over the word sequences.
/// The rate is `editDistance / referenceWordCount`.
///
/// Edge cases: two empty inputs score `0`. An empty reference with a non-empty
/// hypothesis scores the hypothesis word count (every word is an insertion),
/// which is `> 0` — callers treat any non-zero as a failure there.
double wordErrorRate(String reference, String hypothesis) {
  final ref = _words(reference);
  final hyp = _words(hypothesis);
  if (ref.isEmpty) return hyp.isEmpty ? 0.0 : hyp.length.toDouble();
  return _levenshtein(ref, hyp) / ref.length;
}

/// Splits [s] into normalized words: lowercased, edge-punctuation stripped,
/// empties dropped.
List<String> _words(String s) {
  final out = <String>[];
  for (final raw in s.toLowerCase().split(RegExp(r'\s+'))) {
    final w = raw.replaceAll(RegExp(r'''^[^\w']+|[^\w']+$'''), '');
    if (w.isNotEmpty) out.add(w);
  }
  return out;
}

/// Levenshtein edit distance between two token sequences (unit cost for
/// insert / delete / substitute), computed with a rolling two-row table.
int _levenshtein(List<String> a, List<String> b) {
  final n = a.length;
  final m = b.length;
  if (n == 0) return m;
  if (m == 0) return n;

  var prev = List<int>.generate(m + 1, (int j) => j);
  var curr = List<int>.filled(m + 1, 0);

  for (var i = 1; i <= n; i++) {
    curr[0] = i;
    for (var j = 1; j <= m; j++) {
      final cost = a[i - 1] == b[j - 1] ? 0 : 1;
      final del = prev[j] + 1;
      final ins = curr[j - 1] + 1;
      final sub = prev[j - 1] + cost;
      curr[j] = del < ins ? (del < sub ? del : sub) : (ins < sub ? ins : sub);
    }
    final tmp = prev;
    prev = curr;
    curr = tmp;
  }
  return prev[m];
}
