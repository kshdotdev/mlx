/// PocketTTS text tokenizer — the HF `tokenizer.json` **unigram** path.
///
/// Dart port of `MLXAudioCore/SentencePieceTokenizer.swift` (the
/// `tokenizer.json` / unigram branch only), which itself mirrors the
/// SentencePiece / HuggingFace `tokenizers` Unigram model: metaspace
/// pre-tokenization (`" " → "▁"`, prepend `"▁"`), a Viterbi best-path
/// segmentation over a vocabulary trie, and `<0xXX>` byte fallback for
/// out-of-vocabulary characters. Decode inverts this (byte-runs re-assembled to
/// UTF-8, `"▁" → " "`, trimmed).
///
/// Unlike Swift's `Character` (grapheme-cluster) iteration, this port works over
/// Unicode **code points** (`String.runes`) so it matches the Rust `char`-based
/// `tokenizers` Unigram (the golden authority) exactly. The BPE branch of the
/// Swift file is intentionally omitted: PocketTTS ships a unigram model.
library;

import 'dart:convert';
import 'dart:typed_data';

/// A single vocabulary entry: the piece text and its log-probability score.
class _Piece {
  const _Piece(this.token, this.score);
  final String token;
  final double score;
}

/// A trie node keyed by Unicode code point.
class _TrieNode {
  final Map<int, _TrieNode> children = <int, _TrieNode>{};
  bool isEnd = false;
}

class _Trie {
  final _TrieNode _root = _TrieNode();

  void insert(List<int> codePoints) {
    var node = _root;
    for (final cp in codePoints) {
      node = node.children.putIfAbsent(cp, _TrieNode.new);
    }
    node.isEnd = true;
  }

  /// Every vocab token that is a prefix of [cps] starting at [start], returned
  /// as its code-point length (ascending). Mirrors `commonPrefixSearchIterator`.
  List<int> commonPrefixLengths(List<int> cps, int start) {
    final out = <int>[];
    var node = _root;
    for (var i = start; i < cps.length; i++) {
      final next = node.children[cps[i]];
      if (next == null) break;
      node = next;
      if (node.isEnd) out.add(i - start + 1);
    }
    return out;
  }
}

/// A lattice node in the Viterbi segmentation.
class _Node {
  _Node(this.tokenId, this.startOffset, this.length, this.score);
  final int tokenId;
  final int startOffset;
  final int length;
  final double score;
  _Node? prev;
  double backtraceScore = 0;

  _Node clone() => _Node(tokenId, startOffset, length, score)
    ..prev = prev
    ..backtraceScore = backtraceScore;
}

/// SentencePiece-style **unigram** tokenizer loaded from a `tokenizer.json`.
class PocketTtsTokenizer {
  PocketTtsTokenizer._(this._vocab, this.unknownTokenId)
      : _unknownTokenScore =
            _vocab.fold<double>(double.infinity, (m, p) => p.score < m ? p.score : m) - 10 {
    for (var i = 0; i < _vocab.length; i++) {
      final tok = _vocab[i].token;
      _tokenToId[tok] = i;
      _trie.insert(tok.runes.toList());
      // Byte-fallback map: `<0xXX>` pieces → id.
      final b = _byteOf(tok);
      if (b != null) _byteMap[b] = i;
    }
  }

  /// Parses a HuggingFace `tokenizer.json` (unigram `model.vocab` = `[token,
  /// score]` pairs, `model.unk_id`).
  factory PocketTtsTokenizer.fromJson(Map<String, Object?> json) {
    final model = json['model'];
    if (model is! Map) {
      throw const FormatException('tokenizer.json: missing "model" object');
    }
    final unkId = model['unk_id'];
    if (unkId is! int) {
      throw const FormatException('tokenizer.json: missing "model.unk_id"');
    }
    final vocabList = model['vocab'];
    if (vocabList is! List) {
      throw const FormatException('tokenizer.json: missing "model.vocab"');
    }
    final pieces = <_Piece>[];
    for (final entry in vocabList) {
      if (entry is! List || entry.length != 2 || entry[0] is! String) {
        throw const FormatException('tokenizer.json: malformed model.vocab entry');
      }
      pieces.add(_Piece(entry[0] as String, (entry[1] as num).toDouble()));
    }
    return PocketTtsTokenizer._(pieces, unkId);
  }

  /// Parses raw `tokenizer.json` bytes/text.
  factory PocketTtsTokenizer.fromJsonString(String text) =>
      PocketTtsTokenizer.fromJson((jsonDecode(text) as Map).cast<String, Object?>());

  final List<_Piece> _vocab;
  final int unknownTokenId;
  final double _unknownTokenScore;
  final Map<String, int> _tokenToId = <String, int>{};
  final Map<int, int> _byteMap = <int, int>{};
  final _Trie _trie = _Trie();

  /// Vocabulary size (== `model.vocab.length`).
  int get vocabSize => _vocab.length;

  /// Token id for [token], or null.
  int? tokenId(String token) => _tokenToId[token];

  /// Token string for [id], or null.
  String? tokenFor(int id) => (id >= 0 && id < _vocab.length) ? _vocab[id].token : null;

  /// Encodes [text] into token ids (metaspace + Viterbi + `<0xXX>` byte
  /// fallback). Port of Swift `encodeWithByteFallback` (unigram branch).
  List<int> encode(String text) {
    final pre = _applyMetaspace(text);
    final cps = pre.runes.toList(growable: false);
    final n = cps.length;

    // Lattice: beginNodes[i] = nodes starting at code-point offset i.
    final beginNodes = List<List<_Node>>.generate(n + 1, (_) => <_Node>[]);
    final endNodes = List<List<_Node>>.generate(n + 1, (_) => <_Node>[]);

    final bos = _Node(unknownTokenId, 0, 0, 0);
    final eos = _Node(unknownTokenId, n, 0, 0);
    beginNodes[n].add(eos);
    endNodes[0].add(bos);

    void insert(int start, int len, double score, int tokenId) {
      final node = _Node(tokenId, start, len, score);
      beginNodes[start].add(node);
      endNodes[start + len].add(node);
    }

    var beginPos = 0;
    while (beginPos < n) {
      const mblen = 1;
      var hasSingleNode = false;
      for (final len in _trie.commonPrefixLengths(cps, beginPos)) {
        final token = String.fromCharCodes(cps.getRange(beginPos, beginPos + len));
        final tokenId = _tokenToId[token];
        if (tokenId == null) continue;
        insert(beginPos, len, _vocab[tokenId].score, tokenId);
        if (!hasSingleNode && len == mblen) hasSingleNode = true;
      }
      if (!hasSingleNode) {
        insert(beginPos, mblen, _unknownTokenScore, unknownTokenId);
      }
      beginPos += mblen;
    }

    final path = _viterbi(beginNodes, endNodes, n);
    final ids = <int>[];
    for (final node in path) {
      if (node.tokenId == unknownTokenId) {
        // Byte fallback: emit UTF-8 bytes of the unknown piece.
        final piece = String.fromCharCodes(
            cps.getRange(node.startOffset, node.startOffset + node.length));
        for (final byte in utf8.encode(piece)) {
          ids.add(_byteMap[byte] ?? unknownTokenId);
        }
      } else {
        ids.add(node.tokenId);
      }
    }
    return ids;
  }

  /// Viterbi best path over the lattice (port of Swift `TokenLattice.viterbi`).
  List<_Node> _viterbi(
      List<List<_Node>> beginNodes, List<List<_Node>> endNodes, int count) {
    for (var offset = 0; offset <= count; offset++) {
      if (beginNodes[offset].isEmpty) return <_Node>[];
      for (final rnode in beginNodes[offset]) {
        rnode.prev = null;
        var bestScore = 0.0;
        _Node? bestNode;
        for (final lnode in endNodes[offset]) {
          final score = lnode.backtraceScore + rnode.score;
          if (bestNode == null || score > bestScore) {
            bestNode = lnode.clone();
            bestScore = score;
          }
        }
        if (bestNode != null) {
          rnode.prev = bestNode;
          rnode.backtraceScore = bestScore;
        }
      }
    }

    final root = beginNodes[count][0];
    final prev = root.prev;
    if (prev == null) return <_Node>[];

    final result = <_Node>[];
    var node = prev;
    while (node.prev != null) {
      result.add(node.clone());
      node = node.prev!;
    }
    return result.reversed.toList();
  }

  /// Decodes token [ids] to text. Port of Swift `decode`: reassemble `<0xXX>`
  /// byte-runs to UTF-8, join, `"▁" → " "`, trim. (JSON-loaded pieces carry no
  /// control/unused type, so those Swift skips never fire here.)
  String decode(List<int> ids) {
    final bytes = <int>[];
    final pieces = <String>[];
    void flush() {
      if (bytes.isEmpty) return;
      pieces.add(utf8.decode(bytes, allowMalformed: true));
      bytes.clear();
    }

    for (final id in ids) {
      if (id < 0 || id >= _vocab.length) continue;
      final tok = _vocab[id].token;
      final b = _byteOf(tok);
      if (b != null) {
        bytes.add(b);
        continue;
      }
      flush();
      pieces.add(tok);
    }
    flush();
    final joined = pieces.join();
    final restored = joined.replaceAll('▁', ' ');
    return restored.trim();
  }

  static String _applyMetaspace(String text) => '▁${text.replaceAll(' ', '▁')}';

  /// The byte value of a `<0xXX>` piece, or null when [tok] is not one.
  static int? _byteOf(String tok) {
    if (tok.length != 6 || !tok.startsWith('<0x') || !tok.endsWith('>')) return null;
    return int.tryParse(tok.substring(3, 5), radix: 16);
  }
}

/// The token ids of [text] as an int32 list (convenience for callers that build
/// an `[1, T]` MLX array).
Int32List tokenizeToInt32(PocketTtsTokenizer tok, String text) =>
    Int32List.fromList(tok.encode(text));
