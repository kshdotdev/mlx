/// Whisper tokenizer — DECODE-ONLY byte-level BPE + special-token logic.
///
/// Dart port of `WhisperTokenizer.swift`. Whisper never ENCODES text in this
/// pipeline: prompt tokens are resolved special ids and detokenization is a pure
/// byte-level BPE decode. So there is no encoder, no merge table, and no
/// pre-tokenizer regex here — only:
///   * id → piece lookup (inverted `model.vocab` from `tokenizer.json`), the
///     GPT-2 `bytes_to_unicode` reverse table, and UTF-8 assembly ([decode]);
///   * the special-token resolution chains (sot / eot / noTimestamps / prevSot /
///     transcribe / translate / language map) and [buildPromptTokens].
///
/// The constructor takes a directory holding `tokenizer.json` (required) plus
/// optional `tokenizer_config.json` (for `added_tokens_decoder`) and
/// `generation_config.json`. Asset acquisition (download) is a loader concern,
/// not this class's.
library;

import 'dart:convert';
import 'dart:io';

import 'whisper_config.dart';

class WhisperTokenizer {
  WhisperTokenizer._({
    required Map<int, String> idToToken,
    required Map<int, int> byteDecoder,
    required this.isMultilingual,
    required this.startOfTranscriptId,
    required this.endOfTextId,
    required this.noTimestampsId,
    required this.prevSotId,
    required this.transcribeId,
    required this.translateId,
    required this.timestampBeginId,
    required this.languageToId,
    required this.specialTokenIds,
  })  : _idToToken = idToToken,
        _byteDecoder = byteDecoder;

  final Map<int, String> _idToToken;
  final Map<int, int> _byteDecoder;

  final bool isMultilingual;

  final int startOfTranscriptId;
  final int endOfTextId;
  final int noTimestampsId;
  final int? prevSotId;
  final int? transcribeId;
  final int? translateId;
  final int timestampBeginId;

  final Map<String, int> languageToId;
  final Set<int> specialTokenIds;

  /// Builds a tokenizer from a model [directory].
  ///
  /// Loads `tokenizer.json` (required) for the id→piece table, and — when
  /// present — `tokenizer_config.json` (`added_tokens_decoder`) and
  /// `generation_config.json`. An explicit [generationConfig] overrides the file
  /// on disk; [baseConfig] supplies the final fallbacks for the special ids.
  factory WhisperTokenizer.fromDirectory(
    String directory, {
    WhisperConfig baseConfig = const WhisperConfig(),
    WhisperGenerationConfig? generationConfig,
  }) {
    final tokenizerJson =
        (jsonDecode(File('$directory/tokenizer.json').readAsStringSync())
                as Map)
            .cast<String, Object?>();
    final model = (tokenizerJson['model']! as Map).cast<String, Object?>();
    final vocab = (model['vocab']! as Map).cast<String, Object?>();
    final idToToken = <int, String>{};
    vocab.forEach((token, id) {
      idToToken[(id! as num).toInt()] = token;
    });

    final added = _loadAddedTokensDecoder(directory);

    var gc = generationConfig;
    if (gc == null) {
      final gcFile = File('$directory/generation_config.json');
      if (gcFile.existsSync()) {
        gc = WhisperGenerationConfig.fromJsonString(gcFile.readAsStringSync());
      }
    }

    final startOfTranscriptId = gc?.decoderStartTokenId ??
        _tokenId(added, '<|startoftranscript|>') ??
        baseConfig.decoderStartTokenId;
    final endOfTextId = gc?.eosTokenId ??
        _tokenId(added, '<|endoftext|>') ??
        baseConfig.eosTokenId;
    final noTimestampsId = gc?.noTimestampsTokenId ??
        _tokenId(added, '<|notimestamps|>') ??
        (baseConfig.decoderStartTokenId +
            (baseConfig.vocabSize > 51864 ? 105 : 104));
    final prevSotId =
        gc?.prevSotTokenId ?? _tokenId(added, '<|startofprev|>');
    final transcribeId =
        gc?.taskToId?['transcribe'] ?? _tokenId(added, '<|transcribe|>');
    final translateId =
        gc?.taskToId?['translate'] ?? _tokenId(added, '<|translate|>');
    // Timestamp tokens span `<|0.00|>` … `<|30.00|>`, immediately following
    // `<|notimestamps|>`.
    final timestampBeginId = noTimestampsId + 1;

    final langMap = <String, int>{};
    final supplied = gc?.langToId;
    if (supplied != null) {
      supplied.forEach((key, id) {
        langMap[_normalizeLanguageKey(key)] = id;
      });
    }
    added.forEach((id, name) {
      final code = _extractLanguageCode(name);
      if (code != null) langMap[code] = id;
    });

    final isMultilingual = gc?.isMultilingual ?? langMap.isNotEmpty;

    final specialTokenIds = <int>{
      ...added.keys,
      startOfTranscriptId,
      endOfTextId,
      noTimestampsId,
      ?prevSotId,
      ?transcribeId,
      ?translateId,
      ...langMap.values,
    };

    return WhisperTokenizer._(
      idToToken: idToToken,
      byteDecoder: _byteToUnicodeReverse(),
      isMultilingual: isMultilingual,
      startOfTranscriptId: startOfTranscriptId,
      endOfTextId: endOfTextId,
      noTimestampsId: noTimestampsId,
      prevSotId: prevSotId,
      transcribeId: transcribeId,
      translateId: translateId,
      timestampBeginId: timestampBeginId,
      languageToId: langMap,
      specialTokenIds: specialTokenIds,
    );
  }

  /// Builds the decoder prefix for a transcription request. [language] may be an
  /// ISO code ("en") or a full name ("English"); pass null to let multilingual
  /// variants auto-detect. Always ends with `<|notimestamps|>`.
  List<int> buildPromptTokens(String? language, {String task = 'transcribe'}) {
    final tokens = <int>[startOfTranscriptId];
    if (isMultilingual) {
      final resolved = resolveLanguage(language);
      if (resolved != null) tokens.add(resolved);
      switch (task.toLowerCase()) {
        case 'translate':
          if (translateId != null) tokens.add(translateId!);
        default:
          if (transcribeId != null) tokens.add(transcribeId!);
      }
    }
    tokens.add(noTimestampsId);
    return tokens;
  }

  /// Resolves [language] (ISO code or full name) to its `<|xx|>` token id, or
  /// null when unknown / unset.
  int? resolveLanguage(String? language) {
    final raw = language?.trim();
    if (raw == null || raw.isEmpty) return null;
    final normalized = _normalizeLanguageKey(raw);
    final direct = languageToId[normalized];
    if (direct != null) return direct;
    final mapped = _fullNameToCode[normalized];
    if (mapped != null) {
      final id = languageToId[mapped];
      if (id != null) return id;
    }
    return null;
  }

  /// Decodes token ids to text, stripping every Whisper special / timestamp
  /// token (`0 <= id < timestampBeginId && !special`), then running the surviving
  /// ids through the byte-level BPE detokenizer.
  String decode(List<int> tokens) {
    final bytes = <int>[];
    for (final id in tokens) {
      if (id < 0 || id >= timestampBeginId || specialTokenIds.contains(id)) {
        continue;
      }
      final piece = _idToToken[id];
      if (piece == null) continue;
      for (final codePoint in piece.runes) {
        final b = _byteDecoder[codePoint];
        if (b != null) bytes.add(b);
      }
    }
    return utf8.decode(bytes, allowMalformed: true);
  }

  // --- Loading / resolution helpers -----------------------------------------

  static Map<int, String> _loadAddedTokensDecoder(String directory) {
    final file = File('$directory/tokenizer_config.json');
    if (!file.existsSync()) return <int, String>{};
    final json = (jsonDecode(file.readAsStringSync()) as Map)
        .cast<String, Object?>();
    final added = json['added_tokens_decoder'];
    if (added is! Map) return <int, String>{};
    final result = <int, String>{};
    added.cast<String, Object?>().forEach((idString, entry) {
      final id = int.tryParse(idString);
      if (id == null) return;
      if (entry is Map) {
        final content = entry['content'];
        if (content is String) result[id] = content;
      } else if (entry is String) {
        result[id] = entry;
      }
    });
    return result;
  }

  static int? _tokenId(Map<int, String> added, String name) {
    for (final entry in added.entries) {
      if (entry.value == name) return entry.key;
    }
    return null;
  }

  static final RegExp _langCode = RegExp(r'^[a-z]{1,3}$');

  static String? _extractLanguageCode(String token) {
    if (!token.startsWith('<|') || !token.endsWith('|>')) return null;
    final body = token.substring(2, token.length - 2);
    if (body.isEmpty || body.length > 3) return null;
    return _langCode.hasMatch(body) ? body : null;
  }

  static String _normalizeLanguageKey(String key) {
    var k = key.toLowerCase();
    if (k.startsWith('<|') && k.endsWith('|>')) {
      k = k.substring(2, k.length - 2);
    }
    return k;
  }

  /// GPT-2 `bytes_to_unicode` reverse table: unicode code point → byte value.
  ///
  /// The forward map assigns every printable byte its own code point and every
  /// remaining byte a code point `256 + n` (in ascending byte order); this
  /// inverts it so [decode] can turn piece characters back into raw bytes.
  static Map<int, int> _byteToUnicodeReverse() {
    final bs = <int>[];
    for (var b = 0x21; b <= 0x7e; b++) {
      bs.add(b); // '!'..'~'
    }
    for (var b = 0xa1; b <= 0xac; b++) {
      bs.add(b); // '¡'..'¬'
    }
    for (var b = 0xae; b <= 0xff; b++) {
      bs.add(b); // '®'..'ÿ'
    }
    final cs = List<int>.of(bs);
    final inSet = bs.toSet();
    var n = 0;
    for (var b = 0; b < 256; b++) {
      if (!inSet.contains(b)) {
        bs.add(b);
        cs.add(256 + n);
        n++;
      }
    }
    final reverse = <int, int>{};
    for (var i = 0; i < bs.length; i++) {
      reverse[cs[i]] = bs[i];
    }
    return reverse;
  }

  static const Map<String, String> _fullNameToCode = <String, String>{
    'english': 'en', 'chinese': 'zh', 'mandarin': 'zh', 'cantonese': 'yue',
    'japanese': 'ja', 'korean': 'ko', 'french': 'fr', 'german': 'de',
    'spanish': 'es', 'italian': 'it', 'portuguese': 'pt', 'russian': 'ru',
    'polish': 'pl', 'turkish': 'tr', 'dutch': 'nl', 'arabic': 'ar',
    'hindi': 'hi', 'indonesian': 'id', 'vietnamese': 'vi', 'thai': 'th',
    'ukrainian': 'uk', 'swedish': 'sv', 'czech': 'cs', 'romanian': 'ro',
    'hungarian': 'hu', 'danish': 'da', 'finnish': 'fi', 'norwegian': 'no',
    'hebrew': 'he', 'greek': 'el', 'tagalog': 'tl', 'filipino': 'tl',
    'malay': 'ms', 'tamil': 'ta', 'telugu': 'te', 'bengali': 'bn',
    'urdu': 'ur',
  };
}
