import 'dart:convert';
import 'dart:io';

import 'package:mlx_audio/src/tts/pocket_tts/pocket_tts_text.dart';
import 'package:mlx_audio/src/tts/pocket_tts/pocket_tts_tokenizer.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

/// Fast text-path golden for the `generate()` preparation + chunking logic on a
/// preparation-transforming multi-sentence input, verified against the python
/// oracle (goldens/pocket_tts/prepare_split.json).
///
/// This is the fast-suite complement to the audio-level generate() coverage: the
/// scaled fixture model cannot host a real tokenizer (n_bins=100 vs the
/// 4000-vocab real tokenizer), so the fixture *audio* path is covered by the
/// weights-tagged real_generate parity and the e2e round-trip, while this golden
/// pins the deterministic text path — capitalization, terminal-period append,
/// and the multi-chunk split — with no checkpoint required.
void main() {
  test('prepareTextPrompt + splitIntoBestSentences match the oracle golden',
      () {
    final golden = (jsonDecode(File(_goldenPath()).readAsStringSync()) as Map)
        .cast<String, Object?>();
    final text = golden['text']! as String;

    final tok = PocketTtsTokenizer.fromJsonString(
        File(fixturePath('pocket_tokenizer/tokenizer.json')).readAsStringSync());

    // 1. prepare_text_prompt: capitalize + append '.' + frames-after-eos guess.
    final (prepared, guess) = prepareTextPrompt(text);
    expect(prepared, golden['prepared']! as String,
        reason: 'prepared text diverges from the oracle');
    expect(guess, (golden['frames_after_eos_guess']! as num).toInt());
    expect(wordCount(prepared), (golden['num_words']! as num).toInt());

    // 2. split_into_best_sentences: the multi-chunk split.
    final chunks = splitIntoBestSentences(tok, text);
    final expectedChunks =
        (golden['chunks']! as List).cast<String>();
    expect(chunks.length, (golden['num_chunks']! as num).toInt());
    expect(chunks.length, greaterThan(1),
        reason: 'the golden text must exercise the multi-chunk path');
    expect(chunks, expectedChunks,
        reason: 'sentence chunking diverges from the oracle');
  });
}

String _goldenPath() {
  for (final rel in <String>[
    'test/goldens/pocket_tts/prepare_split.json',
    'packages/mlx_audio/test/goldens/pocket_tts/prepare_split.json',
  ]) {
    if (File(rel).existsSync()) return rel;
  }
  throw StateError('prepare_split.json golden not found');
}
