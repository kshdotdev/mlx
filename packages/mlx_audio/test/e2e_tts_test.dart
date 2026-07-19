/// L4 end-to-end round-trip: PocketTTS synthesis → our own Parakeet ASR.
///
/// The closing signal for the TTS feature — it dogfoods the whole library both
/// directions on the REAL checkpoints: seeded PocketTTS `generate` on
/// `.cache/models/pocket-tts` for three texts (a normal short phrase; a
/// two-sentence input that splits into multiple chunks; a <5-word input that
/// takes the 8-space-prefix path) × voice `alba` → float32 WAV → resample
/// 24 kHz→16 kHz → transcribe with our Parakeet-TDT → compare the normalized
/// transcript against the input text.
///
/// Round-trip WER: a TTS→ASR round-trip is NOT lossless (synthesis prosody +
/// ASR both add error), so bounds are set PER CASE from the once-observed value
/// with ≤2× headroom (not a blanket loose bound). The observed values and the
/// rationale are in [_cases] below.
///
/// Tagged `e2e`, skipped by default (loads two real checkpoints and runs a full
/// synth + decode). Opt in with `dart test -t e2e --run-skipped`.
@Tags(<String>['e2e'])
library;

import 'dart:io';
import 'dart:math' as math;

import 'package:mlx_audio/mlx_audio.dart';
import 'package:test/test.dart';

/// A round-trip case: input [text], its [seed], and the per-case bounds.
class _Case {
  const _Case(
    this.name,
    this.text, {
    required this.seed,
    required this.exactNormalized,
    required this.maxWer,
    required this.rationale,
  });

  final String name;
  final String text;
  final int seed;

  /// When true, assert the normalized transcript equals the normalized input
  /// exactly (achievable when the round-trip is lexically clean).
  final bool exactNormalized;

  /// The per-case word-error-rate ceiling. Always asserted; set from the single
  /// observed run with ≤2× headroom (never a blanket loose bound).
  final double maxWer;

  /// Why this bound (observed value + headroom).
  final String rationale;
}

/// The three round-trip texts, seeded for reproducibility. Bounds are from the
/// single observed run (2026-07-19, cached real checkpoints, seed 1234):
/// every case round-tripped **word-perfect** (WER 0.0000). Per the brief, an
/// exact-after-normalization assertion is used where achievable; otherwise a
/// WER ceiling from the observed value with ≤2× headroom (here observed = 0, so
/// the ceiling is 0.0 — word-level exact — not a loose blanket bound).
const List<_Case> _cases = <_Case>[
  _Case(
    'short_phrase',
    'The quick brown fox jumps over the lazy dog.',
    seed: 1234,
    // Observed: WER 0.0000, normalized transcript identical to the input.
    // Single-chunk normal path (9 words, 14 tokens).
    exactNormalized: true,
    maxWer: 0.0,
    rationale: 'observed WER 0.0000; clean pangram, exact normalized match.',
  ),
  _Case(
    'two_sentence_multichunk',
    'The old lighthouse stood alone on the rocky cliff high above the '
        'crashing waves of the cold northern sea. Every single evening the '
        'weary keeper slowly climbed the winding spiral staircase to light '
        'the bright lamp for the passing ships.',
    seed: 1234,
    // Observed: WER 0.0000, normalized transcript identical to the input.
    // 67 tokens → TWO chunks: exercises the per-chunk sliceFlowCache +
    // framesAfterEos-persist-across-chunks path.
    exactNormalized: true,
    maxWer: 0.0,
    rationale: 'observed WER 0.0000; 2-chunk split, exact normalized match.',
  ),
  _Case(
    'short_prefix_path',
    'Good morning everyone.',
    seed: 1234,
    // Observed: WER 0.0000, but the ASR renders an interior comma
    // ("Good morning, everyone.") so the normalized STRINGS differ by that
    // comma while every WORD matches. 3 words → the <5-word 8-space-prefix
    // path. Assert word-level exact (WER 0) rather than string-exact.
    exactNormalized: false,
    maxWer: 0.0,
    rationale: 'observed WER 0.0000; word-exact (ASR adds an interior comma '
        'that word-level normalization ignores). 8-space-prefix path.',
  ),
];

const String _voice = 'alba';

String _resolve(String relFromPackage) {
  // Checkpoints live either in the package's own .cache (parakeet) or at the
  // repo root (pocket-tts), and `dart test` may run from either cwd.
  for (final base in <String>['', '../../', 'packages/mlx_audio/']) {
    final p = '$base$relFromPackage';
    if (File(p).existsSync() || Directory(p).existsSync()) return p;
  }
  return relFromPackage;
}

String _pocketDir() => _resolve('.cache/models/pocket-tts');
String _parakeetDir() => _resolve('.cache/models/parakeet-tdt-0.6b-v2');

double _rms(List<double> x) {
  if (x.isEmpty) return 0.0;
  var acc = 0.0;
  for (final v in x) {
    acc += v * v;
  }
  return math.sqrt(acc / x.length);
}

void main() {
  late TtsModel tts;
  late SttModel asr;

  setUpAll(() async {
    final pocket = _pocketDir();
    final parakeet = _parakeetDir();
    if (!Directory(pocket).existsSync()) {
      throw StateError('Missing PocketTTS checkpoint at $pocket');
    }
    if (!Directory(parakeet).existsSync()) {
      throw StateError('Missing Parakeet checkpoint at $parakeet');
    }
    tts = await TTS.loadModel(pocket);
    asr = await STT.loadModel(parakeet);
  });

  for (final c in _cases) {
    test(c.name, () async {
      // 1. Synthesize (seeded), timing captured inside TtsOutput.
      final out = tts.generate(
        c.text,
        voice: _voice,
        params: TtsGenerateParameters(seed: c.seed),
      );
      expect(out.sampleRate, 24000);

      // 2. Waveform sanity: non-trivial duration + RMS (real speech, not
      //    silence/clipping).
      final rms = _rms(out.samples);
      final wordCount = c.text.split(RegExp(r'\s+')).where((s) => s.isNotEmpty).length;
      expect(out.audioDuration, greaterThan(0.3),
          reason: '${c.name}: produced too little audio '
              '(${out.audioDuration}s)');
      // Per-chunk gen caps at (words + 2) seconds of frames; total stays under
      // wordCount + generous slack.
      expect(out.audioDuration, lessThan(wordCount + 8.0),
          reason: '${c.name}: audio longer than the generation cap '
              '(${out.audioDuration}s for $wordCount words)');
      expect(rms, inInclusiveRange(0.02, 0.5),
          reason: '${c.name}: RMS $rms outside the speech band');

      // 3. Round-trip: resample 24k→16k and transcribe with our Parakeet.
      final audio16k = resample(out.samples, out.sampleRate, asr.sampleRate);
      final asrOut = asr.generate(audio16k);

      final wer = wordErrorRate(c.text, asrOut.text);
      final normIn = normalizeTranscript(c.text);
      final normOut = normalizeTranscript(asrOut.text);

      // ignore: avoid_print
      print('[${c.name}] wer=${wer.toStringAsFixed(4)} '
          'frames=${out.frameCount} dur=${out.audioDuration.toStringAsFixed(2)}s '
          'rms=${rms.toStringAsFixed(4)} genMs=${(out.generationTime * 1000).round()}\n'
          '  in : ${c.text}\n'
          '  out: ${asrOut.text}\n'
          '  norm-in : $normIn\n'
          '  norm-out: $normOut');

      // 4. Round-trip fidelity within the per-case bound. The WER ceiling is
      //    always asserted; where the round-trip is lexically clean, the
      //    stronger normalized-string equality is asserted too.
      expect(wer, lessThanOrEqualTo(c.maxWer),
          reason: '${c.name}: round-trip WER ${wer.toStringAsFixed(4)} '
              'exceeds ${c.maxWer}. ${c.rationale}');
      if (c.exactNormalized) {
        expect(normOut, normIn,
            reason: '${c.name}: expected exact normalized round-trip. '
                '${c.rationale}');
      }
    }, timeout: const Timeout(Duration(minutes: 10)));
  }
}
