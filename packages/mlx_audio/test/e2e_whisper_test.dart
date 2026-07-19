/// L4 end-to-end Whisper transcript parity vs the Swift reference CLI.
///
/// For each fixture wav, the Dart pipeline (`STT.loadModel` → `WhisperModel`
/// dispatch → `generate` on the mono-16 kHz audio, with the file's explicit
/// language) is compared against the committed oracle JSON produced by
/// `mlx-audio-swift-stt --model openai/whisper-tiny --format json --language …`
/// (see tools/oracle_swift/dump_whisper_transcripts.sh).
///
/// Whisper-tiny is multilingual but neither this port nor the Swift auto-detects
/// the language, so every file is transcribed with the SAME explicit
/// `--language` the oracle used (en for the English fixtures, fr for the French
/// one). Transcript quality is lower than Parakeet — that is fine; parity with
/// the Swift's output is the gate.
///
/// Buckets (identical to the Parakeet e2e, since they are a property of the
/// wavs' native sample rates):
///   * 16 kHz-native (false-turn, multi_speaker): normalized text EXACT match,
///     and segment start/end within one encoder frame of the oracle.
///   * Resampled English (intention, conversational_a, noisy_audio,
///     noisy_audio_target): word error rate ≤ 0.02 vs the oracle.
///   * conversational_fr (resampled French): a documented bound (see below).
///
/// A 45 s "tiled false-turn" wav (committed under the whisper goldens dir)
/// exercises the >30 s multi-chunk path on BOTH sides: ≥ 2 segments AND a
/// normalized exact match vs its oracle.
///
/// Tagged `e2e` and skipped by default (loads the real openai/whisper-tiny
/// checkpoint and runs the full decode). Opt in with
/// `dart test -t e2e --run-skipped`.
@Tags(<String>['e2e'])
library;

import 'dart:convert';
import 'dart:io';

import 'package:mlx_audio/mlx_audio.dart';
import 'package:test/test.dart';

/// One encoder frame ≈ 0.02 s for Whisper (hop 160 / 16000), but segment
/// boundaries are chunk-aligned; allow a small tolerance for float rounding.
const double _segmentToleranceSeconds = 0.08;

/// Word-error-rate ceiling for in-distribution (English) resampled fixtures.
const double _werCeiling = 0.02;

/// 16 kHz-native fixtures: expected to match the oracle text exactly.
const Set<String> _exactFixtures = <String>{'false-turn', 'multi_speaker'};

/// Resampled English fixtures: compared by WER against the ≤ 0.02 ceiling.
const Set<String> _werFixtures = <String>{
  'intention',
  'conversational_a',
  'noisy_audio',
  'noisy_audio_target',
};

/// `conversational_fr` is French. Unlike the English-only Parakeet, multilingual
/// whisper-tiny transcribes it as real French when given `--language fr`, so it
/// is in-distribution. It is nonetheless RESAMPLED (24 kHz → 16 kHz), so — like
/// the resampled English files — a sub-perceptual resampler difference between
/// the Swift and Dart front-ends can tip an argmax. Held to the same ≤ 0.02 WER
/// ceiling as the other resampled files (exactness preferred; widened only with
/// evidence and rationale).
const String _frenchFixture = 'conversational_fr';
const double _werCeilingFrench = 0.02;

/// The 45 s tiled false-turn case (committed wav + oracle).
const String _tiledFixture = 'false-turn-45s';

/// Explicit language per fixture (must match the oracle's `--language`).
String _langFor(String name) => name == _frenchFixture ? 'fr' : 'en';

String _resolve(String relFromPackage) {
  for (final base in <String>['', 'packages/mlx_audio/']) {
    final p = '$base$relFromPackage';
    if (File(p).existsSync() || Directory(p).existsSync()) return p;
  }
  return relFromPackage;
}

String _mediaWav(String name) =>
    _resolve('../../references/mlx-audio-swift/Tests/media/$name.wav');

String _oracleJson(String name) =>
    _resolve('test/goldens/e2e/whisper/$name.json');

String _tiledWav() => _resolve('test/goldens/e2e/whisper/$_tiledFixture.wav');

String _checkpointDir() => _resolve('.cache/models/whisper-tiny');

Map<String, Object?> _readOracle(String name) {
  final file = File(_oracleJson(name));
  if (!file.existsSync()) {
    throw StateError(
      'Missing oracle golden for "$name" at ${file.path}. Generate the goldens '
      'first: tools/oracle_swift/dump_whisper_transcripts.sh',
    );
  }
  return (jsonDecode(file.readAsStringSync()) as Map).cast<String, Object?>();
}

String _firstDivergence(String a, String b) {
  final wa = normalizeTranscript(a).split(' ');
  final wb = normalizeTranscript(b).split(' ');
  final n = wa.length < wb.length ? wa.length : wb.length;
  for (var i = 0; i < n; i++) {
    if (wa[i] != wb[i]) {
      return 'word #$i: oracle="${wa[i]}" dart="${wb[i]}"';
    }
  }
  if (wa.length != wb.length) {
    return 'length differs: oracle=${wa.length} dart=${wb.length} words';
  }
  return 'no word-level divergence';
}

void main() {
  late WhisperModel model;

  setUpAll(() async {
    final ckpt = _checkpointDir();
    // Uses the repo-local checkpoint if present; otherwise STT.loadModel falls
    // back to an hf_hub download of openai/whisper-tiny.
    final loaded = Directory(ckpt).existsSync()
        ? await STT.loadModel(ckpt)
        : await STT.loadModel('openai/whisper-tiny');
    model = loaded as WhisperModel;
  });

  for (final name in <String>[
    ..._exactFixtures,
    ..._werFixtures,
    _frenchFixture,
  ]) {
    test(name, () async {
      final oracle = _readOracle(name);
      final oracleText = oracle['text'] as String? ?? '';
      final lang = _langFor(name);

      final wavPath = _mediaWav(name);
      expect(File(wavPath).existsSync(), isTrue,
          reason: 'missing fixture wav: $wavPath');

      final audio = await loadAudioMono16k(wavPath);
      final watch = Stopwatch()..start();
      // Use the model's defaults (maxTokens = maxTargetPositions - 16 = 432 for
      // whisper-tiny) with only the language overridden, matching the cap the
      // Swift oracle/CLI decoded under — not the raw 8192-token STT default.
      final output = model.generate(
        audio,
        params: model.defaultGenerationParameters.copyWith(language: lang),
      );
      watch.stop();

      final dartText = output.text;
      final wer = wordErrorRate(oracleText, dartText);
      final audioSeconds = audio.length / model.sampleRate;

      // ignore: avoid_print
      print('[$name lang=$lang] wer=${wer.toStringAsFixed(4)} '
          'gen=${watch.elapsedMilliseconds}ms '
          'audio=${audioSeconds.toStringAsFixed(2)}s '
          'segs=${output.segments?.length}/${(oracle['segments'] as List?)?.length}\n'
          '  oracle: $oracleText\n'
          '  dart  : $dartText');

      if (_exactFixtures.contains(name)) {
        final normOracle = normalizeTranscript(oracleText);
        final normDart = normalizeTranscript(dartText);
        expect(normDart, normOracle,
            reason: '16 kHz-native fixture "$name" must match exactly. '
                'WER=${wer.toStringAsFixed(4)}, '
                '${_firstDivergence(oracleText, dartText)}');

        final oracleSegs =
            (oracle['segments'] as List).cast<Map<String, dynamic>>();
        final dartSegs = output.segments ?? const <TranscriptionSegment>[];
        expect(dartSegs.length, oracleSegs.length,
            reason: 'segment count mismatch for "$name"');
        for (var i = 0; i < dartSegs.length; i++) {
          final os = oracleSegs[i];
          final oStart = (os['start'] as num).toDouble();
          final oEnd = (os['end'] as num).toDouble();
          expect((dartSegs[i].start - oStart).abs(),
              lessThanOrEqualTo(_segmentToleranceSeconds),
              reason: 'segment $i start drift for "$name": '
                  'dart=${dartSegs[i].start} oracle=$oStart');
          expect((dartSegs[i].end - oEnd).abs(),
              lessThanOrEqualTo(_segmentToleranceSeconds),
              reason: 'segment $i end drift for "$name": '
                  'dart=${dartSegs[i].end} oracle=$oEnd');
        }
      } else if (name == _frenchFixture) {
        expect(wer, lessThanOrEqualTo(_werCeilingFrench),
            reason: 'French fixture "$name" WER=${wer.toStringAsFixed(4)} '
                'exceeds $_werCeilingFrench. '
                '${_firstDivergence(oracleText, dartText)}');
      } else {
        expect(wer, lessThanOrEqualTo(_werCeiling),
            reason: 'resampled fixture "$name" WER=${wer.toStringAsFixed(4)} '
                'exceeds $_werCeiling. '
                '${_firstDivergence(oracleText, dartText)}');
      }
    }, timeout: const Timeout(Duration(minutes: 10)));
  }

  test('$_tiledFixture (>30 s tiled, multi-chunk)', () async {
    final oracle = _readOracle(_tiledFixture);
    final oracleText = oracle['text'] as String? ?? '';

    final wavPath = _tiledWav();
    expect(File(wavPath).existsSync(), isTrue,
        reason: 'missing committed tiled wav: $wavPath '
            '(regenerate: tools/oracle_swift/dump_whisper_transcripts.sh)');

    final audio = await loadAudioMono16k(wavPath);
    final watch = Stopwatch()..start();
    final output = model.generate(
      audio,
      params: model.defaultGenerationParameters.copyWith(language: 'en'),
    );
    watch.stop();

    final dartText = output.text;
    final audioSeconds = audio.length / model.sampleRate;
    final dartSegs = output.segments ?? const <TranscriptionSegment>[];
    final oracleSegs = (oracle['segments'] as List).cast<Map<String, dynamic>>();

    // ignore: avoid_print
    print('[$_tiledFixture] gen=${watch.elapsedMilliseconds}ms '
        'audio=${audioSeconds.toStringAsFixed(2)}s '
        'segs=${dartSegs.length}/${oracleSegs.length}\n'
        '  oracle: $oracleText\n'
        '  dart  : $dartText');

    // The >30 s path must split into at least two chunks on both sides.
    expect(dartSegs.length, greaterThanOrEqualTo(2),
        reason: 'tiled 45 s audio should produce >= 2 segments, '
            'got ${dartSegs.length}');
    expect(oracleSegs.length, greaterThanOrEqualTo(2));

    expect(normalizeTranscript(dartText), normalizeTranscript(oracleText),
        reason: 'tiled multi-chunk transcript must match the oracle exactly. '
            '${_firstDivergence(oracleText, dartText)}');
  }, timeout: const Timeout(Duration(minutes: 10)));
}
