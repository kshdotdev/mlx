/// L4 Smart Turn v3.2 parity vs the ectos Swift oracle.
///
/// The goldens under `test/goldens/smart_turn/parity/<fixture>/` were produced
/// by the SWIFT harness this port mirrors:
/// ```
/// cd ~/Projects/swift/ectos
/// swift run EctosTests turn-replay parity \
///   packages/mlx_audio/test/fixtures/turn/<fixture>.wav \
///   --out /tmp/smart-turn-swift --count 8
/// ```
/// Each directory holds that run's `swift_probs.json` verbatim plus a
/// `windows.sha256` digest listing of the raw `win_NN.f32` windows it wrote.
///
/// This suite reproduces the run end to end — load the WAV, cut the SAME
/// windows ([turnReplayWindows], the port of the Swift's `extractWindows`),
/// score each with the real pinned weights — and asserts:
///
///   1. INPUT parity: the re-derived window bytes hash to the Swift's digests,
///      so the two ports are demonstrably classifying identical samples. (The
///      multi-megabyte `.f32` payloads are therefore not committed; the WAV and
///      the digests are.)
///   2. OUTPUT parity: `max |Δp| < 0.02` — the gate from ectos
///      `docs/question-detection.md` §10, the same one
///      `tools/smart-turn-parity.py` applies against the fp32 ONNX reference.
///   3. Sanity: probabilities are in `[0, 1]`, deterministic across repeat
///      calls, and digital silence does NOT read as a completed turn.
///
/// Tagged `weights` and skipped by default (downloads the pinned 32 MB
/// checkpoint). Opt in with `dart test -t weights --run-skipped`. Point
/// `SMART_TURN_MODEL_DIR` at an existing snapshot to skip the download.
@Tags(<String>['weights'])
library;

import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:crypto/crypto.dart' show sha256;
import 'package:mlx_audio/mlx_audio.dart';
// Harness plumbing shared with bin/turn_replay.dart — the point of the gate is
// that both sides cut windows with the SAME code.
import 'package:mlx_audio/src/turn/smart_turn_replay.dart';
import 'package:test/test.dart';

/// The ectos gate: max absolute probability delta across every window.
const double _maxProbabilityDelta = 0.02;

/// Fixtures with committed Swift goldens.
const List<String> _fixtures = <String>[
  'two_speakers_en',
  'two_speakers_de_with_silence',
];

String _goldensDir(String fixture) {
  for (final rel in <String>[
    'test/goldens/smart_turn/parity/$fixture',
    'packages/mlx_audio/test/goldens/smart_turn/parity/$fixture',
  ]) {
    if (Directory(rel).existsSync()) return rel;
  }
  throw StateError('Missing Swift parity goldens for "$fixture".');
}

String _fixtureWav(String fixture) {
  for (final rel in <String>[
    'test/fixtures/turn/$fixture.wav',
    'packages/mlx_audio/test/fixtures/turn/$fixture.wav',
  ]) {
    if (File(rel).existsSync()) return rel;
  }
  throw StateError('Missing WAV fixture "$fixture.wav".');
}

/// The Swift harness's committed probs file, parsed.
List<Map<String, Object?>> _swiftWindows(String fixture) {
  final decoded =
      jsonDecode(File('${_goldensDir(fixture)}/swift_probs.json').readAsStringSync())
          as Map;
  expect(decoded['revision'], kSmartTurnWeights.revision,
      reason: 'goldens were produced against a different pinned revision');
  return (decoded['windows']! as List)
      .map((Object? e) => (e! as Map).cast<String, Object?>())
      .toList(growable: false);
}

/// `win_NN.f32 -> sha256` from the committed `shasum -a 256` listing.
Map<String, String> _windowDigests(String fixture) {
  final lines = File('${_goldensDir(fixture)}/windows.sha256')
      .readAsLinesSync()
      .where((String l) => l.trim().isNotEmpty);
  return <String, String>{
    for (final line in lines)
      line.split(RegExp(r'\s+')).last: line.split(RegExp(r'\s+')).first,
  };
}

/// The little-endian float32 encoding the harnesses write, hashed.
String _rawWindowDigest(Float32List samples) =>
    sha256.convert(encodeRawWindow(samples)).toString();

Future<SmartTurnModel> _loadModel() {
  final override = Platform.environment['SMART_TURN_MODEL_DIR'];
  return SmartTurn.load(
    modelDirectory: override == null ? null : Directory(override),
  );
}

void main() {
  late SmartTurnModel model;

  setUpAll(() async {
    model = await _loadModel();
  });

  tearDownAll(() {
    model.close();
  });

  test('the loaded checkpoint carries the pinned config', () {
    expect(model.sampleRate, 16000);
    expect(model.maxAudioSeconds, 8);
    expect(model.threshold, 0.5);
    // 79 tensors, all bound (a strict update already proved none were missing).
    expect(model.parameters(), hasLength(79));
  });

  for (final fixture in _fixtures) {
    group(fixture, () {
      late List<TurnReplayWindow> windows;
      late List<Map<String, Object?>> swift;

      setUpAll(() async {
        final samples = await loadAudioMono16k(_fixtureWav(fixture));
        swift = _swiftWindows(fixture);
        windows = turnReplayWindows(samples, count: swift.length);
      });

      test('re-derives the Swift harness windows byte for byte', () {
        final digests = _windowDigests(fixture);
        expect(windows, hasLength(swift.length));
        for (var i = 0; i < windows.length; i++) {
          final name = swift[i]['file']! as String;
          expect(windows[i].samples.length, swift[i]['sampleCount'],
              reason: '$name sample count');
          expect(
            windows[i].offsetSeconds,
            closeTo((swift[i]['offsetSeconds']! as num).toDouble(), 1e-9),
            reason: '$name offset',
          );
          expect(_rawWindowDigest(windows[i].samples), digests[name],
              reason: '$name raw float32 bytes differ from the Swift oracle');
        }
      });

      test('scores every window within |Δp| < $_maxProbabilityDelta', () {
        var maxDelta = 0.0;
        final report = StringBuffer();
        for (var i = 0; i < windows.length; i++) {
          final expected = (swift[i]['probability']! as num).toDouble();
          final actual = model.predictEndpoint(windows[i].samples).probability;
          expect(actual, inInclusiveRange(0, 1));
          final delta = (actual - expected).abs();
          if (delta > maxDelta) maxDelta = delta;
          report.writeln('  ${swift[i]['file']}  swift=${expected.toStringAsFixed(4)}'
              '  dart=${actual.toStringAsFixed(4)}  |Δp|=${delta.toStringAsFixed(4)}');
        }
        // Log the headroom on green runs too, so drift toward the gate is
        // visible in CI history rather than only at the moment it breaks.
        stdout.writeln('smart-turn parity: max |Δp|='
            '${maxDelta.toStringAsFixed(4)} (gate $_maxProbabilityDelta)');
        expect(maxDelta, lessThan(_maxProbabilityDelta),
            reason: 'per-window deltas:\n$report');
      });

      test('is deterministic across repeated calls', () {
        final window = windows.last.samples;
        final first = model.predictEndpoint(window).probability;
        for (var i = 0; i < 3; i++) {
          expect(model.predictEndpoint(window).probability, first);
        }
      });
    });
  }

  test('digital silence does not read as a completed turn', () {
    final silence = Float32List(model.maxAudioSeconds * model.sampleRate);
    final output = model.predictEndpoint(silence);
    expect(output.probability, inInclusiveRange(0, 1));
    expect(output.probability, lessThan(model.threshold));
    expect(output.prediction, 0);
    expect(output.isComplete, isFalse);
  });

  test('the threshold override moves the decision, not the probability', () {
    final silence = Float32List(model.sampleRate);
    final base = model.predictEndpoint(silence);
    final forced = model.predictEndpoint(silence, threshold: -1);
    expect(forced.probability, base.probability);
    expect(base.prediction, 0);
    expect(forced.prediction, 1);
  });
}
