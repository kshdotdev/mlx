/// `mlx_audio:turn_replay` — the Smart Turn v3.2 validation harness.
///
/// Dart port of ectos `Tests/EctosTests/TurnReplayHarness.swift`. Not a test
/// suite: a manual tool for the parity / latency checkpoint. The emitted JSON
/// schema is deliberately IDENTICAL to the Swift's
/// (`{revision, windows: [{file, offsetSeconds, sampleCount, probability,
/// latencyMs}]}`) and the raw windows use the same `win_NN.f32` little-endian
/// float32 layout, so one probs file can be diffed against the other and either
/// can be fed to the shared ONNX reference script.
///
/// Subcommands:
/// ```
/// dart run mlx_audio:turn_replay parity <wav> --out <dir> [--count N]
///     Extract N 8 s windows (default 20), write raw f32 PCM per window plus a
///     dart_probs.json with this port's probability for each. Compare against
///     the ONNX reference with tools/smart-turn-parity.py, or against the
///     Swift's swift_probs.json directly.
/// dart run mlx_audio:turn_replay bench <wav> [--runs N]
///     Latency p50/p95 over N runs (default 100) after warmup.
/// dart run mlx_audio:turn_replay score <wav> [--hop SECONDS]
///     Probability table over the file, one 8 s window per hop (default 1 s).
/// ```
///
/// `--model-dir <dir>` points at an already-materialized snapshot instead of
/// resolving the pin from the hub (the seam the weights tests use).
///
/// Exit codes: 0 success, 64 usage error, 1 runtime failure.
library;

import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:args/args.dart';
import 'package:mlx_audio/mlx_audio.dart';
// Harness plumbing shared with test/smart_turn_parity_test.dart; deliberately
// not part of the package barrel.
import 'package:mlx_audio/src/turn/smart_turn_replay.dart';

const int _exitOk = 0;
const int _exitUsage = 64;
const int _exitFailure = 1;

/// The probs file this harness writes. The Swift writes `swift_probs.json`;
/// keeping the names distinct lets both land in one directory for a diff.
const String kDartProbsFileName = 'dart_probs.json';

const String _usage = '''
usage: dart run mlx_audio:turn_replay <parity|bench|score> <wav> [options]

  parity <wav> --out <dir> [--count N]   raw windows + $kDartProbsFileName
  bench  <wav> [--runs N]                p50/p95 latency after warmup
  score  <wav> [--hop SECONDS]           probability table over the file

  --model-dir <dir>   load this snapshot instead of resolving the pin
  --no-warmup         skip the load-time silence warmup
''';

Future<void> main(List<String> args) async {
  final parser = ArgParser()
    ..addOption('out',
        defaultsTo: '/tmp/smart-turn-parity',
        help: 'parity: output directory for the windows + probs JSON.')
    ..addOption('count',
        defaultsTo: '20', help: 'parity: number of windows to extract.')
    ..addOption('runs', defaultsTo: '100', help: 'bench: iterations to time.')
    ..addOption('hop',
        defaultsTo: '1.0', help: 'score: window hop in seconds.')
    ..addOption('model-dir',
        help: 'Local Smart Turn snapshot; skips the pinned hub download.')
    ..addFlag('warmup',
        defaultsTo: true, help: 'Score 1 s of silence at load time.')
    ..addFlag('help', abbr: 'h', negatable: false);

  final ArgResults options;
  try {
    options = parser.parse(args);
  } on FormatException catch (error) {
    stderr.writeln(error.message);
    stderr.writeln(_usage);
    exitCode = _exitUsage;
    return;
  }
  if (options['help'] as bool) {
    stdout.writeln(_usage);
    stdout.writeln(parser.usage);
    return;
  }

  final rest = options.rest;
  if (rest.length < 2) {
    stderr.writeln(_usage);
    exitCode = _exitUsage;
    return;
  }
  final subcommand = rest[0];
  final wavPath = rest[1];
  if (!File(wavPath).existsSync()) {
    stderr.writeln('audio file not found: $wavPath');
    exitCode = _exitUsage;
    return;
  }

  try {
    switch (subcommand) {
      case 'parity':
        await _runParity(wavPath, options);
      case 'bench':
        await _runBench(wavPath, options);
      case 'score':
        await _runScore(wavPath, options);
      default:
        stderr.writeln('unknown turn-replay subcommand: $subcommand');
        stderr.writeln(_usage);
        exitCode = _exitUsage;
        return;
    }
    exitCode = _exitOk;
  } on FormatException catch (error) {
    stderr.writeln('turn-replay failed: ${error.message}');
    exitCode = _exitUsage;
  } catch (error) {
    stderr.writeln('turn-replay failed: $error');
    exitCode = _exitFailure;
  }
}

// --- Subcommands ------------------------------------------------------------

Future<void> _runParity(String wavPath, ArgResults options) async {
  final outDir = Directory(options['out'] as String);
  final count = _positiveInt(options['count'] as String, 'count');
  outDir.createSync(recursive: true);

  final samples = await loadAudioMono16k(wavPath);
  stdout.writeln('loaded ${_seconds(samples.length)} s of audio '
      '(${samples.length} samples @ $kTurnSampleRate Hz)');
  final windows = turnReplayWindows(samples, count: count);
  if (windows.isEmpty) {
    throw const FormatException('audio too short to extract any window');
  }

  final model = await _loadModel(options);
  try {
    final results = <Map<String, Object?>>[];
    for (var index = 0; index < windows.length; index++) {
      final window = windows[index];
      final name = 'win_${index.toString().padLeft(2, '0')}.f32';
      File('${outDir.path}/$name')
          .writeAsBytesSync(encodeRawWindow(window.samples));
      final watch = Stopwatch()..start();
      final output = model.predictEndpoint(window.samples);
      watch.stop();
      final latencyMs = watch.elapsedMicroseconds / 1000.0;
      results.add(<String, Object?>{
        'file': name,
        'offsetSeconds': window.offsetSeconds,
        'sampleCount': window.samples.length,
        'probability': output.probability,
        'latencyMs': latencyMs,
      });
      stdout.writeln('$name  offset=${window.offsetSeconds.toStringAsFixed(1)}s'
          '  p=${output.probability.toStringAsFixed(4)}'
          '  ${latencyMs.toStringAsFixed(1)} ms');
    }

    final probs = File('${outDir.path}/$kDartProbsFileName');
    probs.writeAsStringSync(
      '${const JsonEncoder.withIndent('  ').convert(<String, Object?>{
            'revision': kSmartTurnWeights.revision,
            'windows': results,
          })}\n',
    );
    stdout.writeln('\nwrote ${windows.length} windows + ${probs.path}');
    stdout.writeln('next: python3 tools/smart-turn-parity.py ${outDir.path}');
  } finally {
    model.close();
  }
}

Future<void> _runBench(String wavPath, ArgResults options) async {
  final runs = _positiveInt(options['runs'] as String, 'runs');
  final samples = await loadAudioMono16k(wavPath);
  final model = await _loadModel(options);
  try {
    final windowSamples = model.maxAudioSeconds * model.sampleRate;
    final start = samples.length <= windowSamples
        ? 0
        : (samples.length - windowSamples) ~/ 2;
    final end = samples.length < start + windowSamples
        ? samples.length
        : start + windowSamples;
    final window = Float32List.fromList(
      Float32List.sublistView(samples, start, end),
    );

    for (var i = 0; i < 3; i++) {
      model.predictEndpoint(window);
    }
    final latencies = <double>[];
    for (var i = 0; i < runs; i++) {
      final watch = Stopwatch()..start();
      model.predictEndpoint(window);
      watch.stop();
      latencies.add(watch.elapsedMicroseconds / 1000.0);
    }
    latencies.sort();
    final p50 = latencies[latencies.length ~/ 2];
    final p95 = latencies[(latencies.length * 0.95).toInt().clamp(
          0,
          latencies.length - 1,
        )];
    final mean = latencies.reduce((a, b) => a + b) / latencies.length;
    stdout.writeln('smart-turn predictEndpoint over $runs runs '
        '(${model.maxAudioSeconds} s window, post-warmup):');
    stdout.writeln('  p50 ${p50.toStringAsFixed(1)} ms'
        '   p95 ${p95.toStringAsFixed(1)} ms'
        '   mean ${mean.toStringAsFixed(1)} ms'
        '   min ${latencies.first.toStringAsFixed(1)} ms'
        '   max ${latencies.last.toStringAsFixed(1)} ms');
  } finally {
    model.close();
  }
}

Future<void> _runScore(String wavPath, ArgResults options) async {
  final hop = double.tryParse(options['hop'] as String);
  if (hop == null || !hop.isFinite || hop <= 0) {
    throw FormatException('--hop must be a positive number, got '
        '"${options['hop']}"');
  }
  final samples = await loadAudioMono16k(wavPath);
  final model = await _loadModel(options);
  try {
    final windowSamples = model.maxAudioSeconds * model.sampleRate;
    final hopSamples = (hop * model.sampleRate).round().clamp(1, 1 << 30);
    stdout.writeln('offset    probability');
    var offset = 0;
    while (offset < samples.length) {
      final end = offset + windowSamples < samples.length
          ? offset + windowSamples
          : samples.length;
      final begin = end - windowSamples < 0 ? 0 : end - windowSamples;
      final window = Float32List.fromList(
        Float32List.sublistView(samples, begin, end),
      );
      final output = model.predictEndpoint(window);
      final marker = output.prediction == 1 ? '  <- complete' : '';
      stdout.writeln('${_seconds(offset).padLeft(6)}s    '
          '${output.probability.toStringAsFixed(4)}$marker');
      offset += hopSamples;
    }
  } finally {
    model.close();
  }
}

// --- Model ------------------------------------------------------------------

Future<SmartTurnModel> _loadModel(ArgResults options) async {
  final modelDir = options['model-dir'] as String?;
  final warmup = options['warmup'] as bool;
  final watch = Stopwatch()..start();
  final model = await SmartTurn.load(
    modelDirectory: modelDir == null ? null : Directory(modelDir),
    warmup: warmup,
    onProgress: (HubProgress progress) {
      stdout.writeln('  ${progress.completedFiles}/${progress.totalFiles} '
          '${progress.file}');
    },
  );
  watch.stop();
  stdout.writeln('model loaded in ${watch.elapsedMilliseconds} ms\n');
  return model;
}

// --- Small helpers ----------------------------------------------------------

String _seconds(int sampleCount) =>
    (sampleCount / kTurnSampleRate).toStringAsFixed(1);

int _positiveInt(String raw, String name) {
  final value = int.tryParse(raw);
  if (value == null || value <= 0) {
    throw FormatException('--$name must be a positive integer, got "$raw"');
  }
  return value;
}
