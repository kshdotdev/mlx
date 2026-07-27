/// `mlx_audio:say` — a PocketTTS text-to-speech CLI.
///
/// Mirrors the UX of the Swift reference CLI (`mlx-audio-swift-tts`, App.swift)
/// in a Dart-idiomatic way: the same `--text/--voice/--model/--output` flags and
/// a float32 WAV written at the model's sample rate (24 kHz). Deviations from the
/// Swift CLI (documented inline):
///   * `--seed` is a PORT EXTENSION — the Swift/python CLIs have no seed flag;
///     bit-identical MLX RNG makes a fixed seed reproduce a whole run.
///   * the default `--model` is `mlx-community/pocket-tts` (the family this port
///     implements), not the Swift default Marvis repo.
///   * `--verbose` folds in the Swift `--benchmark` numbers (load/generate ms,
///     frames, RTFx, peak memory); the streaming-only Swift flags
///     (`--benchmark`/`--timestamps`/`--ref_audio`) are omitted — PocketTTS here
///     is synchronous and uses predefined voices only.
///
/// Usage:
/// ```
/// dart run mlx_audio:say --text "Hello world" \
///   [--model <repo|dir>] [--voice alba] [--output out.wav] \
///   [--temperature 0.7] [--seed N] [--verbose]
/// ```
///
/// Exit codes: 0 success, 64 usage error, 1 runtime failure.
library;

import 'dart:io';

import 'package:args/args.dart';
import 'package:mlx_audio/mlx_audio.dart';

const int _exitOk = 0;
const int _exitUsage = 64;
const int _exitFailure = 1;

/// The default PocketTTS repo (kept local: the barrel intentionally does not
/// export a repo constant).
const String _defaultModel = 'mlx-community/pocket-tts';

Future<void> main(List<String> args) async {
  final parser = ArgParser()
    ..addOption('text', abbr: 't', help: 'Text to synthesize. Required.')
    ..addOption(
      'model',
      defaultsTo: _defaultModel,
      help: 'Model repo id or a local model directory (PocketTTS).',
    )
    ..addOption(
      'voice',
      abbr: 'v',
      defaultsTo: 'alba',
      help: 'Predefined voice id (e.g. alba, jean, marius).',
    )
    ..addOption(
      'output',
      abbr: 'o',
      defaultsTo: 'output.wav',
      help: 'Output WAV path (float32 @ the model sample rate).',
    )
    ..addOption('temperature', defaultsTo: '0.7', help: 'Sampling temperature.')
    ..addOption(
      'seed',
      help:
          'PORT EXTENSION: seed the MLX RNG before generation for a '
          'reproducible run (the Swift/python CLIs have no seed).',
    )
    ..addFlag(
      'verbose',
      negatable: false,
      help:
          'Print timing statistics (load/generate ms, frames, RTFx, peak '
          'memory) to stderr.',
    )
    ..addFlag('help', abbr: 'h', negatable: false, help: 'Show this help.');

  ArgResults opts;
  try {
    opts = parser.parse(args);
  } on FormatException catch (e) {
    stderr.writeln('Error: ${e.message}');
    _printUsage(parser);
    exit(_exitUsage);
  }

  if (opts.flag('help')) {
    _printUsage(parser);
    exit(_exitOk);
  }

  final text = opts.option('text');
  if (text == null || text.isEmpty) {
    stderr.writeln('Error: --text is required.');
    _printUsage(parser);
    exit(_exitUsage);
  }

  final temperature = double.tryParse(opts.option('temperature')!);
  if (temperature == null) {
    stderr.writeln('Error: --temperature must be a number.');
    exit(_exitUsage);
  }

  int? seed;
  final seedStr = opts.option('seed');
  if (seedStr != null && seedStr.isNotEmpty) {
    seed = int.tryParse(seedStr);
    if (seed == null) {
      stderr.writeln('Error: --seed must be an integer.');
      exit(_exitUsage);
    }
  }

  try {
    await _run(
      text: text,
      model: opts.option('model')!,
      voice: opts.option('voice')!,
      output: opts.option('output')!,
      temperature: temperature,
      seed: seed,
      verbose: opts.flag('verbose'),
    );
  } on UnsupportedError catch (e) {
    stderr.writeln('Error: ${e.message}');
    exit(_exitFailure);
  } on HubException catch (e) {
    stderr.writeln('Error: ${e.message}');
    exit(_exitFailure);
  } catch (e) {
    stderr.writeln('Error: $e');
    exit(_exitFailure);
  }
}

Future<void> _run({
  required String text,
  required String model,
  required String voice,
  required String output,
  required double temperature,
  required int? seed,
  required bool verbose,
}) async {
  final loadWatch = Stopwatch()..start();
  final tts = await TTS.loadModel(
    model,
    onProgress: verbose ? _reportProgress : null,
  );
  loadWatch.stop();

  try {
    final out = tts.generate(
      text,
      voice: voice,
      params: TtsGenerateParameters(temperature: temperature, seed: seed),
    );

    writeWavFloat32(output, out.samples, out.sampleRate);
    stdout.writeln('Wrote WAV to $output');

    if (verbose) {
      stderr.writeln('==========');
      stderr.writeln('Load: ${loadWatch.elapsedMilliseconds} ms');
      stderr.writeln('Frames: ${out.frameCount}');
      stderr.writeln('Audio: ${out.audioDuration.toStringAsFixed(2)} s');
      stderr.writeln('Generate: ${(out.generationTime * 1000).round()} ms');
      stderr.writeln('RTFx: ${out.realTimeFactor.toStringAsFixed(2)}x');
      stderr.writeln(
        'Peak memory: ${out.peakMemoryUsage.toStringAsFixed(3)} GB',
      );
    }
  } finally {
    tts.close();
  }
}

void _reportProgress(HubProgress p) {
  stderr.writeln(
    'Downloading ${p.file}: ${p.completedFiles}/${p.totalFiles} files',
  );
}

void _printUsage(ArgParser parser) {
  stderr.writeln('Usage:');
  stderr.writeln(
    '  dart run mlx_audio:say --text "Hello world" '
    '[--model <repo|dir>] [--voice alba] [--output out.wav] '
    '[--temperature 0.7] [--seed N] [--verbose]',
  );
  stderr.writeln('');
  stderr.writeln('Synthesize speech from text with PocketTTS.');
  stderr.writeln('');
  stderr.writeln(parser.usage);
}
