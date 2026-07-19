/// `mlx_audio:transcribe` — a Parakeet-TDT / Whisper speech-to-text CLI.
///
/// Mirrors the UX of the Swift reference CLI (`mlx-audio-swift-stt`) in a
/// Dart-idiomatic way: same `--audio/--model/--output-path/--format/--verbose`
/// flags and the same JSON/SRT/VTT output schema. Pass `--model` to select the
/// family: Parakeet-TDT (English, the default) or Whisper (multilingual, e.g.
/// `openai/whisper-tiny`). Deviations from the Swift CLI (documented inline):
/// `--output-path` is optional here — omit it to print the transcript to
/// stdout — and the default `--model` is the Parakeet-TDT repo this port
/// supports, not Qwen3-ASR.
///
/// Usage:
/// ```
/// dart run mlx_audio:transcribe --audio <path> \
///   [--model <repo|dir>] [--output-path <stem>] \
///   [--format txt|srt|vtt|json] [--language <code>] [--verbose]
/// ```
///
/// Exit codes: 0 success, 64 usage error, 1 runtime failure.
library;

import 'dart:convert';
import 'dart:io';

import 'package:args/args.dart';
import 'package:mlx_audio/mlx_audio.dart';
// kSupportedModelRepo is an internal default, not part of the public barrel.
import 'package:mlx_audio/src/stt/stt.dart' show kSupportedModelRepo;

const int _exitOk = 0;
const int _exitUsage = 64;
const int _exitFailure = 1;

const List<String> _formats = <String>['txt', 'srt', 'vtt', 'json'];

Future<void> main(List<String> args) async {
  final parser = ArgParser()
    ..addOption('audio', help: 'Input audio file (WAV). Required.')
    ..addOption('model',
        defaultsTo: kSupportedModelRepo,
        help: 'Model repo id or a local model directory. Parakeet-TDT '
            '(default) or Whisper (e.g. openai/whisper-tiny).')
    ..addOption('output-path',
        help: 'Output path stem. The format extension is appended. '
            'Omit to print to stdout.')
    ..addOption('format',
        defaultsTo: 'txt',
        allowed: _formats,
        help: 'Output format.')
    ..addOption('language',
        help: 'Language hint (e.g. en, fr) for multilingual models like '
            'Whisper. Whisper-tiny has no auto-detect, so omitting this yields '
            'degenerate output; ignored by English-only Parakeet.')
    ..addFlag('verbose',
        negatable: false, help: 'Print timing statistics to stderr.')
    ..addFlag('help',
        abbr: 'h', negatable: false, help: 'Show this help.');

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

  final audio = opts.option('audio');
  if (audio == null || audio.isEmpty) {
    stderr.writeln('Error: --audio is required.');
    _printUsage(parser);
    exit(_exitUsage);
  }
  if (!File(audio).existsSync()) {
    stderr.writeln('Error: input audio file not found: $audio');
    exit(_exitFailure);
  }

  final model = opts.option('model')!;
  final format = opts.option('format')!;
  final outputPath = opts.option('output-path');
  final language = opts.option('language');
  final verbose = opts.flag('verbose');

  try {
    await _run(
      audioPath: audio,
      model: model,
      format: format,
      outputPath: outputPath,
      language: language,
      verbose: verbose,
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
  required String audioPath,
  required String model,
  required String format,
  required String? outputPath,
  required String? language,
  required bool verbose,
}) async {
  final loadWatch = Stopwatch()..start();
  final stt = await STT.loadModel(
    model,
    onProgress: verbose ? _reportProgress : null,
  );
  loadWatch.stop();

  // Multilingual Whisper has no language auto-detect here (matching the Swift);
  // without --language the prompt omits the language token and the decode goes
  // degenerate. Warn once so the empty/garbage transcript isn't a surprise.
  if (stt is WhisperModel && (language == null || language.isEmpty)) {
    stderr.writeln('Warning: multilingual Whisper without --language produces '
        'degenerate output; pass --language en (or the audio\'s language).');
  }

  final audio = await loadAudioMono16k(audioPath);
  final audioSeconds = audio.length / stt.sampleRate;

  final genWatch = Stopwatch()..start();
  // --language applies to multilingual models (Whisper); the English-only
  // Parakeet ignores it. WhisperModel.generate takes params; SttModel does not.
  final output = (stt is WhisperModel && language != null && language.isNotEmpty)
      ? stt.generate(
          audio,
          params: stt.defaultGenerationParameters.copyWith(language: language),
        )
      : stt.generate(audio);
  genWatch.stop();

  final rendered = _render(output, format);

  if (outputPath != null && outputPath.isNotEmpty) {
    final path = _outputPathFor(outputPath, format);
    File(path).parent.createSync(recursive: true);
    File(path).writeAsStringSync(rendered);
    if (verbose) stderr.writeln('Saved file to: $path');
  } else {
    stdout.writeln(rendered);
  }

  if (verbose) {
    final genSeconds = genWatch.elapsedMilliseconds / 1000.0;
    final rtfx = genSeconds > 0 ? audioSeconds / genSeconds : double.infinity;
    stderr.writeln('==========');
    stderr.writeln('Load: ${loadWatch.elapsedMilliseconds} ms');
    stderr.writeln('Audio: ${audioSeconds.toStringAsFixed(2)} s');
    stderr.writeln('Generate: ${genWatch.elapsedMilliseconds} ms');
    stderr.writeln('RTFx: ${rtfx.toStringAsFixed(1)}x');
  }
}

void _reportProgress(HubProgress p) {
  stderr.writeln(
      'Downloading ${p.file}: ${p.completedFiles}/${p.totalFiles} files');
}

/// Renders [output] in the requested [format].
///
/// `txt` is the plain transcript; `json` mirrors the Swift CLI's JSON schema
/// (`text`, `segments[{text,start,end,duration}]`, and the token/timing stats);
/// `srt`/`vtt` render the segments as subtitles. If a subtitle format is asked
/// for but there are no segments, the plain text is returned (matching Swift's
/// fallback).
String _render(SttOutput output, String format) {
  switch (format) {
    case 'json':
      return _renderJson(output);
    case 'srt':
      final segs = output.segments;
      return (segs == null || segs.isEmpty)
          ? output.text
          : _renderSrt(segs);
    case 'vtt':
      final segs = output.segments;
      return (segs == null || segs.isEmpty)
          ? output.text
          : _renderVtt(segs);
    case 'txt':
    default:
      return output.text;
  }
}

String _renderJson(SttOutput output) {
  final map = <String, Object?>{
    'text': output.text,
    'segments': <Map<String, Object?>>[
      for (final s in output.segments ?? const <TranscriptionSegment>[])
        <String, Object?>{
          'text': s.text,
          'start': s.start,
          'end': s.end,
          'duration': s.end - s.start,
        },
    ],
    'language': output.language,
    'prompt_tokens': output.promptTokens,
    'generation_tokens': output.generationTokens,
    'total_tokens': output.totalTokens,
    'prompt_tps': output.promptTps,
    'generation_tps': output.generationTps,
    'total_time': output.totalTime,
    'peak_memory_usage': output.peakMemoryUsage,
  };
  return const JsonEncoder.withIndent('  ').convert(map);
}

String _renderSrt(List<TranscriptionSegment> segments) {
  final lines = <String>[];
  for (var i = 0; i < segments.length; i++) {
    final s = segments[i];
    lines.add('${i + 1}');
    lines.add('${_timestamp(s.start, forVtt: false)} --> '
        '${_timestamp(s.end, forVtt: false)}');
    lines.add(s.text);
    lines.add('');
  }
  return lines.join('\n');
}

String _renderVtt(List<TranscriptionSegment> segments) {
  final lines = <String>['WEBVTT', ''];
  for (var i = 0; i < segments.length; i++) {
    final s = segments[i];
    lines.add('${i + 1}');
    lines.add('${_timestamp(s.start, forVtt: true)} --> '
        '${_timestamp(s.end, forVtt: true)}');
    lines.add(s.text);
    lines.add('');
  }
  return lines.join('\n');
}

/// `HH:MM:SS.mmm` (VTT) or `HH:MM:SS,mmm` (SRT). Port of the Swift
/// `formatTimestamp` (App.swift): `%02d:%02d:%06.3f`, comma for SRT.
String _timestamp(double seconds, {required bool forVtt}) {
  final hours = seconds ~/ 3600;
  final minutes = (seconds % 3600) ~/ 60;
  final secs = seconds % 60;
  final h = hours.toString().padLeft(2, '0');
  final m = minutes.toString().padLeft(2, '0');
  final s = secs.toStringAsFixed(3).padLeft(6, '0');
  final base = '$h:$m:$s';
  return forVtt ? base : base.replaceAll('.', ',');
}

/// Appends the format extension to [stem] unless it already carries one
/// (mirrors the Swift `outputURL` behaviour).
String _outputPathFor(String stem, String format) {
  final lastSegment = stem.split('/').last;
  final hasExt = lastSegment.contains('.') && !lastSegment.endsWith('.');
  return hasExt ? stem : '$stem.$format';
}

void _printUsage(ArgParser parser) {
  stderr.writeln('Usage:');
  stderr.writeln('  dart run mlx_audio:transcribe --audio <path> '
      '[--model <repo|dir>] [--output-path <stem>] '
      '[--format txt|srt|vtt|json] [--language <code>] [--verbose]');
  stderr.writeln('');
  stderr.writeln('Transcribe audio with Parakeet-TDT or Whisper '
      'speech-to-text.');
  stderr.writeln('');
  stderr.writeln(parser.usage);
}
