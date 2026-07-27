/// Shared speech-to-text generation types.
///
/// Dart port of the shared STT types from mlx-audio-swift:
///   - `Sources/MLXAudioSTT/Generation.swift`      (STTGenerateParameters)
///   - `Sources/MLXAudioSTT/Models/GLMASR/STTOutput.swift` (STTOutput)
///
/// Only the pieces STT actually needs are ported (no TTS types, no streaming
/// event enum yet — those arrive with a concrete model in a later phase).
library;

import 'dart:async';

/// Stable phases reported while a model is doing inference.
enum GenerationStage { preparing, encoding, decoding, synthesizing, completed }

/// Provider-neutral progress for a single generation call.
///
/// [completed] and [total] describe model-dependent work units (audio windows,
/// decoder tokens, or codec frames). Callers that only need a progress bar can
/// use [fraction].
class GenerationProgress {
  const GenerationProgress({
    required this.stage,
    required this.completed,
    this.total,
  }) : assert(completed >= 0),
       assert(total == null || total >= 0),
       assert(total == null || completed <= total);

  final GenerationStage stage;
  final int completed;
  final int? total;

  /// Progress in the inclusive range 0–1, or `null` when the total is unknown.
  double? get fraction {
    final value = total;
    if (value == null) return null;
    if (value == 0) return stage == GenerationStage.completed ? 1 : 0;
    return completed / value;
  }
}

/// Immutable reason attached to cooperative generation cancellation.
class GenerationCancellation {
  const GenerationCancellation({this.reason = 'cancelled'});

  final String reason;
}

/// Read-only cancellation signal checked at safe inference boundaries.
class GenerationCancellationToken {
  GenerationCancellationToken._(this._controller);

  final GenerationCancellationController _controller;

  bool get isCancelled => _controller.isCancelled;

  GenerationCancellation? get cancellation => _controller.cancellation;

  Future<GenerationCancellation> get whenCancelled =>
      _controller._completion.future;

  void throwIfCancelled() {
    final value = cancellation;
    if (value != null) {
      throw GenerationCancelledException(value);
    }
  }
}

/// Owns a cancellation token and can request cancellation once.
class GenerationCancellationController {
  GenerationCancellationController()
    : _completion = Completer<GenerationCancellation>() {
    token = GenerationCancellationToken._(this);
  }

  final Completer<GenerationCancellation> _completion;
  late final GenerationCancellationToken token;
  GenerationCancellation? cancellation;

  bool get isCancelled => _completion.isCompleted;

  void cancel([GenerationCancellation value = const GenerationCancellation()]) {
    if (_completion.isCompleted) return;
    cancellation = value;
    _completion.complete(value);
  }
}

/// Thrown when a generation call observes cooperative cancellation.
class GenerationCancelledException implements Exception {
  const GenerationCancelledException(this.cancellation);

  final GenerationCancellation cancellation;

  @override
  String toString() =>
      'GenerationCancelledException(reason: ${cancellation.reason})';
}

/// Sampling / decoding parameters for STT generation.
///
/// Mirrors `STTGenerateParameters` (Generation.swift). Field names are
/// lowerCamelCase; defaults match the Swift initializer exactly.
class SttGenerateParameters {
  const SttGenerateParameters({
    this.maxTokens = 8192,
    this.temperature = 0.0,
    this.topP = 0.95,
    this.topK = 0,
    this.verbose = false,
    this.language,
    this.chunkDuration = 1200.0,
    this.minChunkDuration = 1.0,
    this.repetitionPenalty = 1.0,
    this.repetitionContextSize = 32,
  });

  /// Maximum number of tokens to generate.
  final int maxTokens;

  /// Softmax temperature. `0.0` selects greedy decoding.
  final double temperature;

  /// Nucleus (top-p) sampling threshold.
  final double topP;

  /// Top-k sampling cutoff. `0` disables top-k.
  final int topK;

  /// Whether to emit progress/diagnostics while generating.
  final bool verbose;

  /// Optional target language hint (BCP-47-ish code, model dependent).
  final String? language;

  /// Chunk length in seconds for long-form/streaming transcription.
  final double chunkDuration;

  /// Minimum chunk length in seconds.
  final double minChunkDuration;

  /// Repetition penalty applied during sampling. `1.0` disables it.
  final double repetitionPenalty;

  /// Number of recent tokens the repetition penalty considers.
  final int repetitionContextSize;

  /// Returns a copy with the given fields overridden (the rest unchanged).
  SttGenerateParameters copyWith({
    int? maxTokens,
    double? temperature,
    double? topP,
    int? topK,
    bool? verbose,
    String? language,
    double? chunkDuration,
    double? minChunkDuration,
    double? repetitionPenalty,
    int? repetitionContextSize,
  }) => SttGenerateParameters(
    maxTokens: maxTokens ?? this.maxTokens,
    temperature: temperature ?? this.temperature,
    topP: topP ?? this.topP,
    topK: topK ?? this.topK,
    verbose: verbose ?? this.verbose,
    language: language ?? this.language,
    chunkDuration: chunkDuration ?? this.chunkDuration,
    minChunkDuration: minChunkDuration ?? this.minChunkDuration,
    repetitionPenalty: repetitionPenalty ?? this.repetitionPenalty,
    repetitionContextSize: repetitionContextSize ?? this.repetitionContextSize,
  );
}

/// A single decoded token with its aligned time span (seconds).
///
/// Optional token-level detail attached to a [TranscriptionSegment].
class AlignedToken {
  const AlignedToken({
    required this.id,
    required this.text,
    required this.start,
    required this.end,
  });

  /// The token id in the model's vocabulary.
  final int id;

  /// The decoded surface text for this token.
  final String text;

  /// Start time in seconds.
  final double start;

  /// End time in seconds.
  final double end;

  /// Span length in seconds.
  double get duration => end - start;
}

/// A transcription segment with timing information.
///
/// Dart-idiomatic replacement for the Swift `[[String: Any]]?` segment dicts,
/// keeping only what STT needs: a text span with start/end (seconds) and
/// optional token-level detail.
class TranscriptionSegment {
  const TranscriptionSegment({
    required this.start,
    required this.end,
    required this.text,
    this.tokens,
  });

  /// Segment start time in seconds.
  final double start;

  /// Segment end time in seconds.
  final double end;

  /// The transcribed text for this segment.
  final String text;

  /// Optional per-token detail within this segment.
  final List<AlignedToken>? tokens;

  /// Span length in seconds.
  double get duration => end - start;
}

/// Output of a speech-to-text transcription.
///
/// Mirrors `STTOutput` (STTOutput.swift). `segments` is a typed list rather
/// than the Swift untyped dictionaries.
class SttOutput {
  const SttOutput({
    required this.text,
    this.segments,
    this.language,
    this.promptTokens = 0,
    this.generationTokens = 0,
    this.totalTokens = 0,
    this.promptTps = 0.0,
    this.generationTps = 0.0,
    this.totalTime = 0.0,
    this.peakMemoryUsage = 0.0,
  });

  /// The transcribed text.
  final String text;

  /// Transcription segments with timing information (optional).
  final List<TranscriptionSegment>? segments;

  /// Detected/target language (optional).
  final String? language;

  /// Number of tokens in the prompt.
  final int promptTokens;

  /// Number of tokens generated.
  final int generationTokens;

  /// Total number of tokens processed.
  final int totalTokens;

  /// Prompt processing tokens per second.
  final double promptTps;

  /// Generation tokens per second.
  final double generationTps;

  /// Total processing time in seconds.
  final double totalTime;

  /// Peak memory usage in GB.
  final double peakMemoryUsage;
}
