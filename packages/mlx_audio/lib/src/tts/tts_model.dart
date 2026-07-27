/// The minimal text-to-speech model interface shared by concrete TTS models.
///
/// The STT side of this port exposes `SttModel` (stt_model.dart); this is the
/// symmetric TTS surface. It is a Dart-idiomatic distillation of the Swift
/// `SpeechGenerationModel` protocol (MLXAudioTTS/Generation.swift): the Swift
/// protocol carries the full streaming / ref-audio / language matrix, but this
/// port only implements PocketTTS's synchronous predefined-voice path, so the
/// interface keeps just `sampleRate` + a synchronous `generate`. Concrete
/// models (today only PocketTTS) implement it so the public loader
/// ([TTS.loadModel]) and the `say` CLI can be written against the abstraction.
library;

import 'dart:typed_data';

import '../core/generation.dart';

/// A loaded text-to-speech model that synthesizes a mono waveform from text.
abstract interface class TtsModel {
  /// The sample rate (Hz) of the waveform [generate] returns (PocketTTS: 24000).
  int get sampleRate;

  /// Synthesizes [text] with the predefined [voice], returning the waveform and
  /// timing stats in a [TtsOutput].
  ///
  /// [params] carries the sampling knobs (temperature, per-chunk token cap) and
  /// the port-specific deterministic [TtsGenerateParameters.seed]; when omitted,
  /// defaults ([TtsGenerateParameters.new]) apply.
  TtsOutput generate(
    String text, {
    String voice,
    TtsGenerateParameters? params,
    GenerationCancellationToken? cancellationToken,
    void Function(GenerationProgress progress)? onProgress,
    void Function(TtsAudioChunk chunk)? onAudioChunk,
  });

  /// Whether [close] has released this model.
  bool get isClosed;

  /// Deterministically releases model weights. Repeated calls have no effect.
  void close();
}

/// Sampling / decoding parameters for TTS generation.
///
/// Mirrors the fields the Swift TTS CLI actually threads into PocketTTS
/// (`GenerateParameters.temperature` / `.maxTokens`; App.swift), plus one
/// deliberate **port extension**: [seed]. Defaults match the Swift PocketTTS
/// defaults (`temperature` 0.7).
class TtsGenerateParameters {
  const TtsGenerateParameters({
    this.temperature = 0.7,
    this.maxTokens,
    this.seed,
  });

  /// Softmax temperature for the flow-matching latent sampler. Scales the drawn
  /// noise; the PocketTTS default is 0.7.
  final double temperature;

  /// Optional cap on generated frames per sentence chunk (the Swift
  /// `GenerateParameters.maxTokens`, threaded into PocketTTS as its per-chunk
  /// `maxFrames`). `null` uses the model's word-count-derived length only.
  final int? maxTokens;

  /// PORT EXTENSION (not in the Swift/python CLIs): when non-null, the global
  /// MLX RNG is seeded via `randomSeed(seed)` immediately before generation.
  ///
  /// The port reproduces MLX's noise draws bit-for-bit across bindings of the
  /// same core version, so a fixed [seed] makes a full text→audio run
  /// reproducible — which the streaming Swift/python CLIs cannot offer. Leave it
  /// `null` for nondeterministic (freshly-seeded) output, matching the
  /// reference CLIs' behaviour.
  final int? seed;

  /// Returns a copy with the given fields overridden (the rest unchanged).
  TtsGenerateParameters copyWith({
    double? temperature,
    int? maxTokens,
    int? seed,
  }) => TtsGenerateParameters(
    temperature: temperature ?? this.temperature,
    maxTokens: maxTokens ?? this.maxTokens,
    seed: seed ?? this.seed,
  );
}

/// Output of a text-to-speech synthesis: the waveform plus timing stats.
///
/// The Swift reference returns a bare `MLXArray` and recomputes stats in the CLI
/// (App.swift `BenchmarkMetrics`); this bundles the host-side [samples] with the
/// minimal stats the `say` CLI's `--verbose` block reports, mirroring how
/// `SttOutput` carries `totalTime` / `peakMemoryUsage`.
class TtsOutput {
  const TtsOutput({
    required this.samples,
    required this.sampleRate,
    this.frameCount = 0,
    this.generationTime = 0.0,
    this.peakMemoryUsage = 0.0,
  });

  /// The synthesized mono waveform in `[-1, 1]` (verbatim, no normalization).
  final Float32List samples;

  /// The waveform's sample rate in Hz.
  final int sampleRate;

  /// Number of decoded codec frames (Mimi steps) that produced [samples].
  final int frameCount;

  /// Wall-clock time spent inside `generate` in seconds.
  final double generationTime;

  /// Peak MLX memory during generation in GB (0 if unmeasured).
  final double peakMemoryUsage;

  /// The waveform duration in seconds (`samples.length / sampleRate`).
  double get audioDuration =>
      sampleRate > 0 ? samples.length / sampleRate : 0.0;

  /// Real-time factor: audio seconds produced per wall-clock second. `> 1` is
  /// faster than real time. Infinity if [generationTime] is 0.
  double get realTimeFactor =>
      generationTime > 0 ? audioDuration / generationTime : double.infinity;
}

/// One host-owned PCM chunk produced while TTS generation is still running.
class TtsAudioChunk {
  factory TtsAudioChunk({
    required Float32List samples,
    required int sampleRate,
    required int frameIndex,
    required int sampleOffset,
  }) => TtsAudioChunk.owned(
    samples: Float32List.fromList(samples),
    sampleRate: sampleRate,
    frameIndex: frameIndex,
    sampleOffset: sampleOffset,
  );

  /// Takes exclusive ownership of [samples] without copying it.
  ///
  /// Callers must not mutate [samples] after passing it to this constructor.
  TtsAudioChunk.owned({
    required this.samples,
    required this.sampleRate,
    required this.frameIndex,
    required this.sampleOffset,
  });

  /// Independent mono float32 PCM owned by this event. Treat as read-only.
  final Float32List samples;

  /// PCM sample rate.
  final int sampleRate;

  /// Zero-based generated codec frame.
  final int frameIndex;

  /// Offset of [samples] in the final waveform.
  final int sampleOffset;
}
