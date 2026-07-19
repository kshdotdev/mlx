/// Public [TtsModel] adapter over the T2 [PocketTTSModel].
///
/// [PocketTTSModel] (pocket_tts_model.dart) is the port's numeric core — its
/// `generate` returns a lazy MLX waveform array and exposes latent collection
/// for goldens. This thin adapter is the *public* face: it implements the
/// [TtsModel] interface (host-side `Float32List` + timing stats), seeds the RNG
/// when [TtsGenerateParameters.seed] is set, and measures generation time and
/// peak memory. Keeping it separate leaves the numeric model's API (used by the
/// oracle-parity tests) untouched.
library;

import 'dart:io';

import 'package:mlx/mlx.dart';

import '../tts_model.dart';
import 'pocket_tts_model.dart';

/// The predefined default voice for PocketTTS (python/Swift `alba`).
const String kDefaultPocketVoice = kDefaultVoice;

/// Adapts a loaded [PocketTTSModel] to the public [TtsModel] interface.
class PocketTtsSpeech implements TtsModel {
  PocketTtsSpeech(this.model);

  /// The wrapped numeric model (exposed for advanced callers / tests).
  final PocketTTSModel model;

  /// Loads a PocketTTS model from [dir] and wraps it. See
  /// [PocketTTSModel.fromDirectory] for the weight-binding contract.
  static Future<PocketTtsSpeech> fromDirectory(
    Directory dir, {
    DType computeDtype = DType.float32,
  }) async =>
      PocketTtsSpeech(
        await PocketTTSModel.fromDirectory(dir, computeDtype: computeDtype),
      );

  @override
  int get sampleRate => model.sampleRate;

  @override
  TtsOutput generate(
    String text, {
    String voice = kDefaultVoice,
    TtsGenerateParameters? params,
  }) {
    final p = params ?? const TtsGenerateParameters();

    resetPeakMemory();
    final watch = Stopwatch()..start();
    // PORT EXTENSION: a fixed seed makes the whole run reproducible. Seed
    // immediately before generation so the noise-draw order matches the oracle.
    if (p.seed != null) randomSeed(p.seed!);
    final audio = model.generate(
      text,
      voice: voice,
      temperature: p.temperature,
      maxFrames: p.maxTokens,
    );
    // Force the lazy graph so the timing/peak-memory numbers cover the actual
    // compute, not a deferred readback.
    eval(<MlxArray>[audio]);
    watch.stop();

    final samples = audio.toFloat32List();
    audio.dispose();

    // One Mimi frame = sampleRate / frameRate samples (24000 / 12.5 = 1920).
    final samplesPerFrame =
        (sampleRate / model.config.mimi.frameRate).round();
    final frameCount =
        samplesPerFrame > 0 ? samples.length ~/ samplesPerFrame : 0;

    return TtsOutput(
      samples: samples,
      sampleRate: sampleRate,
      frameCount: frameCount,
      generationTime: watch.elapsedMilliseconds / 1000.0,
      peakMemoryUsage: peakMemoryBytes() / (1024 * 1024 * 1024),
    );
  }
}
