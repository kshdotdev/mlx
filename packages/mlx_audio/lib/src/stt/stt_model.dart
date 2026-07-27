/// The minimal STT model interface shared by concrete models.
///
/// Introduced so the public loader ([STT.loadModel]) and the CLI can be written
/// against an abstraction rather than a specific model class. `ParakeetTdtModel`
/// implements it today; other NeMo/ASR families can implement it later without
/// touching call sites.
library;

import 'dart:typed_data';

import '../core/generation.dart';

/// A loaded speech-to-text model that transcribes mono PCM audio.
abstract interface class SttModel {
  /// Transcribes mono PCM audio sampled at [sampleRate] Hz.
  ///
  /// The audio must already be mono and at [sampleRate] (use
  /// `loadAudioMono16k` for the 16 kHz front-end most models expect).
  SttOutput generate(
    Float32List audio, {
    SttGenerateParameters? params,
    GenerationCancellationToken? cancellationToken,
    void Function(GenerationProgress progress)? onProgress,
  });

  /// The sample rate (Hz) the model's front-end expects for [generate].
  int get sampleRate;

  /// Whether [close] has released this model.
  bool get isClosed;

  /// Deterministically releases model weights. Repeated calls have no effect.
  void close();
}
