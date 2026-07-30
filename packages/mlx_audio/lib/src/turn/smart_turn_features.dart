/// Smart Turn v3.2 feature assembly — port of `SmartTurnFeatures.swift` plus
/// `SmartTurnModel.prepareInputFeatures` (SmartTurn.swift:214-248).
///
/// Two stages:
///   1. [smartTurnPrepareAudioSamples] — resample to the processor rate, force
///      the clip to exactly one `maxAudioSeconds` window (keep the TAIL when
///      too long, LEFT-pad with zeros when too short), then z-normalize.
///   2. [smartTurnInputFeatures] — run `smart_turn_dsp.dart`'s log-mel over
///      that buffer and hand back HF-style `[nMels, nFrames]` = `[80, 800]`.
///
/// The z-norm deliberately runs over the PADDED buffer — zeros included — which
/// is what `do_normalize=True` does in HF's `WhisperFeatureExtractor` and what
/// the ONNX reference is fed. Padding first and normalizing second is load
/// bearing: a short clip's statistics are diluted by the pad.
///
/// ORACLE-vs-Swift notes (the port follows the numpy ORACLE,
/// `ectos scripts/smart-turn-parity.py:47-54`; see also `smart_turn_dsp.dart`):
///   * z-norm : oracle divides by `sqrt(var + 1e-7)`;
///              `SmartTurnFeatures.swift:58` divides by `max(sqrt(var), 1e-7)`.
///              They differ by ~5e-8 relative on speech-level audio and agree
///              exactly on digital silence, but the oracle is what the ONNX
///              graph sees, so [smartTurnPrepareAudioSamples] uses it.
///   * resample : `smartTurnResampleAudio` wraps `AVAudioConverter`; there is no
///                Dart equivalent, so this port reuses the package's own
///                Hann-windowed-sinc polyphase [resample]. Resampled input is
///                therefore NOT bit-comparable with the Swift — no golden covers
///                it (every Smart Turn golden is already 16 kHz).
library;

import 'dart:math' as math;
import 'dart:typed_data';

import 'package:mlx/mlx.dart';

import '../core/audio_io.dart' show resample;
import 'smart_turn_config.dart';
import 'smart_turn_dsp.dart';

/// Variance floor added before the square root when z-normalizing
/// (`sqrt(var + 1e-7)`).
const double kSmartTurnVarianceEpsilon = 1e-7;

/// Resamples, windows and z-normalizes [samples] into exactly
/// `processor.maxSamples` float32 samples.
///
/// [sampleRate] is the rate of [samples]; when null it is assumed to already be
/// `processor.samplingRate`. Port of `smartTurnPrepareAudioSamples`
/// (SmartTurnFeatures.swift:27-63).
Float32List smartTurnPrepareAudioSamples(
  Float32List samples, {
  int? sampleRate,
  SmartTurnProcessorConfig processor = const SmartTurnProcessorConfig(),
}) {
  final sourceRate = sampleRate ?? processor.samplingRate;
  final input = sourceRate == processor.samplingRate
      ? samples
      : resample(samples, sourceRate, processor.samplingRate);

  // Keep the TAIL of an over-long clip and LEFT-pad a short one: the endpoint
  // decision is about how the window ENDS, so the newest audio is anchored to
  // the right-hand edge either way.
  final maxSamples = processor.maxSamples;
  final prepared = Float32List(maxSamples);
  if (input.length >= maxSamples) {
    prepared.setRange(
        0, maxSamples, input, input.length - maxSamples);
  } else {
    prepared.setRange(maxSamples - input.length, maxSamples, input);
  }

  if (!processor.normalizeAudio) return prepared;

  // Two-pass mean/variance over the whole padded buffer, accumulated in double
  // (the oracle accumulates in float32; the gap is ~1e-7 relative).
  var sum = 0.0;
  for (var i = 0; i < maxSamples; i++) {
    sum += prepared[i];
  }
  final mean = sum / maxSamples;
  var sqSum = 0.0;
  for (var i = 0; i < maxSamples; i++) {
    final d = prepared[i] - mean;
    sqSum += d * d;
  }
  final std = math.sqrt(sqSum / maxSamples + kSmartTurnVarianceEpsilon);
  for (var i = 0; i < maxSamples; i++) {
    prepared[i] = (prepared[i] - mean) / std;
  }
  return prepared;
}

/// Builds the encoder input features for [samples]: `[nMels, nFrames]`
/// (float32), i.e. `[80, 800]` at the default config.
///
/// Port of `SmartTurnModel.prepareInputFeatures` (SmartTurn.swift:214-248). The
/// caller owns the returned array.
MlxArray smartTurnInputFeatures(
  Float32List samples, {
  int? sampleRate,
  SmartTurnProcessorConfig processor = const SmartTurnProcessorConfig(),
}) {
  final prepared = smartTurnPrepareAudioSamples(
    samples,
    sampleRate: sampleRate,
    processor: processor,
  );
  final audio = MlxArray.fromFloat32(prepared, <int>[prepared.length]);
  var mel = smartTurnLogMel(
    audio,
    sampleRate: processor.samplingRate,
    nFft: processor.nFft,
    hopLength: processor.hopLength,
    nMels: processor.nMels,
  ); // [nFrames, nMels]
  audio.dispose();

  // A full window already yields exactly targetFrames, so these two branches are
  // inert at the default config; they are kept because the Swift keeps them and
  // a non-default hop/window would need them.
  final frames = mel.shape[0];
  final targetFrames = processor.targetFrames;
  if (frames > targetFrames) {
    final trimmed =
        mel.sliceAxis(0, begin: frames - targetFrames, end: frames);
    mel.dispose();
    mel = trimmed;
  } else if (frames < targetFrames) {
    // Pad at the FRONT, matching the left-padding of the sample buffer.
    final padded_ = padded(mel,
        low: <int>[targetFrames - frames, 0], high: <int>[0, 0]);
    mel.dispose();
    mel = padded_;
  }

  final features = mel.transposed(<int>[1, 0]); // [nMels, nFrames]
  mel.dispose();
  return features;
}

/// [smartTurnInputFeatures] for a 1-D MLX [audio] array (the Swift entry point
/// takes an `MLXArray`). Throws [ArgumentError] when [audio] is not 1-D — the
/// `SmartTurnError.invalidAudioShape` case.
MlxArray smartTurnInputFeaturesFromArray(
  MlxArray audio, {
  int? sampleRate,
  SmartTurnProcessorConfig processor = const SmartTurnProcessorConfig(),
}) {
  if (audio.ndim != 1) {
    throw ArgumentError(
        'Smart Turn expects a 1-D mono waveform, got shape ${audio.shape}.');
  }
  final f32 =
      audio.dtype == DType.float32 ? audio : audio.astype(DType.float32);
  final samples = f32.toFloat32List();
  if (!identical(f32, audio)) f32.dispose();
  return smartTurnInputFeatures(
    samples,
    sampleRate: sampleRate,
    processor: processor,
  );
}
