/// Parakeet log-mel front-end — the SWIFT variant (`ParakeetAudio.swift`).
///
/// [parakeetLogMel] composes the shared [logMelSpectrogram] with the exact knob
/// choices `ParakeetAudio.logMelSpectrogram` makes. Those differ from the
/// parakeet-mlx `get_logmel` oracle (which [logMelSpectrogram]'s defaults
/// reproduce) at every one of the six documented divergence points; each knob
/// below cites the deciding `ParakeetAudio.swift` line.
library;

import 'dart:typed_data';

import 'package:mlx/mlx.dart';

import '../../core/dsp.dart';
import 'parakeet_config.dart';

/// Computes the Parakeet log-mel features for a mono [audio] clip, matching
/// `ParakeetAudio.logMelSpectrogram`. Returns `[1, T, features]` (float32).
///
/// Knob choices (Swift variant), each expressed through [logMelSpectrogram]:
///   * [MagnitudeMode.powerSpectrum] — `abs(stft).square()` = `Re²+Im²`
///     (ParakeetAudio.swift:34); the oracle uses `(|Re|+|Im|)²`.
///   * [windowPeriodic] = false — `hanningWindow(size: winLength)` is the
///     SYMMETRIC window (ParakeetAudio.swift:68); the oracle is periodic.
///   * [centerWindow] = true — `makeWindow` zero-centers the `winLength` window
///     into `nFft` (`left = (nFft-winLength)/2`, ParakeetAudio.swift:83-89); the
///     oracle right-pads it.
///   * [PadMode.constant] — `stft(..., padMode: .constant)`
///     (ParakeetAudio.swift:31); the oracle reflect-pads.
///   * [logGuard] = `config.logZeroGuardValue` (default `2⁻²⁴`,
///     ParakeetAudio.swift:44); the oracle hardcodes `1e-5`.
///   * [ddof] = 1 — per-feature variance divides by `max(T-1, 1)`
///     (ParakeetAudio.swift:49-50); the oracle uses ddof=0.
///
/// Slaney mel scale + Slaney norm (ParakeetAudio.swift:37-40), pre-emphasis and
/// optional pad-to are the shared front-end steps (ParakeetAudio.swift:13-23).
MlxArray parakeetLogMel(Float32List audio, PreprocessConfig config) {
  final x = MlxArray.fromFloat32(audio, <int>[audio.length]);
  try {
    return logMelSpectrogram(
      x,
      sampleRate: config.sampleRate,
      nFft: config.nFft,
      nMels: config.features,
      winLength: config.winLength,
      hopLength: config.hopLength,
      preemph: config.preemph,
      window: config.window,
      magPower: 2.0,
      logGuard: config.logZeroGuardValue,
      normalize: config.normalize,
      scale: MelScale.slaney,
      norm: MelNorm.slaney,
      padTo: config.padTo,
      padValue: config.padValue,
      padMode: PadMode.constant,
      magnitudeMode: MagnitudeMode.powerSpectrum,
      windowPeriodic: false,
      centerWindow: true,
      ddof: 1,
    );
  } finally {
    x.dispose();
  }
}
