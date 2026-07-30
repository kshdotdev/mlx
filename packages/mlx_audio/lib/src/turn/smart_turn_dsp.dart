/// Smart Turn v3.2 log-mel front-end — port of `SmartTurnDSP.swift` (the STFT /
/// mel-filterbank half) and `SmartTurnFeatures.smartTurnLogMelSpectrogram`.
///
/// This is the Whisper feature extractor with `do_normalize=True`: periodic
/// Hann(400), reflect padding of `nFft/2`, hop 160, power spectrum, an 80-bin
/// Slaney-scale / Slaney-normalized filterbank up to 8 kHz, `log10`, a
/// max-minus-8-decade dynamic-range clamp, and `(x + 4) / 4` scaling. The
/// `torch.stft(center=True)` trailing frame is dropped, so a 128000-sample
/// window yields exactly 800 mel frames.
///
/// REUSE — every primitive below was checked parameter-for-parameter against
/// `core/dsp.dart` before being reused rather than re-ported:
///   * [dsp.hanningWindow] with `periodic: true` is `0.5·(1 − cos(2πn/nFft))`,
///     i.e. `np.hanning(401)[:-1]`.
///   * [dsp.melFilters] with `(slaney, slaney, fMin 0, fMax sampleRate/2)`
///     reproduces the reference `mel_filterbank()` line for line — same
///     `f_sp = 200/3`, `min_log_hz = 1000`, `logstep = ln(6.4)/27`, the same
///     `[low, center)` / `[center, high]` triangle partition, and the same
///     `2/(high − low)` area norm.
///   * [dsp.stft] framing matches the reference exactly for a full window:
///     reflect pad → `paddedLen = 128400`, frame count
///     `(128400 − 400 + 160) ~/ 160 = 801`, and its zero-pad-to-fit guard is
///     inert because `800·160 + 400 == 128400`. The front-end always feeds it a
///     full `maxSamples` window (see `smart_turn_features.dart`), so the short-
///     signal branches of its reflect padding are never taken.
///
/// ORACLE-vs-Swift note — the goldens (and therefore this port) follow the
/// numpy ORACLE, `ectos scripts/smart-turn-parity.py:45-106`, which is what the
/// pinned fp32 ONNX graph is actually fed. Two knobs where the vendored Swift
/// disagrees with it:
///   * window : the oracle's Hann is PERIODIC; `SmartTurnDSP.swift`'s
///              `hanningWindow(size:)` is SYMMETRIC (`denom = size − 1`).
///              [smartTurnLogMel] uses the periodic form.
///   * z-norm : see `smart_turn_features.dart`.
/// Neither shows up in the Swift↔ONNX gate (max |Δp| < 0.02) but both are
/// visible at 1e-4 on the features themselves.
///
/// Every intermediate MLX array is disposed eagerly (same convention as
/// `whisper_audio.dart`).
library;

import 'package:mlx/mlx.dart';

import '../core/dsp.dart' as dsp;

/// Power-spectrum floor before `log10` (the reference's `1e-10`).
const double kSmartTurnPowerFloor = 1e-10;

/// Dynamic range kept below the per-clip maximum, in `log10` decades.
const double kSmartTurnDynamicRangeDecades = 8.0;

// The filterbank depends only on (sampleRate, nFft, nMels) and is reused across
// every window, so cache it like `whisperMelFilters` does.
final Map<String, MlxArray> _filterCache = <String, MlxArray>{};

/// The `[nFreqs, nMels]` Slaney mel filterbank used by the Smart Turn
/// front-end (`fMin` 0, `fMax` = [sampleRate]/2), cached per parameter triple.
MlxArray smartTurnMelFilters({
  required int sampleRate,
  required int nFft,
  required int nMels,
}) {
  final key = '$sampleRate/$nFft/$nMels';
  final cached = _filterCache[key];
  if (cached != null) return cached;
  final filters = dsp.melFilters(
    sampleRate: sampleRate,
    nFft: nFft,
    nMels: nMels,
    fMin: 0,
    fMax: sampleRate / 2.0,
    scale: dsp.MelScale.slaney,
    norm: dsp.MelNorm.slaney,
  );
  _filterCache[key] = filters;
  return filters;
}

/// Computes the Smart Turn log-mel spectrogram of a 1-D, [sampleRate] Hz
/// [audio] buffer. Returns `[nFrames, nMels]` (float32).
///
/// Port of `smartTurnLogMelSpectrogram` (SmartTurnFeatures.swift:65-98). The
/// caller owns the result; [audio] is not consumed.
MlxArray smartTurnLogMel(
  MlxArray audio, {
  required int sampleRate,
  required int nFft,
  required int hopLength,
  required int nMels,
}) {
  final window = dsp.hanningWindow(nFft, periodic: true);
  final spec = dsp.stft(
    audio,
    nFft: nFft,
    hopLength: hopLength,
    winLength: nFft,
    window: window,
    padMode: dsp.PadMode.reflect,
  );
  window.dispose();

  final reSq = square(spec.real);
  final imSq = square(spec.imag);
  spec.real.dispose();
  spec.imag.dispose();
  var magnitudes = add(reSq, imSq); // [nFrames, nFreqs] = |rfft|^2
  reSq.dispose();
  imSq.dispose();

  // Drop the trailing frame to match torch.stft(center=True), guarding the
  // degenerate single-frame case exactly as the Swift does.
  if (magnitudes.shape[0] > 1) {
    final kept = magnitudes.sliceAxis(0, begin: 0, end: magnitudes.shape[0] - 1);
    magnitudes.dispose();
    magnitudes = kept;
  }

  final filters = smartTurnMelFilters(
    sampleRate: sampleRate,
    nFft: nFft,
    nMels: nMels,
  ); // [nFreqs, nMels], cached — never disposed here.
  final melSpec = matmul(magnitudes, filters); // [nFrames, nMels]
  magnitudes.dispose();

  final floor = MlxArray.scalar(kSmartTurnPowerFloor);
  final clamped = maximum(melSpec, floor);
  melSpec.dispose();
  floor.dispose();
  var logSpec = log10(clamped);
  clamped.dispose();

  final maxVal = max(logSpec); // scalar over the whole clip
  final decades = MlxArray.scalar(kSmartTurnDynamicRangeDecades);
  final dynamicFloor = subtract(maxVal, decades);
  maxVal.dispose();
  decades.dispose();
  final floored = maximum(logSpec, dynamicFloor);
  logSpec.dispose();
  dynamicFloor.dispose();
  logSpec = floored;

  final four = MlxArray.scalar(4.0);
  final shifted = add(logSpec, four);
  logSpec.dispose();
  final result = divide(shifted, four);
  shifted.dispose();
  four.dispose();
  return result;
}
