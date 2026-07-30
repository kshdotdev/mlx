/// Digital signal-processing primitives for audio feature extraction.
///
/// Dart port of `Sources/MLXAudioCore/DSP.swift` plus the Parakeet log-mel
/// pipeline. The primitives (windows, `melFilters`, `stft`) mirror DSP.swift;
/// [logMelSpectrogram] reproduces the numerical ORACLE — parakeet-mlx 0.5.2's
/// `parakeet_mlx.audio.get_logmel` — which is what the committed L2 goldens are
/// generated from.
///
/// ORACLE-vs-Swift note (parakeet_audio.dart reconciles against the Swift by
/// setting the knobs below; here the goldens follow the oracle so
/// [logMelSpectrogram]'s defaults intentionally differ from
/// `ParakeetAudio.logMelSpectrogram`):
///   * window     : oracle uses a PERIODIC hann (`np.hanning(n+1)[:-1]`); the
///                  Swift `hanningWindow` is SYMMETRIC. [logMelSpectrogram] uses
///                  the periodic form (see [_melWindow]).
///   * pad mode   : oracle stft defaults to reflect; Swift Parakeet uses constant.
///   * window pad : oracle right-pads the window to n_fft; Swift centers it.
///   * magnitude  : oracle uses `(|Re| + |Im|)^magPower`; Swift uses `Re^2+Im^2`.
///   * log guard  : oracle hardcodes `log(x + 1e-5)`; Swift uses a config value.
///   * norm ddof  : oracle normalizes with ddof=0 (`mx.std`); Swift uses ddof=1.
///
/// Window convention summary (see individual functions): each window takes a
/// `periodic` flag. `periodic: false` is the SYMMETRIC form (`denom = size-1`,
/// equals `numpy.<window>(size)`); `periodic: true` is the DFT-even form
/// (`denom = size`, equals `numpy.<window>(size+1)[:-1]`, i.e. NeMo /
/// `torch.<window>(size, periodic=True)`).
library;

import 'dart:math' as math;
import 'dart:typed_data';

import 'package:mlx/mlx.dart';

/// Mel-scale variants for filterbank computation (DSP.swift `MelScale`).
enum MelScale {
  /// HTK formula: `mel = 2595 * log10(1 + f/700)`.
  htk,

  /// Slaney (Auditory Toolbox): linear below 1000 Hz, logarithmic above.
  slaney,
}

/// Mel filterbank normalization.
enum MelNorm {
  /// No area normalization (raw triangular filters).
  none,

  /// Slaney normalization: scale each filter to unit area.
  slaney,
}

/// Padding mode for [stft] centering (DSP.swift `PadMode`).
enum PadMode {
  /// Reflect padding (Whisper / parakeet-mlx default).
  reflect,

  /// Zero (constant) padding (NeMo / Sortformer).
  constant,
}

/// How [logMelSpectrogram] turns the complex STFT into a magnitude/power.
enum MagnitudeMode {
  /// `(|Re| + |Im|)^magPower` — parakeet-mlx 0.5.2 `get_logmel` (the oracle).
  absSum,

  /// `(sqrt(Re^2 + Im^2))^magPower` — true magnitude/power; with `magPower == 2`
  /// this is `Re^2 + Im^2`, matching `ParakeetAudio.swift`.
  powerSpectrum,
}

Float32List _windowValues(int size, num Function(int n, double denom) f,
    {required bool periodic}) {
  if (size <= 0) return Float32List(0);
  if (size == 1) return Float32List.fromList(<double>[1.0]);
  final denom = (periodic ? size : size - 1).toDouble();
  final out = Float64List(size);
  for (var n = 0; n < size; n++) {
    out[n] = f(n, denom).toDouble();
  }
  return Float32List.fromList(out);
}

/// Hanning window of length [size].
///
/// `0.5 * (1 - cos(2π n / denom))`. Symmetric (`periodic: false`, DSP.swift
/// `hanningWindow`) uses `denom = size-1`; periodic uses `denom = size`.
MlxArray hanningWindow(int size, {bool periodic = false}) {
  final v = _windowValues(size, periodic: periodic,
      (n, denom) => 0.5 * (1 - math.cos(2 * math.pi * n / denom)));
  return MlxArray.fromFloat32(v, [v.length]);
}

/// Hamming window of length [size].
///
/// `0.54 - 0.46 * cos(2π n / denom)`. DSP.swift's `hammingWindow` defaults to
/// periodic, so [periodic] defaults to true here.
MlxArray hammingWindow(int size, {bool periodic = true}) {
  final v = _windowValues(size, periodic: periodic,
      (n, denom) => 0.54 - 0.46 * math.cos(2 * math.pi * n / denom));
  return MlxArray.fromFloat32(v, [v.length]);
}

/// Blackman window of length [size].
///
/// `0.42 - 0.5·cos(2π n/denom) + 0.08·cos(4π n/denom)` (ParakeetAudio.swift
/// symmetric form; equals `numpy.blackman(size)`).
MlxArray blackmanWindow(int size, {bool periodic = false}) {
  final v = _windowValues(size, periodic: periodic, (n, denom) {
    final k = 2 * math.pi * n / denom;
    return 0.42 - 0.5 * math.cos(k) + 0.08 * math.cos(2 * k);
  });
  return MlxArray.fromFloat32(v, [v.length]);
}

/// Bartlett (triangular) window of length [size].
///
/// `1 - |(n - mid) / mid|` with `mid = denom/2` (equals `numpy.bartlett(size)`
/// when symmetric).
MlxArray bartlettWindow(int size, {bool periodic = false}) {
  final v = _windowValues(size, periodic: periodic, (n, denom) {
    final mid = denom / 2;
    return 1 - ((n - mid) / mid).abs();
  });
  return MlxArray.fromFloat32(v, [v.length]);
}

double _log10(double x) => math.log(x) / math.ln10;

/// Mel filterbank matrix of shape `[nFreqs, nMels]` where `nFreqs = nFft/2 + 1`.
///
/// Direct port of DSP.swift `melFilters`. With [scale] = [MelScale.slaney] and
/// [norm] = [MelNorm.slaney] this reproduces `librosa.filters.mel(norm="slaney")`
/// (the parakeet-mlx oracle filterbank) to ~1e-9. Computed in double precision
/// on the host, then stored as float32.
MlxArray melFilters({
  required int sampleRate,
  required int nFft,
  required int nMels,
  double fMin = 0,
  double? fMax,
  MelScale scale = MelScale.slaney,
  MelNorm norm = MelNorm.slaney,
}) {
  final fMaxVal = fMax ?? sampleRate / 2.0;
  final nFreqs = nFft ~/ 2 + 1;

  final allFreqs =
      List<double>.generate(nFreqs, (i) => i * sampleRate / nFft);

  late final double Function(double) hzToMel;
  late final double Function(double) melToHz;
  switch (scale) {
    case MelScale.htk:
      hzToMel = (f) => 2595.0 * _log10(1.0 + f / 700.0);
      melToHz = (m) => 700.0 * (math.pow(10.0, m / 2595.0) - 1.0);
    case MelScale.slaney:
      const fSp = 200.0 / 3.0;
      const minLogHz = 1000.0;
      final minLogMel = (minLogHz - fMin) / fSp;
      final logStep = math.log(6.4) / 27.0;
      hzToMel = (f) => f < minLogHz
          ? (f - fMin) / fSp
          : minLogMel + math.log(f / minLogHz) / logStep;
      melToHz = (m) => m < minLogMel
          ? fMin + fSp * m
          : minLogHz * math.exp(logStep * (m - minLogMel));
  }

  final mMin = hzToMel(fMin);
  final mMax = hzToMel(fMaxVal);
  final mPts = List<double>.generate(
      nMels + 2, (i) => mMin + i * (mMax - mMin) / (nMels + 1));
  final fPts = mPts.map(melToHz).toList();

  final fb = Float64List(nFreqs * nMels); // row-major [nFreqs, nMels]
  for (var i = 0; i < nFreqs; i++) {
    final f = allFreqs[i];
    for (var j = 0; j < nMels; j++) {
      final low = fPts[j];
      final center = fPts[j + 1];
      final high = fPts[j + 2];
      double v = 0;
      if (f >= low && f < center) {
        v = (f - low) / (center - low);
      } else if (f >= center && f <= high) {
        v = (high - f) / (high - center);
      }
      fb[i * nMels + j] = v;
    }
  }

  if (norm == MelNorm.slaney) {
    for (var j = 0; j < nMels; j++) {
      final enorm = 2.0 / (fPts[j + 2] - fPts[j]);
      for (var i = 0; i < nFreqs; i++) {
        fb[i * nMels + j] *= enorm;
      }
    }
  }

  return MlxArray.fromFloat32(Float32List.fromList(fb), [nFreqs, nMels]);
}

/// Reverses [a] along its first axis (gather with descending indices).
MlxArray _reverse0(MlxArray a) {
  final n = a.shape[0];
  final idx = Int32List(n);
  for (var i = 0; i < n; i++) {
    idx[i] = n - 1 - i;
  }
  final idxArr = MlxArray.fromInt32(idx, [n]);
  final r = take(a, idxArr, axis: 0);
  idxArr.dispose();
  return r;
}

/// Short-time Fourier transform of a 1-D [signal].
///
/// Framing/padding semantics follow parakeet-mlx's `stft` (which subsumes
/// DSP.swift: with `winLength == nFft` and a pre-shaped window it matches
/// DSP.swift exactly). Returns the real FFT split into `(real, imag)` parts,
/// each shaped `[numFrames, nFft/2 + 1]`.
///
/// - [winLength] defaults to [nFft]. When it differs, [window] is right-padded
///   (or truncated) to [nFft] — matching the oracle, not the Swift centering.
/// - When [center] is true (default) the signal is padded by `nFft/2` on both
///   sides using [padMode]. The frame count uses [winLength]:
///   `t = (paddedLen - winLength + hopLength) ~/ hopLength`.
({MlxArray real, MlxArray imag}) stft(
  MlxArray signal, {
  required int nFft,
  required int hopLength,
  int? winLength,
  MlxArray? window,
  PadMode padMode = PadMode.reflect,
  bool center = true,
}) {
  final winLen = winLength ?? nFft;

  var win = window ?? ones([winLen]);
  if (winLen != nFft) {
    if (winLen > nFft) {
      win = win.sliceAxis(0, begin: 0, end: nFft);
    } else {
      win = concatenated([win, zeros([nFft - winLen])]);
    }
  }

  var x = signal;
  if (center) {
    final pad = nFft ~/ 2;
    switch (padMode) {
      case PadMode.constant:
        x = padded(x, low: [pad], high: [pad], value: 0);
      case PadMode.reflect:
        final len = x.shape[0];
        final prefix = _reverse0(x.sliceAxis(0,
            begin: 1, end: math.min(pad + 1, len)));
        final suffix = _reverse0(x.sliceAxis(0,
            begin: math.max(0, len - pad - 1), end: math.max(1, len - 1)));
        x = concatenated([prefix, x, suffix]);
    }
  }

  final paddedLen = x.shape[0];
  // Frame count matches parakeet-mlx's stft exactly (uses winLen, not nFft).
  var t = (paddedLen - winLen + hopLength) ~/ hopLength;
  if (t < 1) t = 1;
  // Each frame reads nFft samples via asStrided, so the last frame needs the
  // buffer to reach `(t-1)*hop + nFft`. The oracle over-reads past its buffer
  // here (see logMelSpectrogram note); MLX happens to satisfy it because, with a
  // right-padded window, the over-read (<= nFft - winLen samples) lands in the
  // window's zero tail. We zero-pad to make the read in-bounds — same values,
  // no out-of-bounds access.
  final needed = (t - 1) * hopLength + nFft;
  if (paddedLen < needed) {
    x = concatenated([x, zeros([needed - paddedLen])]);
  }
  final frames = x.asStrided([t, nFft], [hopLength, 1]);
  final windowed = multiply(frames, win);
  final spec = rfft(windowed, axis: 1);
  return (real: real(spec), imag: imag(spec));
}

/// Builds the analysis window used by the log-mel pipeline. With
/// [periodic] true (default in [logMelSpectrogram]) this matches parakeet-mlx
/// `get_logmel` (`np.<window>(size+1)[:-1]`); with false it is the symmetric
/// `ParakeetAudio.swift` form.
MlxArray _melWindow(String name, int winLength, {required bool periodic}) {
  switch (name.toLowerCase()) {
    case 'hann':
    case 'hanning':
      return hanningWindow(winLength, periodic: periodic);
    case 'hamming':
      return hammingWindow(winLength, periodic: periodic);
    case 'blackman':
      return blackmanWindow(winLength, periodic: periodic);
    case 'bartlett':
      return bartlettWindow(winLength, periodic: periodic);
    default:
      return hanningWindow(winLength, periodic: periodic);
  }
}

/// Log-mel spectrogram matching parakeet-mlx 0.5.2 `get_logmel` (the L2 oracle).
///
/// Pipeline: optional pad-to → pre-emphasis → periodic-window STFT (reflect pad,
/// window right-padded to [nFft]) → `(|Re| + |Im|)^magPower` magnitude → Slaney
/// mel filterbank → `log(x + logGuard)` → per-feature (over time) normalization
/// with a `+1e-5` std floor (default ddof=0, configurable via [ddof]). Returns
/// shape `[1, T, nMels]`.
///
/// parakeet_audio.dart consumes these knobs: `parakeetLogMel` calls this with
/// the model config values. The defaults reproduce the oracle; the knobs express
/// the `ParakeetAudio.swift` variant by parameters alone (all six documented
/// divergences are parameterized): [magnitudeMode] (`absSum` vs `powerSpectrum`),
/// [windowPeriodic] (periodic vs symmetric window), [centerWindow] (right-pad vs
/// zero-centered pad to [nFft]), [ddof] (0 vs 1), plus [padMode] and [logGuard].
MlxArray logMelSpectrogram(
  MlxArray audio, {
  required int sampleRate,
  required int nFft,
  required int nMels,
  required int winLength,
  required int hopLength,
  double preemph = 0.97,
  String window = 'hann',
  double magPower = 2.0,
  double logGuard = 1e-5,
  String normalize = 'per_feature',
  MelScale scale = MelScale.slaney,
  MelNorm norm = MelNorm.slaney,
  int padTo = 0,
  double padValue = 0.0,
  PadMode padMode = PadMode.reflect,
  MagnitudeMode magnitudeMode = MagnitudeMode.absSum,
  bool windowPeriodic = true,
  bool centerWindow = false,
  int ddof = 0,
}) {
  var x = audio;

  if (padTo > 0 && x.shape[0] < padTo) {
    final padLength = padTo - x.shape[0];
    x = concatenated([x, full([padLength], padValue)]);
  }

  if (preemph > 0 && x.shape[0] > 1) {
    final len = x.shape[0];
    final first = x.sliceAxis(0, begin: 0, end: 1);
    final rest = subtract(
      x.sliceAxis(0, begin: 1, end: len),
      multiply(x.sliceAxis(0, begin: 0, end: len - 1),
          MlxArray.scalar(preemph)),
    );
    x = concatenated([first, rest]);
  }

  var win = _melWindow(window, winLength, periodic: windowPeriodic);
  var stftWinLength = winLength;
  if (centerWindow && winLength < nFft) {
    // Zero-centered pad to nFft (ParakeetAudio.swift makeWindow), then let stft
    // treat the window as full-length so it neither re-pads nor re-frames.
    final left = (nFft - winLength) ~/ 2;
    final right = nFft - winLength - left;
    win = concatenated([zeros([left]), win, zeros([right])]);
    stftWinLength = nFft;
  }
  final spec = stft(x,
      nFft: nFft,
      hopLength: hopLength,
      winLength: stftWinLength,
      window: win,
      padMode: padMode);

  // Magnitude: absSum = (|Re| + |Im|)^magPower (oracle); powerSpectrum =
  // (sqrt(Re^2 + Im^2))^magPower (== Re^2 + Im^2 at magPower 2, the Swift form).
  final MlxArray magBase;
  switch (magnitudeMode) {
    case MagnitudeMode.absSum:
      magBase = add(abs(spec.real), abs(spec.imag));
    case MagnitudeMode.powerSpectrum:
      magBase = sqrt(add(square(spec.real), square(spec.imag)));
  }
  final mag =
      magPower == 1.0 ? magBase : power(magBase, MlxArray.scalar(magPower));

  final filters = melFilters(
    sampleRate: sampleRate,
    nFft: nFft,
    nMels: nMels,
    fMax: sampleRate / 2.0,
    scale: scale,
    norm: norm,
  );

  // mel[t, nMels] = mag[t, nFreqs] @ filters[nFreqs, nMels]; equals the oracle's
  // (filters @ mag.T).T, so per-feature normalization over time is over axis 0.
  var mel = matmul(mag, filters);
  mel = log(add(mel, MlxArray.scalar(logGuard)));

  final MlxArray normalized;
  if (normalize == 'per_feature') {
    final mean0 = mean(mel, axes: [0], keepDims: true);
    final std0 = std(mel, axes: [0], keepDims: true, ddof: ddof);
    normalized =
        divide(subtract(mel, mean0), add(std0, MlxArray.scalar(1e-5)));
  } else {
    final meanAll = mean(mel);
    final stdAll = std(mel, ddof: ddof);
    normalized =
        divide(subtract(mel, meanAll), add(stdAll, MlxArray.scalar(1e-5)));
  }

  return normalized.expandedDimensions(0); // [1, T, nMels]
}
