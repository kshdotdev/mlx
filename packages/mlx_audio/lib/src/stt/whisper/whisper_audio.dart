/// Whisper log-mel front-end — port of `WhisperAudio.swift`.
///
/// This is the OpenAI Whisper mel pipeline (same as `mlx_whisper.audio`), which
/// differs from the Parakeet/NeMo front-end (see `parakeet_audio.dart`): a
/// periodic Hann window of length `nFft`, numpy-`reflect` padding of `nFft/2`
/// per side, `torch.stft(center=True)`-style last-frame drop, Slaney mel
/// filterbank (fMax 8000), and the `log10` + `(x+4)/4` dynamic-range scaling.
///
/// [whisperLogMel] returns `[nMels, nFrames]` (Swift `logMelSpectrogram`);
/// [whisperEncoderFeatures] pads/trims to the 30 s window and returns
/// `[1, nFrames, nMels]` (Swift `encoderFeatures`). Every intermediate MLX array
/// is disposed eagerly.
library;

import 'dart:math' as math;
import 'dart:typed_data';

import 'package:mlx/mlx.dart';

import '../../core/dsp.dart' as dsp;
import 'whisper_config.dart';

/// Pads (right, with zeros) or trims a 1-D waveform to the 30 s Whisper window
/// (`WhisperAudioConfig.chunkLengthSamples` = 480000). Port of
/// `WhisperAudio.padOrTrimToWindow`.
MlxArray whisperPadOrTrim(MlxArray audio) {
  final target = WhisperAudioConfig.chunkLengthSamples;
  final n = audio.shape[0];
  if (n == target) {
    // Return an owned copy so the caller can dispose uniformly.
    return audio.reshaped(<int>[n]);
  }
  if (n > target) {
    return audio.sliceAxis(0, begin: 0, end: target);
  }
  return padded(audio, low: <int>[0], high: <int>[target - n]);
}

// Whisper uses only 80 or 128 mel bins; cache the filterbank per bin count.
final Map<int, MlxArray> _filterCache = <int, MlxArray>{};

/// The Slaney mel filterbank `[nFreqs, nMels]` used by the Whisper front-end
/// (fMax = sampleRate/2 = 8000, nFft = 400), cached per [nMels]. Port of
/// `WhisperAudio.melFilters`.
MlxArray whisperMelFilters(int nMels) {
  final cached = _filterCache[nMels];
  if (cached != null) return cached;
  final filters = dsp.melFilters(
    sampleRate: WhisperAudioConfig.sampleRate,
    nFft: WhisperAudioConfig.nFft,
    nMels: nMels,
    fMin: 0,
    fMax: WhisperAudioConfig.sampleRate / 2.0,
    scale: dsp.MelScale.slaney,
    norm: dsp.MelNorm.slaney,
  );
  _filterCache[nMels] = filters;
  return filters;
}

/// numpy-`reflect` padding of [pad] samples per side (edge sample excluded),
/// with a zero fallback when the signal is too short to reflect a full [pad].
/// Port of `WhisperAudio.reflectPad`.
MlxArray _reflectPad(MlxArray audio, int pad) {
  if (pad <= 0) return audio.reshaped(<int>[audio.shape[0]]);
  final n = audio.shape[0];
  if (n <= 1) {
    return padded(audio, low: <int>[pad], high: <int>[pad]);
  }
  final leftCount = math.min(pad, n - 1);
  final rightCount = math.min(pad, n - 1);
  final leftSrc = audio.sliceAxis(0, begin: 1, end: 1 + leftCount);
  final rightSrc = audio.sliceAxis(0, begin: n - 1 - rightCount, end: n - 1);
  final left = _reverse0(leftSrc);
  final right = _reverse0(rightSrc);
  leftSrc.dispose();
  rightSrc.dispose();

  final pieces = <MlxArray>[];
  final owned = <MlxArray>[];
  if (leftCount < pad) {
    final z = zeros(<int>[pad - leftCount]);
    pieces.add(z);
    owned.add(z);
  }
  pieces.add(left);
  pieces.add(audio);
  pieces.add(right);
  if (rightCount < pad) {
    final z = zeros(<int>[pad - rightCount]);
    pieces.add(z);
    owned.add(z);
  }
  final out = concatenated(pieces, axis: 0);
  left.dispose();
  right.dispose();
  for (final z in owned) {
    z.dispose();
  }
  return out;
}

/// Reverses [a] along its first axis (gather with descending indices).
MlxArray _reverse0(MlxArray a) {
  final n = a.shape[0];
  final idx = Int32List(n);
  for (var i = 0; i < n; i++) {
    idx[i] = n - 1 - i;
  }
  final idxArr = MlxArray.fromInt32(idx, <int>[n]);
  final r = take(a, idxArr, axis: 0);
  idxArr.dispose();
  return r;
}

/// The periodic Hann analysis window of length [nFft] (`0.5·(1 − cos(2πn/nFft))`,
/// divisor `nFft`), built on the host.
Float32List _hannWindow(int nFft) {
  final w = Float32List(nFft);
  for (var n = 0; n < nFft; n++) {
    w[n] = 0.5 * (1.0 - math.cos(2.0 * math.pi * n / nFft));
  }
  return w;
}

/// Computes the Whisper log-mel spectrogram of a mono, 16 kHz [audio] clip.
/// Returns `[nMels, nFrames]` (float32). Port of
/// `WhisperAudio.logMelSpectrogram`.
MlxArray whisperLogMel(MlxArray audio, {required int nMels}) {
  final nFft = WhisperAudioConfig.nFft;
  final hop = WhisperAudioConfig.hopLength;

  // `reshaped` always returns a fresh owned array (never aliases `audio`), so
  // both `mono` and `monoF32` are ours to dispose.
  final mono = audio.ndim > 1
      ? audio.reshaped(<int>[-1])
      : audio.reshaped(<int>[audio.shape[0]]);
  final monoF32 = mono.dtype == DType.float32 ? mono : mono.astype(DType.float32);

  final padded_ = _reflectPad(monoF32, nFft ~/ 2);
  if (!identical(monoF32, mono)) monoF32.dispose();
  mono.dispose();

  final nSamples = padded_.shape[0];
  final nFrames = nSamples >= nFft ? 1 + (nSamples - nFft) ~/ hop : 0;
  if (nFrames <= 0) {
    padded_.dispose();
    return zeros(<int>[nMels, 0]);
  }

  final framesView = padded_.asStrided(<int>[nFrames, nFft], <int>[hop, 1]);
  padded_.dispose();

  final win = MlxArray.fromFloat32(_hannWindow(nFft), <int>[nFft]);
  final windowed = multiply(framesView, win);
  framesView.dispose();
  win.dispose();

  final spectrum = rfft(windowed, axis: -1);
  windowed.dispose();
  final re = real(spectrum);
  final im = imag(spectrum);
  spectrum.dispose();
  final reSq = square(re);
  final imSq = square(im);
  re.dispose();
  im.dispose();
  var magnitudes = add(reSq, imSq); // [nFrames, nFreqs] = |rfft|^2
  reSq.dispose();
  imSq.dispose();

  // Drop the last frame to match torch.stft(center=True).
  final kept = magnitudes.shape[0] - 1;
  final dropped = magnitudes.sliceAxis(0, begin: 0, end: kept);
  magnitudes.dispose();
  magnitudes = dropped.transposed(<int>[1, 0]); // [nFreqs, nFrames-1]
  dropped.dispose();

  final filters = whisperMelFilters(nMels); // [nFreqs, nMels], cached
  final filtersT = filters.transposed(<int>[1, 0]); // [nMels, nFreqs]
  var melSpec = matmul(filtersT, magnitudes); // [nMels, nFrames-1]
  filtersT.dispose();
  magnitudes.dispose();

  final floor = MlxArray.scalar(1e-10);
  final clamped = maximum(melSpec, floor);
  melSpec.dispose();
  floor.dispose();
  var logSpec = log10(clamped);
  clamped.dispose();

  final maxVal = max(logSpec); // scalar
  final eight = MlxArray.scalar(8.0);
  final dynamicFloor = subtract(maxVal, eight);
  maxVal.dispose();
  eight.dispose();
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

/// Pads/trims [audio] to the 30 s window and returns the encoder input features
/// `[1, nFrames, nMels]` (float32). Port of `WhisperAudio.encoderFeatures`.
MlxArray whisperEncoderFeatures(MlxArray audio, {required int nMels}) {
  final window = whisperPadOrTrim(audio);
  final mel = whisperLogMel(window, nMels: nMels); // [nMels, nFrames]
  window.dispose();
  final t = mel.transposed(<int>[1, 0]); // [nFrames, nMels]
  mel.dispose();
  final features = t.expandedDimensions(0); // [1, nFrames, nMels]
  t.dispose();
  return features;
}
