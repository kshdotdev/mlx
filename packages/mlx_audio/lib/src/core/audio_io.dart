/// Host-side audio I/O: WAV loading (mono, `int16 / 32768` convention) and a
/// windowed-sinc polyphase resampler. Pure Dart — no MLX — since this is input
/// preparation that runs before anything touches the Metal backend.
library;

import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:wav/wav.dart';

/// Decoded audio: a [sampleRate] in Hz and mono [samples] in `[-1, 1]`.
typedef AudioData = ({int sampleRate, Float32List samples});

int _gcd(int a, int b) {
  while (b != 0) {
    final t = b;
    b = a % b;
    a = t;
  }
  return a.abs();
}

/// Loads [path] as mono audio, averaging channels.
///
/// Uses the `wav` package to decode, then re-scales to the `int16 / 32768.0`
/// (soundfile / NeMo) convention. The `wav` package normalizes PCM samples as
/// `unsigned / (2^(bits-1) - 0.5) - 1` (see wav's `intToSample`), which maps
/// full-scale-negative to exactly `-1.0` but does NOT match `s / 2^(bits-1)`
/// elsewhere (e.g. it maps 0 to `+1.5e-5`). This recovers the exact integer
/// sample and divides by `2^(bits-1)`, so full-scale-negative still reads
/// exactly `-1.0` and every value equals `int / 32768` for 16-bit. Float-format
/// WAVs are already in `[-1, 1]` and pass through unchanged.
Future<AudioData> loadAudio(String path) async {
  final wav = await Wav.readFile(path);
  final channels = wav.channels;
  final numChannels = channels.length;
  final numFrames = numChannels == 0 ? 0 : channels.first.length;

  final isFloat =
      wav.format == WavFormat.float32 || wav.format == WavFormat.float64;
  final bits = wav.format.bitsPerSample;
  final scale = (1 << (bits - 1)).toDouble(); // 32768 for 16-bit
  final readScale = scale - 0.5; // wav's intToSample divisor

  double correct(double w) {
    if (isFloat) return w;
    // Invert wav's intToSample: w = unsigned / readScale - 1.
    final unsigned = ((w + 1.0) * readScale).round();
    final signed = unsigned - scale.toInt();
    return signed / scale;
  }

  final mono = Float32List(numFrames);
  if (numChannels == 1) {
    final ch = channels[0];
    for (var i = 0; i < numFrames; i++) {
      mono[i] = correct(ch[i]);
    }
  } else {
    for (var i = 0; i < numFrames; i++) {
      var acc = 0.0;
      for (var c = 0; c < numChannels; c++) {
        acc += correct(channels[c][i]);
      }
      mono[i] = acc / numChannels;
    }
  }

  return (sampleRate: wav.samplesPerSecond, samples: mono);
}

/// Encodes mono [samples] as a 32-bit IEEE-float (WAV format tag 3) byte
/// stream at [sampleRate] Hz. No normalization or clipping — sample values are
/// written verbatim (mirrors the Swift `saveAudioArray`), so out-of-`[-1, 1]`
/// values round-trip exactly.
Uint8List encodeWavFloat32(Float32List samples, int sampleRate) {
  const numChannels = 1;
  const bitsPerSample = 32;
  const bytesPerSample = bitsPerSample ~/ 8;
  final dataSize = samples.length * bytesPerSample;
  final byteRate = sampleRate * numChannels * bytesPerSample;
  const blockAlign = numChannels * bytesPerSample;

  final buffer = ByteData(44 + dataSize);
  void ascii(int offset, String tag) {
    for (var i = 0; i < tag.length; i++) {
      buffer.setUint8(offset + i, tag.codeUnitAt(i));
    }
  }

  ascii(0, 'RIFF');
  buffer.setUint32(4, 36 + dataSize, Endian.little); // ChunkSize
  ascii(8, 'WAVE');
  ascii(12, 'fmt ');
  buffer.setUint32(16, 16, Endian.little); // Subchunk1Size (PCM/float: 16)
  buffer.setUint16(20, 3, Endian.little); // AudioFormat 3 = IEEE float
  buffer.setUint16(22, numChannels, Endian.little);
  buffer.setUint32(24, sampleRate, Endian.little);
  buffer.setUint32(28, byteRate, Endian.little);
  buffer.setUint16(32, blockAlign, Endian.little);
  buffer.setUint16(34, bitsPerSample, Endian.little);
  ascii(36, 'data');
  buffer.setUint32(40, dataSize, Endian.little); // Subchunk2Size
  var offset = 44;
  for (final s in samples) {
    buffer.setFloat32(offset, s, Endian.little);
    offset += bytesPerSample;
  }
  return buffer.buffer.asUint8List();
}

/// Writes mono [samples] to [path] as a 32-bit IEEE-float WAV at [sampleRate]
/// Hz (no normalization/clipping). Mirrors the Swift `saveAudioArray`.
void writeWavFloat32(String path, Float32List samples, int sampleRate) {
  File(path).writeAsBytesSync(encodeWavFloat32(samples, sampleRate));
}

double _sinc(double x) {
  if (x == 0.0) return 1.0;
  final px = math.pi * x;
  return math.sin(px) / px;
}

/// Resamples [x] from [from] Hz to [to] Hz with a Hann-windowed-sinc polyphase
/// filter.
///
/// The rational ratio `up/down` is reduced via gcd (48k->16k = 1:3,
/// 24k->16k = 2:3). The anti-alias/interpolation cutoff is `min(from, to)/2`
/// (i.e. `1/max(up, down)` of the upsampled Nyquist) with ~32 zero-crossings
/// per side. Each polyphase sub-filter is normalized to unit DC gain so the
/// passband is flat (<0.5 dB ripple) and amplitude is preserved. Returns a copy
/// when [from] == [to]. Output length is `round(x.length * to / from)`.
Float32List resample(Float32List x, int from, int to) {
  if (from == to) return Float32List.fromList(x);
  if (x.isEmpty) return Float32List(0);

  final g = _gcd(from, to);
  final up = to ~/ g;
  final down = from ~/ g;
  final maxRate = math.max(up, down);

  final fc = 1.0 / maxRate; // cutoff as a fraction of the upsampled Nyquist
  final halfLen = 32 * maxRate; // taps per side
  final numTaps = 2 * halfLen + 1;

  // Windowed-sinc prototype low-pass (amplitude scale is fixed by the per-phase
  // normalization below, so a leading constant is unnecessary).
  final h = Float64List(numTaps);
  for (var i = 0; i < numTaps; i++) {
    final m = (i - halfLen).toDouble();
    final w = 0.5 - 0.5 * math.cos(2 * math.pi * i / (numTaps - 1)); // Hann
    h[i] = _sinc(fc * m) * w;
  }
  // Normalize each polyphase sub-filter (taps sharing j mod up) to unit DC gain.
  final phaseSum = List<double>.filled(up, 0.0);
  for (var j = 0; j < numTaps; j++) {
    phaseSum[j % up] += h[j];
  }
  for (var j = 0; j < numTaps; j++) {
    final s = phaseSum[j % up];
    if (s != 0) h[j] /= s;
  }

  final nOut = (x.length * up / down).round();
  final y = Float32List(nOut);
  final lastIn = x.length - 1;
  for (var mIdx = 0; mIdx < nOut; mIdx++) {
    final base = mIdx * down + halfLen; // = p + halfLen
    // j = base - i*up must land in [0, numTaps); solve for the i range.
    var iMin = ((base - (numTaps - 1)) / up).ceil();
    var iMax = base ~/ up;
    if (iMin < 0) iMin = 0;
    if (iMax > lastIn) iMax = lastIn;
    var acc = 0.0;
    for (var i = iMin; i <= iMax; i++) {
      acc += x[i] * h[base - i * up];
    }
    y[mIdx] = acc;
  }
  return y;
}

/// Loads [path] as mono 16 kHz audio: [loadAudio] then [resample] to 16 kHz.
///
/// The 16 kHz output is what feeds the log-mel front-end in the Parakeet
/// pipeline.
Future<Float32List> loadAudioMono16k(String path) async {
  final audio = await loadAudio(path);
  if (audio.sampleRate == 16000) return audio.samples;
  return resample(audio.samples, audio.sampleRate, 16000);
}
