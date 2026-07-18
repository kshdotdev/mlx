import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:mlx/mlx.dart';
import 'package:mlx_audio/mlx_audio.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

/// Writes a canonical 16-bit PCM WAV file with [channels] (each a list of int16
/// samples, all the same length) to a temp path and returns it.
String writeTempWav({
  required int sampleRate,
  required List<List<int>> channels,
}) {
  final numChannels = channels.length;
  final numFrames = channels.first.length;
  const bytesPerSample = 2;
  final dataSize = numFrames * numChannels * bytesPerSample;
  final byteRate = sampleRate * numChannels * bytesPerSample;
  final blockAlign = numChannels * bytesPerSample;

  final bd = ByteData(44 + dataSize);
  void setStr(int off, String s) {
    for (var i = 0; i < s.length; i++) {
      bd.setUint8(off + i, s.codeUnitAt(i));
    }
  }

  setStr(0, 'RIFF');
  bd.setUint32(4, 36 + dataSize, Endian.little);
  setStr(8, 'WAVE');
  setStr(12, 'fmt ');
  bd.setUint32(16, 16, Endian.little);
  bd.setUint16(20, 1, Endian.little); // PCM
  bd.setUint16(22, numChannels, Endian.little);
  bd.setUint32(24, sampleRate, Endian.little);
  bd.setUint32(28, byteRate, Endian.little);
  bd.setUint16(32, blockAlign, Endian.little);
  bd.setUint16(34, 16, Endian.little);
  setStr(36, 'data');
  bd.setUint32(40, dataSize, Endian.little);

  var off = 44;
  for (var f = 0; f < numFrames; f++) {
    for (var c = 0; c < numChannels; c++) {
      bd.setInt16(off, channels[c][f], Endian.little);
      off += 2;
    }
  }

  final dir = Directory.systemTemp.createTempSync('mlx_audio_wav');
  final path = '${dir.path}/tiny.wav';
  File(path).writeAsBytesSync(bd.buffer.asUint8List());
  return path;
}

double rms(Float32List x, {int skip = 0}) {
  var acc = 0.0;
  var n = 0;
  for (var i = skip; i < x.length - skip; i++) {
    acc += x[i] * x[i];
    n++;
  }
  return math.sqrt(acc / n);
}

Float32List sine(double freqHz, int sampleRate, int nSamples, {double amp = 0.5}) {
  final x = Float32List(nSamples);
  for (var i = 0; i < nSamples; i++) {
    x[i] = amp * math.sin(2 * math.pi * freqHz * i / sampleRate);
  }
  return x;
}

/// Frequency (Hz) of the dominant rfft bin of [x] sampled at [sr].
double peakFreq(Float32List x, int sr) {
  final xa = MlxArray.fromFloat32(x, [x.length]);
  final spec = rfft(xa);
  final re = real(spec);
  final im = imag(spec);
  final reL = re.toFloat32List();
  final imL = im.toFloat32List();
  var best = 0;
  var bestMag = -1.0;
  for (var k = 0; k < reL.length; k++) {
    final m = reL[k] * reL[k] + imL[k] * imL[k];
    if (m > bestMag) {
      bestMag = m;
      best = k;
    }
  }
  for (final a in [xa, spec, re, im]) {
    a.dispose();
  }
  return best * sr / x.length;
}

void main() {
  group('wav decode convention', () {
    test('int16 / 32768: full-scale-negative reads exactly -1.0', () async {
      final path = writeTempWav(
        sampleRate: 8000,
        channels: [
          [-32768, -16384, 0, 16384, 32767],
        ],
      );
      final audio = await loadAudio(path);
      expect(audio.sampleRate, 8000);
      final s = audio.samples;
      expect(s[0], closeTo(-1.0, 1e-6)); // -32768/32768
      expect(s[1], closeTo(-0.5, 1e-6)); // -16384/32768
      expect(s[2], closeTo(0.0, 1e-6)); // 0/32768
      expect(s[3], closeTo(0.5, 1e-6)); // 16384/32768
      expect(s[4], closeTo(32767 / 32768, 1e-6));
    });

    test('stereo mono mixdown averages channels', () async {
      final path = writeTempWav(
        sampleRate: 8000,
        channels: [
          [32767, 0, -32768],
          [-32768, 0, 32767],
        ],
      );
      final audio = await loadAudio(path);
      expect(audio.samples.length, 3);
      expect(audio.samples[0], closeTo((32767 / 32768 + -1.0) / 2, 1e-6));
      expect(audio.samples[1], closeTo(0.0, 1e-6));
      expect(audio.samples[2], closeTo((-1.0 + 32767 / 32768) / 2, 1e-6));
    });

    test('loadAudio(false-turn.wav) first 32000 samples == golden (/32768)',
        () async {
      final g = GoldenCase.load('logmel_falseturn2s');
      final audio = await loadAudio(fixturePath('false-turn.wav'));
      expect(audio.sampleRate, 16000);
      final first = audio.samples.sublist(0, 32000);
      final actual = MlxArray.fromFloat32(first, [32000]);
      expectAllClose(actual, g.input(0), atol: 1e-6, rtol: 0);
      actual.dispose();
      g.dispose();
    });
  });

  group('resample', () {
    test('passthrough is identity when from == to', () {
      final x = sine(440, 16000, 1000);
      final y = resample(x, 16000, 16000);
      expect(y.length, x.length);
      for (var i = 0; i < x.length; i++) {
        expect(y[i], equals(x[i]));
      }
    });

    test('1 kHz sine 48k -> 16k: peak bin, length, passband ripple', () {
      const n = 48000; // 1 s
      final x = sine(1000, 48000, n, amp: 0.5);
      final y = resample(x, 48000, 16000);

      expect(y.length, (n * 16 / 48).round()); // == 16000
      expect(y.any((v) => v.isNaN), isFalse);

      // Frequency preserved within one bin (1 Hz at N=16000, sr=16000).
      expect(peakFreq(y, 16000), closeTo(1000, 1.0));

      // Passband ripple < 0.5 dB: recovered amplitude ~ input amplitude.
      // Measure on the interior to skip filter startup/tail transients.
      final inAmp = rms(x, skip: 2000);
      final outAmp = rms(y, skip: 800);
      final db = 20 * math.log(outAmp / inAmp) / math.ln10;
      expect(db.abs(), lessThan(0.5), reason: 'ripple ${db}dB');
    });

    test('24k -> 16k on intention.wav: length ratio, no NaN, RMS preserved',
        () async {
      final audio = await loadAudio(fixturePath('intention.wav'));
      expect(audio.sampleRate, 24000);
      final y = resample(audio.samples, 24000, 16000);
      expect(y.length, (audio.samples.length * 16 / 24).round());
      expect(y.any((v) => v.isNaN), isFalse);
      final inRms = rms(audio.samples);
      final outRms = rms(y);
      expect((outRms - inRms).abs() / inRms, lessThan(0.10));
    });
  });

  group('loadAudioMono16k', () {
    test('16 kHz-native source is returned unresampled', () async {
      final raw = await loadAudio(fixturePath('false-turn.wav'));
      final mono = await loadAudioMono16k(fixturePath('false-turn.wav'));
      expect(mono.length, raw.samples.length);
    });

    test('24 kHz source is resampled to 16 kHz length', () async {
      final raw = await loadAudio(fixturePath('intention.wav'));
      final mono = await loadAudioMono16k(fixturePath('intention.wav'));
      expect(mono.length, (raw.samples.length * 16 / 24).round());
      expect(mono.any((v) => v.isNaN), isFalse);
    });
  });
}
