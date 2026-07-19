import 'package:mlx/mlx.dart';
import 'package:mlx_audio/src/core/dsp.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

void main() {
  group('window goldens (vs numpy)', () {
    final cases = <String, MlxArray Function()>{
      'win_hann_sym': () => hanningWindow(400),
      'win_hann_per': () => hanningWindow(400, periodic: true),
      'win_hamming_sym': () => hammingWindow(400, periodic: false),
      'win_hamming_per': () => hammingWindow(400),
      'win_blackman_sym': () => blackmanWindow(400),
      'win_bartlett_sym': () => bartlettWindow(400),
    };
    for (final entry in cases.entries) {
      test(entry.key, () {
        final g = GoldenCase.load(entry.key);
        final w = entry.value();
        expectAllClose(w, g.output(0), atol: g.atol, rtol: g.rtol);
        w.dispose();
        g.dispose();
      });
    }
  });

  test('melFilters slaney == librosa filterbank [128, 257]', () {
    final g = GoldenCase.load('melfilters_slaney');
    final fb = melFilters(
      sampleRate: 16000,
      nFft: 512,
      nMels: 128,
      fMin: 0,
      fMax: 8000,
      scale: MelScale.slaney,
      norm: MelNorm.slaney,
    ); // [nFreqs=257, nMels=128]
    final fbT = fb.transposed(); // [128, 257] to match librosa orientation
    expectAllClose(fbT, g.output(0), atol: g.atol, rtol: g.rtol);
    fb.dispose();
    fbT.dispose();
    g.dispose();
  });

  test('stft magnitude (Parakeet framing: hann-400 centered, constant pad)', () {
    final g = GoldenCase.load('stft_mag_synth');
    // Symmetric hann(400) centered into a length-512 window (DSP.swift makeWindow).
    final left = zeros([56]);
    final base = hanningWindow(400);
    final right = zeros([56]);
    final window = concatenated([left, base, right]); // [512]

    final res = stft(
      g.input(0),
      nFft: 512,
      hopLength: 160,
      winLength: 512,
      window: window,
      padMode: PadMode.constant,
    );
    final mag = sqrt(add(square(res.real), square(res.imag)));
    expectAllClose(mag, g.output(0), atol: g.atol, rtol: g.rtol);

    for (final a in [left, base, right, window, res.real, res.imag, mag]) {
      a.dispose();
    }
    g.dispose();
  });

  group('logMelSpectrogram == parakeet_mlx get_logmel (L2 parity)', () {
    for (final name in [
      'logmel_falseturn2s',
      'logmel_falseturn_unaligned',
      'logmel_synth',
    ]) {
      test(name, () {
        final g = GoldenCase.load(name);
        final mel = logMelSpectrogram(
          g.input(0),
          sampleRate: 16000,
          nFft: 512,
          nMels: 128,
          winLength: 400,
          hopLength: 160,
          preemph: 0.97,
          window: 'hann',
          magPower: 2.0,
          logGuard: 1e-5,
          normalize: 'per_feature',
          scale: MelScale.slaney,
          padMode: PadMode.reflect,
        );
        expect(mel.shape, equals(g.output(0).shape));
        expectAllClose(mel, g.output(0), atol: g.atol, rtol: g.rtol);
        mel.dispose();
        g.dispose();
      });
    }
  });
}
