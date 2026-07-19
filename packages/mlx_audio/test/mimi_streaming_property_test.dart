import 'package:mlx/mlx.dart';
import 'package:mlx_audio/src/codecs/mimi/mimi.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

/// Fills every parameter of [m] with small deterministic random values.
void randomize(Module m, int seed) {
  randomSeed(seed);
  final shapes = <String, List<int>>{
    for (final e in m.parameters().entries) e.key: e.value.shape,
  };
  final weights = <String, MlxArray>{
    for (final e in shapes.entries) e.key: randomNormal(e.value) * 0.1,
  };
  m.update(weights);
}

/// Concatenated single-/multi-frame `step` outputs over the whole sequence.
MlxArray stepwise(MlxArray Function(MlxArray) step, MlxArray x, int chunk) {
  final t = x.shape[2];
  final outs = <MlxArray>[];
  for (var i = 0; i < t; i += chunk) {
    final end = (i + chunk) < t ? i + chunk : t;
    final part = x.sliceAxis(2, begin: i, end: end);
    outs.add(step(part));
    part.dispose();
  }
  final cat = concatenated(outs, axis: 2);
  for (final o in outs) {
    o.dispose();
  }
  return cat;
}

SeanetConfig cfg() => const SeanetConfig(
      dimension: 16,
      channels: 1,
      causal: true,
      nfilters: 4,
      nresidualLayers: 1,
      ratios: <int>[4, 2],
      ksize: 5,
      residualKsize: 3,
      lastKsize: 3,
      dilationBase: 2,
      padMode: 'constant',
      trueSkip: true,
      compress: 2,
    );

void main() {
  // The streaming invariant: a full-sequence `call` equals the concatenation of
  // `step` calls, for any chunking. Pure Dart (no oracle) — random weights/input.
  test('StreamableConv1d: batch == step (chunks 1 and 2)', () {
    for (final stride in const [1, 2]) {
      final m = StreamableConv1d(
        inChannels: 3, outChannels: 5, ksize: 4, stride: stride, dilation: 1,
        groups: 1, bias: true, causal: true, padMode: 'edge',
      );
      randomize(m, 100 + stride);
      randomSeed(7);
      // Length divisible by the stride so `call`'s frame-completion padding is
      // zero and the streaming invariant (batch == step) holds exactly.
      final x = randomNormal(<int>[1, 3, 12]);
      m.resetState();
      final batch = m(x);
      for (final chunk in const [1, 2]) {
        m.resetState();
        final step = stepwise(m.step, x, chunk);
        expectAllClose(step, batch, atol: 1e-4);
        step.dispose();
      }
      batch.dispose();
      x.dispose();
      m.resetState();
    }
  });

  test('StreamableConvTranspose1d: batch == step (groups1 + depthwise)', () {
    final cases = <(int, int, int, int, int, bool)>[
      (6, 4, 6, 3, 1, true), // in,out,ksize,stride,groups,bias
      (6, 6, 4, 2, 6, false),
    ];
    for (final (ic, oc, k, s, gr, bias) in cases) {
      final m = StreamableConvTranspose1d(
        inChannels: ic, outChannels: oc, ksize: k, stride: s, groups: gr,
        bias: bias, causal: true,
      );
      randomize(m, 200 + s);
      randomSeed(9);
      final x = randomNormal(<int>[1, ic, 7]);
      m.resetState();
      final batch = m(x);
      for (final chunk in const [1, 2]) {
        m.resetState();
        final step = stepwise(m.step, x, chunk);
        expectAllClose(step, batch, atol: 1e-4);
        step.dispose();
      }
      batch.dispose();
      x.dispose();
      m.resetState();
    }
  });

  test('SeanetResnetBlock: batch == step (streaming_add path)', () {
    final block = SeanetResnetBlock(cfg(), 16, <(int, int)>[(3, 1), (1, 1)]);
    randomize(block, 321);
    randomSeed(11);
    final x = randomNormal(<int>[1, 16, 9]);
    block.resetState();
    final batch = block(x);
    block.resetState();
    final step = stepwise(block.step, x, 1);
    expectAllClose(step, batch, atol: 1e-4);
    batch.dispose();
    step.dispose();
    x.dispose();
    block.resetState();
  });
}
