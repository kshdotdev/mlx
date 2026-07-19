import 'package:mlx/mlx.dart';
import 'package:mlx_audio/src/codecs/mimi/mimi.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

/// Weight tensors of a golden case (everything that is not an I/O tensor).
Map<String, MlxArray> weightsOf(GoldenCase g) => <String, MlxArray>{
      for (final e in g.tensors.entries)
        if (!e.key.startsWith('in_') && !e.key.startsWith('out_')) e.key: e.value,
    };

/// Concatenates single-frame `step` outputs over the whole sequence.
MlxArray runStepwise(MlxArray Function(MlxArray) step, MlxArray x, int chunk) {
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

void main() {
  group('StreamableConv1d batch == step (vs oracle golden)', () {
    test('streamable_conv1d_stride1', () {
      final g = GoldenCase.load('streamable_conv1d_stride1', subdir: 'mimi');
      final m = StreamableConv1d(
        inChannels: 4, outChannels: 6, ksize: 7, stride: 1, dilation: 1,
        groups: 1, bias: true, causal: true, padMode: 'constant',
      );
      m.update(weightsOf(g));
      final x = g.input(0);

      m.resetState();
      final batch = m(x);
      expectAllClose(batch, g.output(0), atol: g.atol, rtol: g.rtol);

      m.resetState();
      final step = runStepwise(m.step, x, 1);
      expectAllClose(step, g.output(0), atol: g.atol, rtol: g.rtol);
      expectAllClose(step, batch, atol: 1e-5);

      batch.dispose();
      step.dispose();
      m.resetState();
      g.dispose();
    });

    test('streamable_conv1d_stride2 (edge pad)', () {
      final g = GoldenCase.load('streamable_conv1d_stride2', subdir: 'mimi');
      final m = StreamableConv1d(
        inChannels: 4, outChannels: 4, ksize: 4, stride: 2, dilation: 1,
        groups: 1, bias: false, causal: true, padMode: 'edge',
      );
      m.update(weightsOf(g));
      final x = g.input(0);

      m.resetState();
      final batch = m(x);
      expectAllClose(batch, g.output(0), atol: g.atol, rtol: g.rtol);

      m.resetState();
      final step = runStepwise(m.step, x, 1);
      expectAllClose(step, g.output(0), atol: g.atol, rtol: g.rtol);
      expectAllClose(step, batch, atol: 1e-5);

      batch.dispose();
      step.dispose();
      m.resetState();
      g.dispose();
    });
  });

  group('StreamableConvTranspose1d batch == step (overlap-add, vs oracle)', () {
    test('streamable_convtranspose1d_groups1', () {
      final g = GoldenCase.load('streamable_convtranspose1d_groups1', subdir: 'mimi');
      final m = StreamableConvTranspose1d(
        inChannels: 8, outChannels: 4, ksize: 6, stride: 3, groups: 1,
        bias: true, causal: true,
      );
      m.update(weightsOf(g));
      final x = g.input(0);

      m.resetState();
      final batch = m(x);
      expectAllClose(batch, g.output(0), atol: g.atol, rtol: g.rtol);

      m.resetState();
      final step = runStepwise(m.step, x, 1);
      expectAllClose(step, g.output(0), atol: g.atol, rtol: g.rtol);
      expectAllClose(step, batch, atol: 1e-5);

      batch.dispose();
      step.dispose();
      m.resetState();
      g.dispose();
    });

    test('streamable_convtranspose1d_depthwise', () {
      final g =
          GoldenCase.load('streamable_convtranspose1d_depthwise', subdir: 'mimi');
      final m = StreamableConvTranspose1d(
        inChannels: 8, outChannels: 8, ksize: 4, stride: 2, groups: 8,
        bias: false, causal: true,
      );
      m.update(weightsOf(g));
      final x = g.input(0);

      m.resetState();
      final batch = m(x);
      expectAllClose(batch, g.output(0), atol: g.atol, rtol: g.rtol);

      m.resetState();
      final step = runStepwise(m.step, x, 1);
      expectAllClose(step, g.output(0), atol: g.atol, rtol: g.rtol);
      expectAllClose(step, batch, atol: 1e-5);

      batch.dispose();
      step.dispose();
      m.resetState();
      g.dispose();
    });
  });
}
