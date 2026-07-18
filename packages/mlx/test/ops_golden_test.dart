// L1 golden tests: every Dart op is checked against a value produced by Python
// MLX (see tools/oracle/gen_op_goldens.py). Goldens are committed; this suite
// never invokes Python. Params and tolerances come from each case's meta.json.
import 'package:mlx/mlx.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

/// Runs a single-output golden [name] through [run] and compares to `out_0`.
void _single(String name, MlxArray Function(GoldenCase c) run) {
  test(name, () {
    final c = GoldenCase.load(name);
    final out = run(c);
    expectAllClose(out, c.output(0), atol: c.atol, rtol: c.rtol);
    out.dispose();
    c.dispose();
  });
}

void main() {
  group('elementwise binary', () {
    _single('add', (c) => add(c.input(0), c.input(1)));
    _single('multiply', (c) => multiply(c.input(0), c.input(1)));
    _single('maximum', (c) => maximum(c.input(0), c.input(1)));
  });

  group('matmul', () {
    _single('matmul_2d', (c) => matmul(c.input(0), c.input(1)));
    _single('matmul_batched', (c) => matmul(c.input(0), c.input(1)));
  });

  group('elementwise unary', () {
    _single('square', (c) => square(c.input(0)));
    _single('abs', (c) => abs(c.input(0)));
    _single('exp', (c) => exp(c.input(0)));
    _single('sqrt', (c) => sqrt(c.input(0)));
    _single('log', (c) => log(c.input(0)));
    _single('sigmoid', (c) => sigmoid(c.input(0)));
    _single('tanh', (c) => tanh(c.input(0)));
    _single('erf', (c) => erf(c.input(0)));
    _single('clip',
        (c) => clip(c.input(0), min: c.doubleParam('min'), max: c.doubleParam('max')));
  });

  group('softmax family', () {
    _single('softmax', (c) => softmax(c.input(0), axis: c.intParam('axis')));
    _single('logsoftmax', (c) => logSoftmax(c.input(0), axis: c.intParam('axis')));
  });

  group('reductions', () {
    _single('reduce_sum',
        (c) => sum(c.input(0), axes: c.intList('axes'), keepDims: c.boolParam('keepDims')));
    _single('reduce_mean',
        (c) => mean(c.input(0), axes: c.intList('axes'), keepDims: c.boolParam('keepDims')));
    _single('reduce_max',
        (c) => max(c.input(0), axes: c.intList('axes'), keepDims: c.boolParam('keepDims')));
    for (final ddof in const [0, 1]) {
      _single(
          'variance_ddof$ddof',
          (c) => variance(c.input(0),
              axes: c.intList('axes'),
              keepDims: c.boolParam('keepDims'),
              ddof: c.intParam('ddof')));
      _single(
          'std_ddof$ddof',
          (c) => std(c.input(0),
              axes: c.intList('axes'),
              keepDims: c.boolParam('keepDims'),
              ddof: c.intParam('ddof')));
    }
    _single('argmax', (c) => argMax(c.input(0), axis: c.intParam('axis')));
    _single('cumsum', (c) => cumsum(c.input(0), axis: c.intParam('axis')));
  });

  group('gather', () {
    _single('take', (c) => take(c.input(0), c.input(1), axis: c.intParam('axis')));
    _single('take_along',
        (c) => takeAlong(c.input(0), c.input(1), axis: c.intParam('axis')));
  });

  group('join', () {
    _single('concatenated',
        (c) => concatenated([c.input(0), c.input(1)], axis: c.intParam('axis')));
    _single(
        'stacked', (c) => stacked([c.input(0), c.input(1)], axis: c.intParam('axis')));
  });

  group('split', () {
    test('split', () {
      final c = GoldenCase.load('split');
      final parts = split(c.input(0), c.intParam('parts'), axis: c.intParam('axis'));
      expect(parts.length, 3);
      for (var i = 0; i < parts.length; i++) {
        expectAllClose(parts[i], c.output(i), atol: c.atol, rtol: c.rtol);
        parts[i].dispose();
      }
      c.dispose();
    });
    test('split_sections', () {
      final c = GoldenCase.load('split_sections');
      final parts =
          splitSections(c.input(0), c.intList('indices'), axis: c.intParam('axis'));
      expect(parts.length, 3);
      for (var i = 0; i < parts.length; i++) {
        expectAllClose(parts[i], c.output(i), atol: c.atol, rtol: c.rtol);
        parts[i].dispose();
      }
      c.dispose();
    });
  });

  group('pad / which', () {
    _single(
        'padded',
        (c) => padded(c.input(0),
            low: c.intList('low'),
            high: c.intList('high'),
            value: c.doubleParam('value')));
    _single('which', (c) => which(c.input(0), c.input(1), c.input(2)));
  });

  group('slice', () {
    _single(
        'slice',
        (c) => c.input(0).slice(
            begin: c.intList('begin'),
            end: c.intList('end'),
            strides: c.intList('strides')));
    _single(
        'slice_axis',
        (c) => c.input(0).sliceAxis(c.intParam('axis'),
            begin: c.intParam('begin'),
            end: c.intParam('end'),
            stride: c.intParam('stride')));
  });

  group('as_strided (STFT framing)', () {
    _single(
        'as_strided_framing',
        (c) => c.input(0).asStrided(c.intList('shape'), c.intList('strides'),
            offset: c.intParam('offset')));
  });

  group('shape manipulation', () {
    _single('broadcast', (c) => broadcast(c.input(0), to: c.intList('to')));
    _single('transposed', (c) => c.input(0).transposed(c.intList('axes')));
    _single('swapped_axes',
        (c) => c.input(0).swappedAxes(c.intParam('a'), c.intParam('b')));
    _single('reshaped', (c) => c.input(0).reshaped(c.intList('shape')));
    _single('expanded_dims', (c) => c.input(0).expandedDimensions(c.intParam('axis')));
    _single('squeezed', (c) => c.input(0).squeezed(c.intList('axes')));
  });

  group('rfft', () {
    test('rfft', () {
      final c = GoldenCase.load('rfft');
      final spec = rfft(c.input(0));
      final re = real(spec);
      final im = imag(spec);
      expectAllClose(re, c.named('out_real'), atol: c.atol, rtol: c.rtol);
      expectAllClose(im, c.named('out_imag'), atol: c.atol, rtol: c.rtol);
      spec.dispose();
      re.dispose();
      im.dispose();
      c.dispose();
    });
  });

  group('scaled dot-product attention', () {
    _single('sdpa_nomask',
        (c) => scaledDotProductAttention(c.input(0), c.input(1), c.input(2),
            scale: c.doubleParam('scale')));
    _single('sdpa_mask',
        (c) => scaledDotProductAttention(c.input(0), c.input(1), c.input(2),
            scale: c.doubleParam('scale'), mask: c.input(3)));
  });

  group('fast layer norm', () {
    _single(
        'layernorm_bias',
        (c) => fastLayerNorm(c.input(0),
            weight: c.input(1), bias: c.input(2), eps: c.doubleParam('eps')));
    _single(
        'layernorm_nobias',
        (c) => fastLayerNorm(c.input(0),
            weight: c.input(1), eps: c.doubleParam('eps')));
  });

  group('astype round-trip', () {
    test('astype_bf16', () {
      final c = GoldenCase.load('astype_bf16');
      final half = c.input(0).asType(DType.bfloat16);
      final back = half.asType(DType.float32);
      expectAllClose(back, c.output(0), atol: c.atol, rtol: c.rtol);
      half.dispose();
      back.dispose();
      c.dispose();
    });
  });
}
