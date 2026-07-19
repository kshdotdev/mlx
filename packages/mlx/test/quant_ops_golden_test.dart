// L1 op-level quantization goldens vs python mlx (see gen_quant_goldens.py):
// quantize (EXACT packed uint32 + scales/biases), dequantize round-trip, and
// quantized_matmul. Also an L0 smoke test that the by-value mlx_optional_int /
// mlx_optional_dtype structs marshal correctly (the new FFI surface).
import 'package:mlx/mlx.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

const _combos = <String>['g64b4', 'g64b8', 'g32b4', 'g32b8'];

void main() {
  group('optional-struct marshalling (L0 smoke)', () {
    test('quantize returns the packed 3-tuple with correct shapes/dtype', () {
      // in=128, out=64, gs=64, bits=4 -> wq (64,16) uint32, scales/biases (64,2).
      final w = zeros(<int>[64, 128]);
      final (:wq, :scales, :biases) = quantize(w, groupSize: 64, bits: 4);
      expect(wq.shape, equals(<int>[64, 16]));
      expect(wq.dtype, equals(DType.uint32));
      expect(scales.shape, equals(<int>[64, 2]));
      expect(biases.shape, equals(<int>[64, 2]));
      w.dispose();
      wq.dispose();
      scales.dispose();
      biases.dispose();
    });

    test('dequantize honours the optional dtype struct (has_value true/false)',
        () {
      final w = zeros(<int>[64, 128]);
      final (:wq, :scales, :biases) = quantize(w, groupSize: 64, bits: 4);
      // has_value == false (dtype omitted): default float32.
      final d0 = dequantize(wq, scales, biases, groupSize: 64, bits: 4);
      expect(d0.shape, equals(<int>[64, 128]));
      expect(d0.dtype, equals(DType.float32));
      // has_value == true: explicit dtype flows through the struct.
      final d1 = dequantize(wq, scales, biases,
          groupSize: 64, bits: 4, dtype: DType.float16);
      expect(d1.dtype, equals(DType.float16));
      for (final a in <MlxArray>[w, wq, scales, biases, d0, d1]) {
        a.dispose();
      }
    });
  });

  group('quantize (exact packing)', () {
    for (final combo in _combos) {
      test('quant_$combo: wq exact, scales/biases close', () {
        final c = GoldenCase.load('quant_$combo', subdir: 'ops');
        final gs = c.intParam('group_size');
        final bits = c.intParam('bits');
        final (:wq, :scales, :biases) =
            quantize(c.named('w'), groupSize: gs, bits: bits);
        // Deterministic affine packing -> bit-exact uint32.
        expectUint32Equal(wq, c.named('wq'));
        expectAllClose(scales, c.named('scales'), atol: c.atol, rtol: c.rtol);
        expectAllClose(biases, c.named('biases'), atol: c.atol, rtol: c.rtol);
        wq.dispose();
        scales.dispose();
        biases.dispose();
        c.dispose();
      });
    }
  });

  group('dequantize (round-trip)', () {
    for (final combo in _combos) {
      test('quant_$combo: dequantize == python', () {
        final c = GoldenCase.load('quant_$combo', subdir: 'ops');
        final gs = c.intParam('group_size');
        final bits = c.intParam('bits');
        final dq = dequantize(c.named('wq'), c.named('scales'), c.named('biases'),
            groupSize: gs, bits: bits);
        expectAllClose(dq, c.named('dq'), atol: c.atol, rtol: c.rtol);
        dq.dispose();
        c.dispose();
      });
    }
  });

  group('quantized_matmul (transpose)', () {
    for (final combo in _combos) {
      test('quant_$combo: x @ w.T == python', () {
        final c = GoldenCase.load('quant_$combo', subdir: 'ops');
        final gs = c.intParam('group_size');
        final bits = c.intParam('bits');
        final out = quantizedMatmul(
            c.named('x'), c.named('wq'), c.named('scales'), c.named('biases'),
            transpose: true, groupSize: gs, bits: bits);
        expectAllClose(out, c.named('qmm'), atol: c.atol, rtol: c.rtol);
        out.dispose();
        c.dispose();
      });
    }
  });
}
