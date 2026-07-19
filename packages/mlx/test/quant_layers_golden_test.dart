// L2 layer goldens vs python mlx.nn (see gen_quant_goldens.py):
// QuantizedLinear (both the fromLinear self-quantization path and the packed
// update() path) and QuantizedEmbedding (forward lookup+dequant and asLinear).
import 'package:mlx/mlx.dart';
import 'package:test/test.dart';

import 'golden_utils.dart';

GoldenCase _load(String name) => GoldenCase.load(name, subdir: 'layers');

void main() {
  group('QuantizedLinear', () {
    for (final gsbits in const ['g64b4', 'g64b8', 'g32b4', 'g32b8']) {
      for (final biasKind in const ['bias', 'nobias']) {
        final name = 'qlinear_${gsbits}_$biasKind';

        test('$name: fromLinear quantizes + forwards like python', () {
          final c = _load(name);
          final inDims = c.intParam('in_dims');
          final outDims = c.intParam('out_dims');
          final gs = c.intParam('group_size');
          final bits = c.intParam('bits');
          final hasBias = c.boolParam('bias');

          final lin = Linear(inDims, outDims, bias: hasBias);
          lin.update(<String, MlxArray>{
            'weight': c.named('w'),
            if (hasBias) 'bias': c.named('bias'),
          });
          final ql = QuantizedLinear.fromLinear(lin, groupSize: gs, bits: bits);

          // Deterministic packing -> the self-quantized weight is bit-exact.
          expectUint32Equal(ql.paramOf('weight')!, c.named('weight'));

          final out = ql(c.input(0));
          expectAllClose(out, c.output(0), atol: c.atol, rtol: c.rtol);
          out.dispose();
          c.dispose();
        });

        test('$name: placeholder + strict update(packed) forwards like python',
            () {
          final c = _load(name);
          final inDims = c.intParam('in_dims');
          final outDims = c.intParam('out_dims');
          final gs = c.intParam('group_size');
          final bits = c.intParam('bits');
          final hasBias = c.boolParam('bias');

          final ql = QuantizedLinear(inDims, outDims,
              bias: hasBias, groupSize: gs, bits: bits);
          ql.update(<String, MlxArray>{
            'weight': c.named('weight'),
            'scales': c.named('scales'),
            'biases': c.named('biases'),
            if (hasBias) 'bias': c.named('bias'),
          });

          final out = ql(c.input(0));
          expectAllClose(out, c.output(0), atol: c.atol, rtol: c.rtol);
          out.dispose();
          c.dispose();
        });
      }
    }
  });

  group('QuantizedEmbedding', () {
    for (final gsbits in const ['g64b4', 'g32b8']) {
      final name = 'qembed_$gsbits';

      test('$name: forward (lookup + dequant) like python', () {
        final c = _load(name);
        final qe = QuantizedEmbedding(
            c.intParam('num_embeddings'), c.intParam('dims'),
            groupSize: c.intParam('group_size'), bits: c.intParam('bits'));
        qe.update(<String, MlxArray>{
          'weight': c.named('weight'),
          'scales': c.named('scales'),
          'biases': c.named('biases'),
        });
        final out = qe(c.input(0));
        expectAllClose(out, c.output(0), atol: c.atol, rtol: c.rtol);
        out.dispose();
        c.dispose();
      });

      test('$name: asLinear (tied head) like python', () {
        final c = _load(name);
        final qe = QuantizedEmbedding(
            c.intParam('num_embeddings'), c.intParam('dims'),
            groupSize: c.intParam('group_size'), bits: c.intParam('bits'));
        qe.update(<String, MlxArray>{
          'weight': c.named('weight'),
          'scales': c.named('scales'),
          'biases': c.named('biases'),
        });
        final out = qe.asLinear(c.named('in_lin'));
        expectAllClose(out, c.named('out_lin'), atol: c.atol, rtol: c.rtol);
        out.dispose();
        c.dispose();
      });
    }
  });
}
