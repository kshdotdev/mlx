import '../core/array.dart';
import '../ops/creation.dart';
import '../ops/indexing.dart';
import '../ops/ops.dart';
import 'module.dart';

/// Affine transform `y = x @ weight.T + bias` (python `mlx.nn.Linear`).
///
/// Parameters: `weight` `[outDims, inDims]` and, when [bias] is set, `bias`
/// `[outDims]`.
class Linear extends Module {
  Linear(int inDims, int outDims, {bool bias = true}) {
    param('weight', zeros(<int>[outDims, inDims]));
    if (bias) param('bias', zeros(<int>[outDims]));
  }

  MlxArray call(MlxArray x) {
    final weight = paramOf('weight')!;
    final wt = weight.transposed();
    final y = matmul(x, wt);
    wt.dispose();
    final bias = paramOf('bias');
    if (bias == null) return y;
    final out = add(y, bias);
    y.dispose();
    return out;
  }
}
