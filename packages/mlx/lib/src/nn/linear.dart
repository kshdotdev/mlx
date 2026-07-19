import '../core/array.dart';
import '../ops/creation.dart';
import '../ops/indexing.dart';
import '../ops/ops.dart';
import 'module.dart';

/// A callable dense projection: either a float [Linear] or a [QuantizedLinear].
///
/// This shared supertype is the port's mechanism for construction-time
/// quantization selection (see `QuantizationContext`): a model constructor asks
/// the context for a `LinearLike` and stores/uses it uniformly, never caring
/// which concrete kind it got. It exists because — mirroring python `mlx.nn` —
/// `QuantizedLinear` is NOT a subclass of `Linear` (their weights are packed
/// differently); a common callable base lets both flow through the same typed
/// field without a post-construction registry swap that would strand a stale
/// `Linear`-typed reference.
abstract class LinearLike extends Module {
  /// Applies the projection to [x] (`[..., inDims]` → `[..., outDims]`).
  MlxArray call(MlxArray x);
}

/// Affine transform `y = x @ weight.T + bias` (python `mlx.nn.Linear`).
///
/// Parameters: `weight` `[outDims, inDims]` and, when [bias] is set, `bias`
/// `[outDims]`.
class Linear extends LinearLike {
  Linear(int inDims, int outDims, {bool bias = true}) {
    param('weight', zeros(<int>[outDims, inDims]));
    if (bias) param('bias', zeros(<int>[outDims]));
  }

  @override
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
