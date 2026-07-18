import '../core/array.dart';
import '../fast/fast.dart';
import '../ops/creation.dart';
import '../ops/ops.dart';
import 'module.dart';

/// Layer normalization over the last axis (python `mlx.nn.LayerNorm`), backed by
/// the fused `mlx.fast.layer_norm` kernel.
///
/// Parameters (only when [affine]): `weight` (gamma, init 1) and, when [bias]
/// is set, `bias` (beta, init 0).
class LayerNorm extends Module {
  LayerNorm(int dims, {double eps = 1e-5, bool affine = true, bool bias = true})
      : _eps = eps {
    if (affine) {
      param('weight', ones(<int>[dims]));
      if (bias) param('bias', zeros(<int>[dims]));
    }
  }

  final double _eps;

  MlxArray call(MlxArray x) => fastLayerNorm(
        x,
        weight: paramOf('weight'),
        bias: paramOf('bias'),
        eps: _eps,
      );
}

/// Inference-only batch normalization over the channel (last) axis (python
/// `mlx.nn.BatchNorm`, evaluated with running statistics).
///
/// Parameters: `weight`/`bias` (when [affine]) plus the non-trainable
/// `running_mean`/`running_var` — registered as parameters because they live in
/// checkpoints. Computes `y = (x - running_mean) / sqrt(running_var + eps) *
/// weight + bias`. This layer never tracks/updates the running stats (no
/// training path); a rank outside 2..4 (`NC`/`NLC`/`NHWC`) is an error.
class BatchNorm extends Module {
  BatchNorm(int numFeatures, {double eps = 1e-5, bool affine = true})
      : _eps = eps {
    if (affine) {
      param('weight', ones(<int>[numFeatures]));
      param('bias', zeros(<int>[numFeatures]));
    }
    param('running_mean', zeros(<int>[numFeatures]));
    param('running_var', ones(<int>[numFeatures]));
  }

  final double _eps;

  MlxArray call(MlxArray x) {
    if (x.ndim < 2 || x.ndim > 4) {
      throw ArgumentError(
        'BatchNorm expects a rank 2-4 input (NC / NLC / NHWC), '
        'got rank ${x.ndim}.',
      );
    }
    final mean = paramOf('running_mean')!;
    final varr = paramOf('running_var')!;
    // (x - running_mean) * rsqrt(running_var + eps); [C] broadcasts over the
    // trailing channel axis.
    final centered = subtract(x, mean);
    final varEps = varr + _eps;
    final invStd = rsqrt(varEps);
    varEps.dispose();
    final normed = multiply(centered, invStd);
    centered.dispose();
    invStd.dispose();

    final weight = paramOf('weight');
    if (weight == null) return normed;
    final scaled = multiply(weight, normed);
    normed.dispose();
    final out = add(scaled, paramOf('bias')!);
    scaled.dispose();
    return out;
  }
}
