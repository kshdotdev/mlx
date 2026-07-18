import 'package:ffi/ffi.dart';

import '../core/array.dart';
import '../core/stream.dart';
import '../ffi/bindings.dart';
import '../ffi/mlx_bindings.dart';

/// Fast fused kernels from `mlx/c/fast.h`.

/// Scaled dot-product attention.
///
/// Wraps `mlx_fast_scaled_dot_product_attention`. [scale] multiplies the
/// `q · kᵀ` scores. [maskMode] is passed through verbatim (the C signature
/// takes a mode string, e.g. `""` for none/array-mask or `"causal"`); [mask] is
/// an optional additive/boolean mask array used when [maskMode] is empty. The
/// `sinks` argument of the C API is not exposed (Parakeet does not use it).
MlxArray scaledDotProductAttention(
  MlxArray q,
  MlxArray k,
  MlxArray v, {
  required double scale,
  MlxArray? mask,
  String maskMode = '',
}) {
  final mlx_array maskArr = mask == null ? b.mlx_array_new() : mask.native;
  final mlx_array sinks = b.mlx_array_new(); // always null: not exposed.
  return using((Arena arena) {
    final modePtr = maskMode.toNativeUtf8(allocator: arena);
    return MlxArray.fromOp(
      'scaledDotProductAttention',
      (res) => b.mlx_fast_scaled_dot_product_attention(res, q.native, k.native,
          v.native, scale, modePtr.cast(), maskArr, sinks, defaultStream.native),
    );
  });
}

/// Fused layer normalization over the last axis.
///
/// Wraps `mlx_fast_layer_norm`. [weight] (gamma) and [bias] (beta) are optional
/// and each broadcast over the normalized last axis.
MlxArray fastLayerNorm(
  MlxArray x, {
  MlxArray? weight,
  MlxArray? bias,
  double eps = 1e-5,
}) {
  final mlx_array w = weight == null ? b.mlx_array_new() : weight.native;
  final mlx_array bArr = bias == null ? b.mlx_array_new() : bias.native;
  return MlxArray.fromOp(
    'fastLayerNorm',
    (res) => b.mlx_fast_layer_norm(res, x.native, w, bArr, eps, defaultStream.native),
  );
}

/// Fused RMS normalization over the last axis (`mlx_fast_rms_norm`). [weight]
/// (gamma) is optional.
MlxArray fastRmsNorm(MlxArray x, {MlxArray? weight, double eps = 1e-5}) {
  final mlx_array w = weight == null ? b.mlx_array_new() : weight.native;
  return MlxArray.fromOp(
    'fastRmsNorm',
    (res) => b.mlx_fast_rms_norm(res, x.native, w, eps, defaultStream.native),
  );
}
