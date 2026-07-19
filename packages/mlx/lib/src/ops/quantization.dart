import 'dart:ffi';

import 'package:ffi/ffi.dart';

import '../core/array.dart';
import '../core/dtype.dart';
import '../core/exceptions.dart';
import '../core/stream.dart';
import '../ffi/bindings.dart';
import '../ffi/mlx_bindings.dart';

/// Group-wise affine quantization ops (python `mlx.core.quantize` family).
///
/// A weight `(out, in)` is packed into `wq (out, in·bits/32)` uint32 with
/// per-group `scales`/`biases` of shape `(out, in/groupSize)`. Only the
/// `"affine"` mode is exposed. The mode string is dereferenced by mlx as a
/// `std::string`, so it is passed as a real UTF-8 pointer — NEVER null.

/// The affine quantization mode. mlx never accepts a null `mode`.
const String _affineMode = 'affine';

/// The packed weight plus its per-group `scales`/`biases`, as returned by
/// [quantize]. Each is an independently-owned [MlxArray].
typedef QuantizeResult = ({MlxArray wq, MlxArray scales, MlxArray biases});

/// Builds a by-value `mlx_optional_int` (`has_value = true`) in [arena].
mlx_optional_int _optInt(Arena arena, int value) {
  final p = arena<mlx_optional_int>();
  p.ref.value = value;
  p.ref.has_value = true;
  return p.ref;
}

/// Quantizes [w] `(out, in)` to a packed uint32 weight plus per-group
/// `scales`/`biases`, using group-wise affine quantization.
///
/// [groupSize] weights share a scale/bias; [bits] is the packed bit width
/// (4 or 8). `in` must be divisible by [groupSize] and `in·bits` by 32.
QuantizeResult quantize(MlxArray w, {int groupSize = 64, int bits = 4}) =>
    using((Arena arena) {
      final modePtr = _affineMode.toNativeUtf8(allocator: arena);
      final gs = _optInt(arena, groupSize);
      final bt = _optInt(arena, bits);
      // Affine mode has no global scale: pass a null-ctx placeholder array.
      final globalScale = b.mlx_array_new();
      final resVec = arena<mlx_vector_array>();
      resVec.ref = b.mlx_vector_array_new();
      try {
        check(
          b.mlx_quantize(resVec, w.native, gs, bt, modePtr.cast(), globalScale,
              defaultStream.native),
          'quantize',
        );
        final n = b.mlx_vector_array_size(resVec.ref);
        if (n != 3) {
          throw StateError('quantize expected 3 outputs, got $n.');
        }
        // Owned copies sharing the source buffers (see indexing._collectVector).
        final wq = MlxArray.fromOp(
            'quantize.wq', (res) => b.mlx_vector_array_get(res, resVec.ref, 0));
        final scales = MlxArray.fromOp('quantize.scales',
            (res) => b.mlx_vector_array_get(res, resVec.ref, 1));
        final biases = MlxArray.fromOp('quantize.biases',
            (res) => b.mlx_vector_array_get(res, resVec.ref, 2));
        return (wq: wq, scales: scales, biases: biases);
      } finally {
        b.mlx_vector_array_free(resVec.ref);
      }
    });

/// Reconstructs the float weight from a packed [wq] and its [scales]/[biases].
///
/// [biases] is optional (null-ctx placeholder when absent). The output dtype is
/// float32 unless [dtype] is given (flowed through the by-value
/// `mlx_optional_dtype`).
MlxArray dequantize(
  MlxArray wq,
  MlxArray scales,
  MlxArray? biases, {
  int groupSize = 64,
  int bits = 4,
  DType? dtype,
}) =>
    using((Arena arena) {
      final modePtr = _affineMode.toNativeUtf8(allocator: arena);
      final gs = _optInt(arena, groupSize);
      final bt = _optInt(arena, bits);
      final biasArr = biases == null ? b.mlx_array_new() : biases.native;
      final globalScale = b.mlx_array_new();
      final dtypeOpt = arena<mlx_optional_dtype>();
      if (dtype == null) {
        dtypeOpt.ref.has_value = false;
      } else {
        dtypeOpt.ref.valueAsInt = dtype.value;
        dtypeOpt.ref.has_value = true;
      }
      return MlxArray.fromOp(
        'dequantize',
        (res) => b.mlx_dequantize(res, wq.native, scales.native, biasArr, gs, bt,
            modePtr.cast(), globalScale, dtypeOpt.ref, defaultStream.native),
      );
    });

/// Quantized matrix product: `x @ dequantize(wq).T` when [transpose] (the
/// checkpoint layout), else `x @ dequantize(wq)`.
///
/// [biases] is optional (null-ctx placeholder when absent). [groupSize]/[bits]
/// must match how [wq] was packed.
MlxArray quantizedMatmul(
  MlxArray x,
  MlxArray wq,
  MlxArray scales,
  MlxArray? biases, {
  bool transpose = true,
  int groupSize = 64,
  int bits = 4,
}) =>
    using((Arena arena) {
      final modePtr = _affineMode.toNativeUtf8(allocator: arena);
      final gs = _optInt(arena, groupSize);
      final bt = _optInt(arena, bits);
      final biasArr = biases == null ? b.mlx_array_new() : biases.native;
      return MlxArray.fromOp(
        'quantizedMatmul',
        (res) => b.mlx_quantized_matmul(res, x.native, wq.native, scales.native,
            biasArr, transpose, gs, bt, modePtr.cast(), defaultStream.native),
      );
    });
