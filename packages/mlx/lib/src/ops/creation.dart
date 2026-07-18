import 'package:ffi/ffi.dart';

import '../core/array.dart';
import '../core/dtype.dart';
import '../core/stream.dart';
import '../ffi/bindings.dart';
import 'util.dart';

/// Array-creation ops. Mirrors mlx-swift free-function naming.

/// Returns an array of [shape] filled with zeros of the given [dtype].
MlxArray zeros(List<int> shape, {DType dtype = DType.float32}) =>
    using((Arena arena) {
      final shapePtr = intVec(arena, shape);
      return MlxArray.fromOp(
        'zeros',
        (res) => b.mlx_zeros(
            res, shapePtr, shape.length, dtype.toNativeEnum(), defaultStream.native),
      );
    });

/// Returns an array of [shape] filled with ones of the given [dtype].
MlxArray ones(List<int> shape, {DType dtype = DType.float32}) =>
    using((Arena arena) {
      final shapePtr = intVec(arena, shape);
      return MlxArray.fromOp(
        'ones',
        (res) => b.mlx_ones(
            res, shapePtr, shape.length, dtype.toNativeEnum(), defaultStream.native),
      );
    });

/// Returns an array of [shape] filled with [value] of the given [dtype].
MlxArray full(List<int> shape, num value, {DType dtype = DType.float32}) {
  final scalar = MlxArray.scalar(value, dtype);
  try {
    return using((Arena arena) {
      final shapePtr = intVec(arena, shape);
      return MlxArray.fromOp(
        'full',
        (res) => b.mlx_full(res, shapePtr, shape.length, scalar.native,
            dtype.toNativeEnum(), defaultStream.native),
      );
    });
  } finally {
    scalar.dispose();
  }
}

/// Returns evenly spaced values in the half-open interval `[start, stop)` with
/// spacing [step].
MlxArray arange(
  num start,
  num stop, {
  num step = 1,
  DType dtype = DType.float32,
}) =>
    MlxArray.fromOp(
      'arange',
      (res) => b.mlx_arange(res, start.toDouble(), stop.toDouble(),
          step.toDouble(), dtype.toNativeEnum(), defaultStream.native),
    );

/// Returns [num] evenly spaced values over the closed interval `[start, stop]`.
MlxArray linspace(
  num start,
  num stop, {
  int num = 50,
  DType dtype = DType.float32,
}) =>
    MlxArray.fromOp(
      'linspace',
      (res) => b.mlx_linspace(res, start.toDouble(), stop.toDouble(), num,
          dtype.toNativeEnum(), defaultStream.native),
    );
