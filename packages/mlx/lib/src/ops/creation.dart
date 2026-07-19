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

/// Returns an `[n, m]` identity-like matrix with ones on the [k]-th diagonal
/// (default the main diagonal) and zeros elsewhere. [m] defaults to [n].
/// Mirrors `mx.eye(n, m, k, dtype)`.
MlxArray eye(int n, {int? m, int k = 0, DType dtype = DType.float32}) =>
    MlxArray.fromOp(
      'eye',
      (res) => b.mlx_eye(
          res, n, m ?? n, k, dtype.toNativeEnum(), defaultStream.native),
    );

/// Constructs an array by tiling [a] by [reps] along each axis (python
/// `mx.tile`). [reps] length should match (or broadcast against) `a.ndim`.
MlxArray tiled(MlxArray a, List<int> reps) => using((Arena arena) {
      final repsPtr = intVec(arena, reps);
      return MlxArray.fromOp(
        'tiled',
        (res) => b.mlx_tile(
            res, a.native, repsPtr, reps.length, defaultStream.native),
      );
    });

/// Repeats [a] [count] times along [axis] (python `mx.repeat`, mlx-swift
/// `repeated`). Each element (slice) is duplicated in place, not the whole array
/// (that is [tiled]).
MlxArray repeated(MlxArray a, int count, {int axis = 0}) {
  final ax = normalizeAxis(axis, a.ndim);
  return MlxArray.fromOp(
    'repeated',
    (res) => b.mlx_repeat_axis(res, a.native, count, ax, defaultStream.native),
  );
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
