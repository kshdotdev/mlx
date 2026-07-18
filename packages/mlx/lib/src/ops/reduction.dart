import 'dart:ffi';

import 'package:ffi/ffi.dart';

import '../core/array.dart';
import '../core/stream.dart';
import '../ffi/bindings.dart';
import '../ffi/mlx_bindings.dart';
import 'util.dart';

/// Reductions and orderings. Each exposes one Dart function with an optional
/// [axes] list, dispatching to the mlx-c all-elements or `*_axes` variant.

/// Reduces over all elements (no [axes]) or the explicit [axes].
MlxArray _reduce(
  String name,
  MlxArray a,
  List<int>? axes,
  bool keepDims,
  int Function(Pointer<mlx_array> res, bool keepDims) allOp,
  int Function(Pointer<mlx_array> res, Pointer<Int> axesPtr, int n, bool keepDims)
      axesOp,
) {
  if (axes == null) {
    return MlxArray.fromOp(name, (res) => allOp(res, keepDims));
  }
  final norm = normalizeAxes(axes, a.ndim);
  return using((Arena arena) {
    final axesPtr = intVec(arena, norm);
    return MlxArray.fromOp(
        name, (res) => axesOp(res, axesPtr, norm.length, keepDims));
  });
}

/// Sum over [axes] (default: all elements).
MlxArray sum(MlxArray a, {List<int>? axes, bool keepDims = false}) => _reduce(
      'sum',
      a,
      axes,
      keepDims,
      (res, kd) => b.mlx_sum(res, a.native, kd, defaultStream.native),
      (res, axp, n, kd) =>
          b.mlx_sum_axes(res, a.native, axp, n, kd, defaultStream.native),
    );

/// Mean over [axes] (default: all elements).
MlxArray mean(MlxArray a, {List<int>? axes, bool keepDims = false}) => _reduce(
      'mean',
      a,
      axes,
      keepDims,
      (res, kd) => b.mlx_mean(res, a.native, kd, defaultStream.native),
      (res, axp, n, kd) =>
          b.mlx_mean_axes(res, a.native, axp, n, kd, defaultStream.native),
    );

/// Maximum over [axes] (default: all elements).
MlxArray max(MlxArray a, {List<int>? axes, bool keepDims = false}) => _reduce(
      'max',
      a,
      axes,
      keepDims,
      (res, kd) => b.mlx_max(res, a.native, kd, defaultStream.native),
      (res, axp, n, kd) =>
          b.mlx_max_axes(res, a.native, axp, n, kd, defaultStream.native),
    );

/// Minimum over [axes] (default: all elements).
MlxArray min(MlxArray a, {List<int>? axes, bool keepDims = false}) => _reduce(
      'min',
      a,
      axes,
      keepDims,
      (res, kd) => b.mlx_min(res, a.native, kd, defaultStream.native),
      (res, axp, n, kd) =>
          b.mlx_min_axes(res, a.native, axp, n, kd, defaultStream.native),
    );

/// Product over [axes] (default: all elements).
MlxArray prod(MlxArray a, {List<int>? axes, bool keepDims = false}) => _reduce(
      'prod',
      a,
      axes,
      keepDims,
      (res, kd) => b.mlx_prod(res, a.native, kd, defaultStream.native),
      (res, axp, n, kd) =>
          b.mlx_prod_axes(res, a.native, axp, n, kd, defaultStream.native),
    );

/// Variance over [axes] (default: all elements). [ddof] is the delta degrees of
/// freedom (use `ddof: 1` for the unbiased/sample variance).
MlxArray variance(
  MlxArray a, {
  List<int>? axes,
  bool keepDims = false,
  int ddof = 0,
}) {
  if (axes == null) {
    return MlxArray.fromOp('variance',
        (res) => b.mlx_var(res, a.native, keepDims, ddof, defaultStream.native));
  }
  final norm = normalizeAxes(axes, a.ndim);
  return using((Arena arena) {
    final axesPtr = intVec(arena, norm);
    return MlxArray.fromOp(
        'variance',
        (res) => b.mlx_var_axes(
            res, a.native, axesPtr, norm.length, keepDims, ddof, defaultStream.native));
  });
}

/// Standard deviation over [axes] (default: all elements). See [variance] for
/// [ddof].
MlxArray std(
  MlxArray a, {
  List<int>? axes,
  bool keepDims = false,
  int ddof = 0,
}) {
  if (axes == null) {
    return MlxArray.fromOp('std',
        (res) => b.mlx_std(res, a.native, keepDims, ddof, defaultStream.native));
  }
  final norm = normalizeAxes(axes, a.ndim);
  return using((Arena arena) {
    final axesPtr = intVec(arena, norm);
    return MlxArray.fromOp(
        'std',
        (res) => b.mlx_std_axes(
            res, a.native, axesPtr, norm.length, keepDims, ddof, defaultStream.native));
  });
}

/// Indices of the maxima along [axis] (default: over the flattened array).
/// The result has dtype uint32.
MlxArray argMax(MlxArray a, {int? axis, bool keepDims = false}) {
  if (axis == null) {
    return MlxArray.fromOp('argMax',
        (res) => b.mlx_argmax(res, a.native, keepDims, defaultStream.native));
  }
  final ax = normalizeAxis(axis, a.ndim);
  return MlxArray.fromOp('argMax',
      (res) => b.mlx_argmax_axis(res, a.native, ax, keepDims, defaultStream.native));
}

/// Indices of the minima along [axis] (default: over the flattened array).
/// The result has dtype uint32.
MlxArray argMin(MlxArray a, {int? axis, bool keepDims = false}) {
  if (axis == null) {
    return MlxArray.fromOp('argMin',
        (res) => b.mlx_argmin(res, a.native, keepDims, defaultStream.native));
  }
  final ax = normalizeAxis(axis, a.ndim);
  return MlxArray.fromOp('argMin',
      (res) => b.mlx_argmin_axis(res, a.native, ax, keepDims, defaultStream.native));
}

/// Cumulative sum along [axis].
MlxArray cumsum(
  MlxArray a, {
  int axis = -1,
  bool reverse = false,
  bool inclusive = true,
}) {
  final ax = normalizeAxis(axis, a.ndim);
  return MlxArray.fromOp(
      'cumsum',
      (res) => b.mlx_cumsum(
          res, a.native, ax, reverse, inclusive, defaultStream.native));
}

/// Returns [a] sorted along [axis] (default: over the flattened array).
MlxArray sorted(MlxArray a, {int? axis}) {
  if (axis == null) {
    return MlxArray.fromOp(
        'sorted', (res) => b.mlx_sort(res, a.native, defaultStream.native));
  }
  final ax = normalizeAxis(axis, a.ndim);
  return MlxArray.fromOp(
      'sorted', (res) => b.mlx_sort_axis(res, a.native, ax, defaultStream.native));
}

/// Indices that sort [a] along [axis] (default: over the flattened array).
/// The result has dtype uint32.
MlxArray argSort(MlxArray a, {int? axis}) {
  if (axis == null) {
    return MlxArray.fromOp(
        'argSort', (res) => b.mlx_argsort(res, a.native, defaultStream.native));
  }
  final ax = normalizeAxis(axis, a.ndim);
  return MlxArray.fromOp('argSort',
      (res) => b.mlx_argsort_axis(res, a.native, ax, defaultStream.native));
}
