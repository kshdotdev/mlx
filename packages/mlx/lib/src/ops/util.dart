import 'dart:ffi';

import 'package:ffi/ffi.dart';

import '../ffi/mlx_bindings.dart';

/// Shared, internal helpers for the ops layer. None of these are exported from
/// `package:mlx/mlx.dart`.

/// An mlx-c unary op: `int op(mlx_array* res, mlx_array a, mlx_stream s)`.
typedef UnaryOp = int Function(Pointer<mlx_array> res, mlx_array a, mlx_stream s);

/// An mlx-c binary op:
/// `int op(mlx_array* res, mlx_array a, mlx_array b, mlx_stream s)`.
typedef BinaryOp = int Function(
    Pointer<mlx_array> res, mlx_array a, mlx_array b, mlx_stream s);

/// Normalizes a possibly-negative [axis] against a rank of [ndim].
int normalizeAxis(int axis, int ndim) => axis < 0 ? axis + ndim : axis;

/// Normalizes each entry of [axes] against a rank of [ndim].
List<int> normalizeAxes(List<int> axes, int ndim) =>
    <int>[for (final a in axes) a < 0 ? a + ndim : a];

/// Copies [values] into a freshly [arena]-allocated C `int` buffer and returns
/// the pointer. The mlx-c ops copy the buffer synchronously, so the arena may
/// be released once the call returns.
Pointer<Int> intVec(Arena arena, List<int> values) {
  final p = arena<Int>(values.isEmpty ? 1 : values.length);
  for (var i = 0; i < values.length; i++) {
    p[i] = values[i];
  }
  return p;
}

/// Copies [values] into a freshly [arena]-allocated C `int64_t` buffer (used for
/// strides in `mlx_as_strided`).
Pointer<Int64> int64Vec(Arena arena, List<int> values) {
  final p = arena<Int64>(values.isEmpty ? 1 : values.length);
  for (var i = 0; i < values.length; i++) {
    p[i] = values[i];
  }
  return p;
}
