import 'package:ffi/ffi.dart';

import '../core/array.dart';
import '../core/stream.dart';
import '../ffi/bindings.dart';
import '../ffi/mlx_bindings.dart';
import 'util.dart';

/// Elementwise math, matmul, the softmax family, `which`, and the arithmetic /
/// comparison operators. Free-function naming mirrors mlx-swift.

MlxArray _unary(String name, MlxArray a, UnaryOp op) =>
    MlxArray.fromOp(name, (res) => op(res, a.native, defaultStream.native));

MlxArray _binary(String name, MlxArray a, MlxArray other, BinaryOp op) =>
    MlxArray.fromOp(
        name, (res) => op(res, a.native, other.native, defaultStream.native));

// --- Elementwise binary -----------------------------------------------------

/// Elementwise `a + other` (with broadcasting).
MlxArray add(MlxArray a, MlxArray other) => _binary('add', a, other, b.mlx_add);

/// Elementwise `a - other` (with broadcasting).
MlxArray subtract(MlxArray a, MlxArray other) =>
    _binary('subtract', a, other, b.mlx_subtract);

/// Elementwise `a * other` (with broadcasting).
MlxArray multiply(MlxArray a, MlxArray other) =>
    _binary('multiply', a, other, b.mlx_multiply);

/// Elementwise `a / other` (with broadcasting).
MlxArray divide(MlxArray a, MlxArray other) =>
    _binary('divide', a, other, b.mlx_divide);

/// Elementwise `a ** other` (with broadcasting).
MlxArray power(MlxArray a, MlxArray other) =>
    _binary('power', a, other, b.mlx_power);

/// Elementwise maximum of [a] and [other].
MlxArray maximum(MlxArray a, MlxArray other) =>
    _binary('maximum', a, other, b.mlx_maximum);

/// Elementwise minimum of [a] and [other].
MlxArray minimum(MlxArray a, MlxArray other) =>
    _binary('minimum', a, other, b.mlx_minimum);

/// Matrix product of [a] and [other] (batched over leading dims).
MlxArray matmul(MlxArray a, MlxArray other) =>
    _binary('matmul', a, other, b.mlx_matmul);

// --- Elementwise unary ------------------------------------------------------

/// Elementwise negation.
MlxArray negative(MlxArray a) => _unary('negative', a, b.mlx_negative);

/// Elementwise absolute value.
MlxArray abs(MlxArray a) => _unary('abs', a, b.mlx_abs);

/// Elementwise square.
MlxArray square(MlxArray a) => _unary('square', a, b.mlx_square);

/// Elementwise square root.
MlxArray sqrt(MlxArray a) => _unary('sqrt', a, b.mlx_sqrt);

/// Elementwise reciprocal square root (`1 / sqrt(a)`).
MlxArray rsqrt(MlxArray a) => _unary('rsqrt', a, b.mlx_rsqrt);

/// Elementwise natural exponential.
MlxArray exp(MlxArray a) => _unary('exp', a, b.mlx_exp);

/// Elementwise natural logarithm.
MlxArray log(MlxArray a) => _unary('log', a, b.mlx_log);

/// Elementwise base-10 logarithm.
MlxArray log10(MlxArray a) => _unary('log10', a, b.mlx_log10);

/// Elementwise floor.
MlxArray floor(MlxArray a) => _unary('floor', a, b.mlx_floor);

/// Elementwise ceiling.
MlxArray ceil(MlxArray a) => _unary('ceil', a, b.mlx_ceil);

/// Elementwise cosine.
MlxArray cos(MlxArray a) => _unary('cos', a, b.mlx_cos);

/// Elementwise sine.
MlxArray sin(MlxArray a) => _unary('sin', a, b.mlx_sin);

/// Elementwise error function.
MlxArray erf(MlxArray a) => _unary('erf', a, b.mlx_erf);

/// Elementwise logistic sigmoid.
MlxArray sigmoid(MlxArray a) => _unary('sigmoid', a, b.mlx_sigmoid);

/// Elementwise hyperbolic tangent.
MlxArray tanh(MlxArray a) => _unary('tanh', a, b.mlx_tanh);

/// Elementwise real part (identity for real inputs; used to read rfft output).
MlxArray real(MlxArray a) => _unary('real', a, b.mlx_real);

/// Elementwise imaginary part (used to read rfft output).
MlxArray imag(MlxArray a) => _unary('imag', a, b.mlx_imag);

/// Rounds each element to [decimals] decimal places (default: nearest integer).
MlxArray round(MlxArray a, {int decimals = 0}) => MlxArray.fromOp('round',
    (res) => b.mlx_round(res, a.native, decimals, defaultStream.native));

/// Clips the values of [a] into `[min, max]`. Either bound may be omitted.
MlxArray clip(MlxArray a, {num? min, num? max}) {
  MlxArray? loBox;
  MlxArray? hiBox;
  final mlx_array lo = min == null
      ? b.mlx_array_new()
      : (loBox = MlxArray.scalar(min, a.dtype)).native;
  final mlx_array hi = max == null
      ? b.mlx_array_new()
      : (hiBox = MlxArray.scalar(max, a.dtype)).native;
  try {
    return MlxArray.fromOp(
      'clip',
      (res) => b.mlx_clip(res, a.native, lo, hi, defaultStream.native),
    );
  } finally {
    loBox?.dispose();
    hiBox?.dispose();
  }
}

// --- Softmax family ---------------------------------------------------------

/// Softmax of [a] along [axis] (default: last axis).
MlxArray softmax(MlxArray a, {int axis = -1, bool precise = false}) {
  final ax = normalizeAxis(axis, a.ndim);
  return MlxArray.fromOp(
      'softmax',
      (res) =>
          b.mlx_softmax_axis(res, a.native, ax, precise, defaultStream.native));
}

/// Log-sum-exp reduction of [a] over [axes] (default: all axes).
MlxArray logSumExp(MlxArray a, {List<int>? axes, bool keepDims = false}) {
  if (axes == null) {
    return MlxArray.fromOp('logSumExp',
        (res) => b.mlx_logsumexp(res, a.native, keepDims, defaultStream.native));
  }
  final norm = normalizeAxes(axes, a.ndim);
  return using((Arena arena) {
    final axesPtr = intVec(arena, norm);
    return MlxArray.fromOp(
        'logSumExp',
        (res) => b.mlx_logsumexp_axes(
            res, a.native, axesPtr, norm.length, keepDims, defaultStream.native));
  });
}

/// Log-softmax of [a] along [axis]: `a - logSumExp(a, axis, keepDims: true)`.
///
/// mlx-c exposes no `log_softmax`; this derivation matches the mlx definition.
MlxArray logSoftmax(MlxArray a, {int axis = -1}) {
  final ax = normalizeAxis(axis, a.ndim);
  final lse = logSumExp(a, axes: <int>[ax], keepDims: true);
  try {
    return subtract(a, lse);
  } finally {
    lse.dispose();
  }
}

/// Selects from [x] where [condition] is true, else from [y] (with broadcast).
///
/// mlx-swift names this `which` (Python mlx calls it `where`).
MlxArray which(MlxArray condition, MlxArray x, MlxArray y) => MlxArray.fromOp(
    'which',
    (res) => b.mlx_where(
        res, condition.native, x.native, y.native, defaultStream.native));

// --- Operators + comparison / logical methods -------------------------------

/// Arithmetic operators and named comparison / logical methods on [MlxArray].
///
/// Binary operands are another [MlxArray] or a [num]; a scalar is promoted via
/// [MlxArray.scalar] using the receiver's dtype, then disposed after the op.
extension MlxArrayOperators on MlxArray {
  MlxArray _op(String name, Object other, BinaryOp op) {
    MlxArray? temp;
    final MlxArray rhs;
    if (other is MlxArray) {
      rhs = other;
    } else if (other is num) {
      rhs = temp = MlxArray.scalar(other, dtype);
    } else {
      throw ArgumentError(
          'Expected an MlxArray or num operand, got ${other.runtimeType}.');
    }
    try {
      return MlxArray.fromOp(
          name, (res) => op(res, native, rhs.native, defaultStream.native));
    } finally {
      temp?.dispose();
    }
  }

  /// Elementwise `this + other` (`other` is an [MlxArray] or [num]).
  MlxArray operator +(Object other) => _op('add', other, b.mlx_add);

  /// Elementwise `this - other` (`other` is an [MlxArray] or [num]).
  MlxArray operator -(Object other) => _op('subtract', other, b.mlx_subtract);

  /// Elementwise `this * other` (`other` is an [MlxArray] or [num]).
  MlxArray operator *(Object other) => _op('multiply', other, b.mlx_multiply);

  /// Elementwise `this / other` (`other` is an [MlxArray] or [num]).
  MlxArray operator /(Object other) => _op('divide', other, b.mlx_divide);

  /// Unary negation.
  MlxArray operator -() => negative(this);

  /// Elementwise `this == other`.
  MlxArray equal(Object other) => _op('equal', other, b.mlx_equal);

  /// Elementwise `this != other`.
  MlxArray notEqual(Object other) => _op('notEqual', other, b.mlx_not_equal);

  /// Elementwise `this < other`.
  MlxArray less(Object other) => _op('less', other, b.mlx_less);

  /// Elementwise `this <= other`.
  MlxArray lessEqual(Object other) => _op('lessEqual', other, b.mlx_less_equal);

  /// Elementwise `this > other`.
  MlxArray greater(Object other) => _op('greater', other, b.mlx_greater);

  /// Elementwise `this >= other`.
  MlxArray greaterEqual(Object other) =>
      _op('greaterEqual', other, b.mlx_greater_equal);

  /// Elementwise logical AND with [other].
  MlxArray logicalAnd(MlxArray other) =>
      _op('logicalAnd', other, b.mlx_logical_and);

  /// Elementwise logical OR with [other].
  MlxArray logicalOr(MlxArray other) =>
      _op('logicalOr', other, b.mlx_logical_or);

  /// Elementwise logical NOT.
  MlxArray logicalNot() => MlxArray.fromOp(
      'logicalNot', (res) => b.mlx_logical_not(res, native, defaultStream.native));
}
