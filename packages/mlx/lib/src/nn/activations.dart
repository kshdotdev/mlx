import 'dart:math' as math;

import '../core/array.dart';
import '../ops/ops.dart';

/// Stateless activation functions matching python `mlx.nn`.

/// Rectified linear unit: `maximum(x, 0)`.
MlxArray relu(MlxArray x) {
  final zero = MlxArray.scalar(0, x.dtype);
  try {
    return maximum(x, zero);
  } finally {
    zero.dispose();
  }
}

/// Sigmoid linear unit (SiLU / swish): `x * sigmoid(x)`.
MlxArray silu(MlxArray x) {
  final s = sigmoid(x);
  try {
    return multiply(x, s);
  } finally {
    s.dispose();
  }
}

/// Exponential linear unit: `x` where `x > 0`, else `alpha * (exp(x) - 1)`
/// (python `mlx.nn.elu`). [alpha] defaults to 1.
MlxArray elu(MlxArray x, {double alpha = 1.0}) {
  final zero = MlxArray.scalar(0, x.dtype);
  final cond = x.greater(zero);
  zero.dispose();
  final ex = exp(x);
  final exMinus1 = ex - 1;
  ex.dispose();
  final neg = exMinus1 * alpha;
  exMinus1.dispose();
  try {
    return which(cond, x, neg);
  } finally {
    cond.dispose();
    neg.dispose();
  }
}

/// Tanh approximation of the Gaussian error linear unit (python
/// `mlx.nn.gelu_approx`): `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))`.
///
/// This is the activation used by the Mimi transformer MLP (its output differs
/// from the exact [gelu] by up to ~5e-4), so it is the parity target there.
MlxArray geluApprox(MlxArray x) {
  const c0 = 0.7978845608028654; // sqrt(2 / pi)
  const c1 = 0.044715;
  final x2 = multiply(x, x);
  final x3 = multiply(x2, x);
  x2.dispose();
  final inner = x3 * c1; // 0.044715 * x^3
  x3.dispose();
  final sum = add(inner, x); // x + 0.044715 x^3
  inner.dispose();
  final scaled = sum * c0;
  sum.dispose();
  final t = tanh(scaled);
  scaled.dispose();
  final onePlus = t + 1;
  t.dispose();
  final half = x * 0.5;
  final out = multiply(half, onePlus);
  half.dispose();
  onePlus.dispose();
  return out;
}

/// Exact Gaussian error linear unit: `x * (1 + erf(x / sqrt(2))) / 2`.
MlxArray gelu(MlxArray x) {
  final scaled = x / math.sqrt2; // x / sqrt(2)
  final e = erf(scaled);
  scaled.dispose();
  final onePlus = e + 1; // 1 + erf(...)
  e.dispose();
  final xTimes = multiply(x, onePlus); // x * (1 + erf(...))
  onePlus.dispose();
  final out = xTimes / 2; // ... / 2
  xTimes.dispose();
  return out;
}
