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
