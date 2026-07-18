import '../core/array.dart';
import '../core/stream.dart';
import '../ffi/bindings.dart';
import '../ops/util.dart';

/// Real-input FFT ops from `mlx/c/fft.h`.

/// One-dimensional real-input FFT along [axis].
///
/// The output has dtype complex64 and length `n // 2 + 1` along [axis]. When [n]
/// is null the full axis length is used. Read the result back with `real(...)`
/// and `imag(...)` (mlx-c's complex element accessors are excluded from the
/// bindings).
MlxArray rfft(MlxArray a, {int? n, int axis = -1}) {
  final ax = normalizeAxis(axis, a.ndim);
  final len = n ?? a.shape[ax];
  return MlxArray.fromOp(
      'rfft', (res) => b.mlx_fft_rfft(res, a.native, len, ax, defaultStream.native));
}

/// Inverse of [rfft]: one-dimensional real-output inverse FFT along [axis].
///
/// The complex input is transformed to a real output of length [n] along [axis]
/// (default: `2 * (a.shape[axis] - 1)`).
MlxArray irfft(MlxArray a, {int? n, int axis = -1}) {
  final ax = normalizeAxis(axis, a.ndim);
  final len = n ?? 2 * (a.shape[ax] - 1);
  return MlxArray.fromOp('irfft',
      (res) => b.mlx_fft_irfft(res, a.native, len, ax, defaultStream.native));
}
