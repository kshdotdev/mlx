import 'dart:ffi';

import 'package:ffi/ffi.dart';

import '../ffi/bindings.dart';

/// An error raised by mlx-c, surfaced through the shim's error handler.
///
/// mlx-c catches C++ exceptions internally and routes their message to the
/// installed error handler, then returns a non-zero status from the failing
/// call. [check] turns that status into this exception.
class MlxException implements Exception {
  MlxException(this.message, this.op);

  /// The message captured from mlx-c (e.g. a shape or dtype mismatch).
  final String message;

  /// The wrapper operation that was in flight (e.g. `astype`, `item`).
  final String op;

  @override
  String toString() => 'MlxException($op): $message';
}

/// Throws an [MlxException] if [status] is non-zero.
///
/// Reads the last message captured by the shim error handler. Call this
/// immediately after any mlx-c op that returns a status int.
void check(int status, String op) {
  if (status == 0) return;
  final ptr = b.mlxc_shim_last_error();
  final msg = ptr == nullptr ? '' : ptr.cast<Utf8>().toDartString();
  throw MlxException(
    msg.isEmpty ? 'mlx-c returned status $status' : msg,
    op,
  );
}
