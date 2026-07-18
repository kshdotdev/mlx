/// Dart FFI bindings to [mlx-c](https://github.com/ml-explore/mlx-c) for
/// running MLX on Apple Silicon.
///
/// This barrel exposes the core, hand-written API. The generated low-level
/// bindings (`src/ffi/mlx_bindings.dart`) and the loader are intentionally not
/// exported.
library;

import 'dart:ffi';

import 'package:ffi/ffi.dart';

import 'src/core/exceptions.dart';
import 'src/ffi/bindings.dart';
import 'src/ffi/mlx_bindings.dart';

export 'src/core/array.dart' show MlxArray;
export 'src/core/dtype.dart' show DType;
export 'src/core/eval.dart' show eval;
export 'src/core/exceptions.dart' show MlxException;
export 'src/core/stream.dart' show MlxStream, defaultStream, defaultCpuStream;

/// The package version, mirrored from `pubspec.yaml`.
const String packageVersion = '0.1.0';

/// Returns the MLX core version string (e.g. `0.31.1`).
String mlxVersion() {
  final strPtr = calloc<mlx_string>();
  try {
    strPtr.ref = b.mlx_string_new();
    check(b.mlx_version(strPtr), 'mlx_version');
    final data = b.mlx_string_data(strPtr.ref);
    return data == nullptr ? '' : data.cast<Utf8>().toDartString();
  } finally {
    b.mlx_string_free(strPtr.ref);
    calloc.free(strPtr);
  }
}
