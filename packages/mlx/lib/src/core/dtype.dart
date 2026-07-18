import '../ffi/mlx_bindings.dart';

/// MLX array element type.
///
/// The integer values mirror the `mlx_dtype` C enum in
/// `.cache/mlx-c/mlx/c/array.h` exactly (order and value). Note that in
/// mlx-c v0.6.0 `float64` sits between `float32` and `bfloat16`.
enum DType {
  bool_(0),
  uint8(1),
  uint16(2),
  uint32(3),
  uint64(4),
  int8(5),
  int16(6),
  int32(7),
  int64(8),
  float16(9),
  float32(10),
  float64(11),
  bfloat16(12),
  complex64(13);

  const DType(this.value);

  /// The underlying `mlx_dtype` integer value.
  final int value;

  /// The `mlx_dtype` integer for FFI calls that take a raw int.
  int toNative() => value;

  /// The generated ffigen enum, for FFI calls typed as `mlx_dtype_`.
  mlx_dtype_ toNativeEnum() => mlx_dtype_.fromValue(value);

  /// Maps an `mlx_dtype` integer back to a [DType].
  static DType fromNative(int value) {
    for (final d in DType.values) {
      if (d.value == value) return d;
    }
    throw ArgumentError('Unknown mlx_dtype value: $value');
  }

  /// Maps the generated ffigen enum back to a [DType].
  static DType fromNativeEnum(mlx_dtype_ dtype) => fromNative(dtype.value);
}
