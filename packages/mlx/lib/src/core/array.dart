import 'dart:ffi';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

import '../ffi/bindings.dart';
import '../ffi/mlx_bindings.dart';
import 'dtype.dart';
import 'eval.dart';
import 'exceptions.dart';
import 'stream.dart';

/// An owned, reference-counted MLX N-dimensional array.
///
/// The native `mlx_array` (a by-value `{void* ctx}` struct) is heap-boxed by
/// the shim so a [NativeFinalizer] can free it when this object is collected.
/// Call [dispose] for eager, deterministic release; after disposal every method
/// throws [StateError].
final class MlxArray implements Finalizable {
  MlxArray._(this._box) {
    // The finalizer runs `mlxc_box_free(_box)` if this object is GC'd without
    // an explicit dispose(). `_box` is the detach token (see dispose()).
    mlxArrayFinalizer.attach(this, _box.cast<Void>(), detach: this);
  }

  final Pointer<mlx_array> _box;
  bool _disposed = false;

  // --- Constructors ---------------------------------------------------------

  /// Creates an array from float32 [data]. Defaults to a 1-D shape.
  factory MlxArray.fromFloat32(Float32List data, [List<int>? shape]) {
    final s = shape ?? <int>[data.length];
    _validateShape(s, data.length);
    return using((Arena arena) {
      final buf = arena<Float>(data.isEmpty ? 1 : data.length);
      if (data.isNotEmpty) buf.asTypedList(data.length).setAll(0, data);
      return _fromData(arena, buf.cast<Void>(), s, DType.float32);
    });
  }

  /// Creates an array from int32 [data]. Defaults to a 1-D shape.
  factory MlxArray.fromInt32(Int32List data, [List<int>? shape]) {
    final s = shape ?? <int>[data.length];
    _validateShape(s, data.length);
    return using((Arena arena) {
      final buf = arena<Int32>(data.isEmpty ? 1 : data.length);
      if (data.isNotEmpty) buf.asTypedList(data.length).setAll(0, data);
      return _fromData(arena, buf.cast<Void>(), s, DType.int32);
    });
  }

  /// Creates a 0-D scalar array. Defaults to float32; other dtypes are reached
  /// via [astype].
  factory MlxArray.scalar(num value, [DType dtype = DType.float32]) {
    // Attach the finalizer before populating the box (see [_result]).
    final box = b.mlxc_box_new();
    final base = MlxArray._(box);
    box.ref = b.mlx_array_new_float32(value.toDouble());
    if (dtype == DType.float32) return base;
    final cast = base.astype(dtype);
    base.dispose();
    return cast;
  }

  /// Convenience: build a float32 array from a Dart [List] of doubles.
  factory MlxArray.fromList(List<double> data, List<int> shape) =>
      MlxArray.fromFloat32(Float32List.fromList(data), shape);

  static MlxArray _fromData(
    Arena arena,
    Pointer<Void> data,
    List<int> shape,
    DType dtype,
  ) {
    final dim = shape.length;
    // C `int` is 32-bit on arm64; fill an Int32 buffer then reinterpret as the
    // `Pointer<Int>` mlx_array_new_data expects.
    final shapePtr = arena<Int32>(dim == 0 ? 1 : dim);
    for (var i = 0; i < dim; i++) {
      shapePtr[i] = shape[i];
    }
    // Attach the finalizer before populating the box (see [_result]).
    final box = b.mlxc_box_new();
    final result = MlxArray._(box);
    // mlx_array_new_data copies `data`, so the arena buffer can be freed after.
    box.ref = b.mlx_array_new_data(
      data,
      shapePtr.cast<Int>(),
      dim,
      dtype.toNativeEnum(),
    );
    return result;
  }

  // --- Native access --------------------------------------------------------

  /// The underlying by-value `mlx_array` struct. Throws if disposed.
  mlx_array get native {
    if (_disposed) {
      throw StateError('MlxArray used after dispose().');
    }
    return _box.ref;
  }

  // --- Metadata -------------------------------------------------------------

  /// The array's shape.
  List<int> get shape {
    final arr = native;
    final n = b.mlx_array_ndim(arr);
    final p = b.mlx_array_shape(arr).cast<Int32>();
    return List<int>.generate(n, (i) => p[i]);
  }

  /// The number of dimensions.
  int get ndim => b.mlx_array_ndim(native);

  /// The total number of elements.
  int get size => b.mlx_array_size(native);

  /// The element type.
  DType get dtype => DType.fromNativeEnum(b.mlx_array_dtype(native));

  /// The size of one element in bytes.
  int get itemSize => b.mlx_array_itemsize(native);

  // --- Ops ------------------------------------------------------------------

  /// Runs an mlx-c op that writes its result into a freshly boxed array.
  ///
  /// The wrapper (with its [NativeFinalizer] already attached) is constructed
  /// BEFORE the checked call, so if [call] returns non-zero and [check] throws,
  /// the half-built array is still a GC-reclaimable [MlxArray] — never a leaked
  /// bare box. On failure the box keeps its null `ctx`, which `mlxc_box_free`
  /// handles safely.
  ///
  /// Every op that produces a new array MUST go through this helper so the
  /// exception-safe ordering is impossible to get wrong.
  static MlxArray _result(
    String op,
    int Function(Pointer<mlx_array> res) call,
  ) {
    final box = b.mlxc_box_new();
    final result = MlxArray._(box); // finalizer attached before the risky call
    check(call(box), op);
    return result;
  }

  /// Casts to [dtype], returning a new array (the source is unchanged).
  MlxArray astype(DType dtype) {
    final src = native; // throws if disposed
    return _result(
      'astype',
      (res) => b.mlx_astype(res, src, dtype.toNativeEnum(), defaultStream.native),
    );
  }

  // --- Readback -------------------------------------------------------------

  /// Copies the array out as a [Float32List]. Requires a float32 array.
  Float32List toFloat32List() {
    _requireDtype(DType.float32, 'toFloat32List');
    eval(<MlxArray>[this]);
    final n = size;
    if (n == 0) return Float32List(0);
    final p = b.mlx_array_data_float32(native);
    return Float32List.fromList(p.asTypedList(n));
  }

  /// Copies the array out as an [Int32List]. Requires an int32 array.
  Int32List toInt32List() {
    _requireDtype(DType.int32, 'toInt32List');
    eval(<MlxArray>[this]);
    final n = size;
    if (n == 0) return Int32List(0);
    final p = b.mlx_array_data_int32(native);
    return Int32List.fromList(p.asTypedList(n));
  }

  /// Reads a scalar float32 value. Requires a float32 array of size 1.
  double item() {
    _requireDtype(DType.float32, 'item');
    eval(<MlxArray>[this]);
    return using((Arena arena) {
      final out = arena<Float>();
      check(b.mlx_array_item_float32(out, native), 'item');
      return out.value;
    });
  }

  /// Reads a scalar int32 value. Requires an int32 array of size 1.
  int itemInt() {
    _requireDtype(DType.int32, 'itemInt');
    eval(<MlxArray>[this]);
    return using((Arena arena) {
      final out = arena<Int32>();
      check(b.mlx_array_item_int32(out, native), 'itemInt');
      return out.value;
    });
  }

  // --- Lifecycle ------------------------------------------------------------

  /// Eagerly frees the native array. Idempotent; subsequent use throws
  /// [StateError].
  void dispose() {
    if (_disposed) return;
    _disposed = true;
    mlxArrayFinalizer.detach(this);
    b.mlxc_box_free(_box.cast<Void>());
  }

  @override
  String toString() {
    if (_disposed) return 'MlxArray(disposed)';
    return 'MlxArray(shape=$shape, dtype=${dtype.name})';
  }

  // --- Helpers --------------------------------------------------------------

  void _requireDtype(DType expected, String op) {
    final actual = dtype; // also asserts not disposed
    if (actual != expected) {
      throw ArgumentError(
        '$op requires a ${expected.name} array but this array is '
        '${actual.name}; cast with astype(${expected.name}) first.',
      );
    }
  }

  static void _validateShape(List<int> shape, int elementCount) {
    final product = shape.fold<int>(1, (a, b) => a * b);
    if (product != elementCount) {
      throw ArgumentError(
        'shape $shape implies $product element(s) but got $elementCount.',
      );
    }
  }
}
