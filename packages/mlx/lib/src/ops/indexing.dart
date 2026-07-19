import 'dart:ffi';

import 'package:ffi/ffi.dart';

import '../core/array.dart';
import '../core/dtype.dart';
import '../core/exceptions.dart';
import '../core/stream.dart';
import '../ffi/bindings.dart';
import '../ffi/mlx_bindings.dart';
import 'util.dart';

/// Shape manipulation, concatenation/splitting, padding, gathering, and
/// slicing. Free-function and instance-method naming mirrors mlx-swift.

/// Builds an `mlx_vector_array` holding [arrays] (their buffers are shared).
/// The caller must `mlx_vector_array_free` the returned vector.
mlx_vector_array _vectorOf(List<MlxArray> arrays) {
  final vec = b.mlx_vector_array_new();
  for (final a in arrays) {
    check(b.mlx_vector_array_append_value(vec, a.native), 'vector_append');
  }
  return vec;
}

/// Runs a split-style op producing a vector of arrays, extracting each into its
/// own finalized [MlxArray] (owned copies sharing the source buffers).
List<MlxArray> _collectVector(
  String name,
  int Function(Pointer<mlx_vector_array> res) call,
) =>
    using((Arena arena) {
      final resVec = arena<mlx_vector_array>();
      resVec.ref = b.mlx_vector_array_new();
      try {
        check(call(resVec), name);
        final n = b.mlx_vector_array_size(resVec.ref);
        return <MlxArray>[
          for (var i = 0; i < n; i++)
            MlxArray.fromOp('$name.get',
                (res) => b.mlx_vector_array_get(res, resVec.ref, i)),
        ];
      } finally {
        b.mlx_vector_array_free(resVec.ref);
      }
    });

/// Concatenates [arrays] along [axis].
MlxArray concatenated(List<MlxArray> arrays, {int axis = 0}) {
  final ax = normalizeAxis(axis, arrays.first.ndim);
  final vec = _vectorOf(arrays);
  try {
    return MlxArray.fromOp('concatenated',
        (res) => b.mlx_concatenate_axis(res, vec, ax, defaultStream.native));
  } finally {
    b.mlx_vector_array_free(vec);
  }
}

/// Stacks [arrays] along a new [axis].
MlxArray stacked(List<MlxArray> arrays, {int axis = 0}) {
  final ax = normalizeAxis(axis, arrays.first.ndim + 1);
  final vec = _vectorOf(arrays);
  try {
    return MlxArray.fromOp(
        'stacked', (res) => b.mlx_stack_axis(res, vec, ax, defaultStream.native));
  } finally {
    b.mlx_vector_array_free(vec);
  }
}

/// Splits [a] into [parts] equal sections along [axis].
List<MlxArray> split(MlxArray a, int parts, {int axis = 0}) {
  final ax = normalizeAxis(axis, a.ndim);
  return _collectVector('split',
      (res) => b.mlx_split(res, a.native, parts, ax, defaultStream.native));
}

/// Splits [a] at the given [indices] (split points) along [axis].
List<MlxArray> splitSections(MlxArray a, List<int> indices, {int axis = 0}) {
  final ax = normalizeAxis(axis, a.ndim);
  return using((Arena arena) {
    final idxPtr = intVec(arena, indices);
    return _collectVector(
        'splitSections',
        (res) => b.mlx_split_sections(
            res, a.native, idxPtr, indices.length, ax, defaultStream.native));
  });
}

/// Pads [a] with [low] / [high] elements on each of [axes] (default: all axes).
///
/// [mode] selects the fill: `'constant'` (default) pads with [value];
/// `'edge'` replicates the border element (edge/replicate padding, used by the
/// Mimi streaming convs). [value] is ignored for `'edge'`.
MlxArray padded(
  MlxArray a, {
  required List<int> low,
  required List<int> high,
  num value = 0,
  List<int>? axes,
  String mode = 'constant',
}) {
  final ax = axes ?? List<int>.generate(a.ndim, (i) => i);
  final scalar = MlxArray.scalar(value, a.dtype);
  try {
    return using((Arena arena) {
      final axesPtr = intVec(arena, ax);
      final lowPtr = intVec(arena, low);
      final highPtr = intVec(arena, high);
      final modePtr = mode.toNativeUtf8(allocator: arena);
      return MlxArray.fromOp(
        'padded',
        (res) => b.mlx_pad(res, a.native, axesPtr, ax.length, lowPtr, low.length,
            highPtr, high.length, scalar.native, modePtr.cast(), defaultStream.native),
      );
    });
  } finally {
    scalar.dispose();
  }
}

/// Gathers elements of [a] at [indices]. With [axis] null the array is flattened
/// first; otherwise indexing is along [axis].
MlxArray take(MlxArray a, MlxArray indices, {int? axis}) {
  if (axis == null) {
    return MlxArray.fromOp('take',
        (res) => b.mlx_take(res, a.native, indices.native, defaultStream.native));
  }
  final ax = normalizeAxis(axis, a.ndim);
  return MlxArray.fromOp(
      'take',
      (res) =>
          b.mlx_take_axis(res, a.native, indices.native, ax, defaultStream.native));
}

/// Gathers along [axis] using per-position [indices] (same rank as [a]).
MlxArray takeAlong(MlxArray a, MlxArray indices, {required int axis}) {
  final ax = normalizeAxis(axis, a.ndim);
  return MlxArray.fromOp(
      'takeAlong',
      (res) => b.mlx_take_along_axis(
          res, a.native, indices.native, ax, defaultStream.native));
}

/// Broadcasts [a] to the shape [to].
MlxArray broadcast(MlxArray a, {required List<int> to}) => using((Arena arena) {
      final shapePtr = intVec(arena, to);
      return MlxArray.fromOp(
          'broadcast',
          (res) => b.mlx_broadcast_to(
              res, a.native, shapePtr, to.length, defaultStream.native));
    });

/// Shape-manipulation instance methods on [MlxArray].
extension MlxArrayManipulation on MlxArray {
  /// Returns [this] reshaped to [shape] (data shared).
  MlxArray reshaped(List<int> shape) => using((Arena arena) {
        final shapePtr = intVec(arena, shape);
        return MlxArray.fromOp(
            'reshaped',
            (res) => b.mlx_reshape(
                res, native, shapePtr, shape.length, defaultStream.native));
      });

  /// Transposes [this]. With [axes] null the dimension order is reversed.
  MlxArray transposed([List<int>? axes]) {
    if (axes == null) {
      return MlxArray.fromOp(
          'transposed', (res) => b.mlx_transpose(res, native, defaultStream.native));
    }
    final norm = normalizeAxes(axes, ndim);
    return using((Arena arena) {
      final axesPtr = intVec(arena, norm);
      return MlxArray.fromOp(
          'transposed',
          (res) => b.mlx_transpose_axes(
              res, native, axesPtr, norm.length, defaultStream.native));
    });
  }

  /// Swaps axes [a] and [b].
  MlxArray swappedAxes(int a, int b1) {
    final a0 = normalizeAxis(a, ndim);
    final a1 = normalizeAxis(b1, ndim);
    return MlxArray.fromOp('swappedAxes',
        (res) => b.mlx_swapaxes(res, native, a0, a1, defaultStream.native));
  }

  /// Inserts a size-1 axis at [axis].
  MlxArray expandedDimensions(int axis) {
    final ax = normalizeAxis(axis, ndim + 1);
    return MlxArray.fromOp('expandedDimensions',
        (res) => b.mlx_expand_dims(res, native, ax, defaultStream.native));
  }

  /// Removes size-1 axes. With [axes] null all size-1 axes are removed.
  MlxArray squeezed([List<int>? axes]) {
    if (axes == null) {
      return MlxArray.fromOp(
          'squeezed', (res) => b.mlx_squeeze(res, native, defaultStream.native));
    }
    final norm = normalizeAxes(axes, ndim);
    return using((Arena arena) {
      final axesPtr = intVec(arena, norm);
      return MlxArray.fromOp(
          'squeezed',
          (res) => b.mlx_squeeze_axes(
              res, native, axesPtr, norm.length, defaultStream.native));
    });
  }

  /// Flattens axes [start]..[end] (inclusive) into one. Defaults to full rank.
  MlxArray flattened({int start = 0, int end = -1}) => MlxArray.fromOp(
      'flattened', (res) => b.mlx_flatten(res, native, start, end, defaultStream.native));

  /// Returns a strided view with [shape] and [strides] (in elements), starting
  /// at [offset] elements into the buffer.
  MlxArray asStrided(List<int> shape, List<int> strides, {int offset = 0}) =>
      using((Arena arena) {
        final shapePtr = intVec(arena, shape);
        final stridesPtr = int64Vec(arena, strides);
        return MlxArray.fromOp(
            'asStrided',
            (res) => b.mlx_as_strided(res, native, shapePtr, shape.length,
                stridesPtr, strides.length, offset, defaultStream.native));
      });

  /// Casts to [dtype] (mlx-swift name; alias of [astype]).
  MlxArray asType(DType dtype) => astype(dtype);

  /// Full-rank strided slice. Omitted [begin]/[end]/[strides] default to the
  /// full range (`0`), the axis length, and `1` respectively.
  MlxArray slice({List<int>? begin, List<int>? end, List<int>? strides}) {
    final s = shape;
    final n = s.length;
    final start = begin ?? List<int>.filled(n, 0);
    final stop = end ?? s;
    final step = strides ?? List<int>.filled(n, 1);
    return using((Arena arena) {
      final startPtr = intVec(arena, start);
      final stopPtr = intVec(arena, stop);
      final stridePtr = intVec(arena, step);
      return MlxArray.fromOp(
        'slice',
        (res) => b.mlx_slice(res, native, startPtr, start.length, stopPtr,
            stop.length, stridePtr, step.length, defaultStream.native),
      );
    });
  }

  /// Convenience: slices a single [axis] to `[begin, end)` with [stride],
  /// leaving all other axes full-range. Computes the full-rank [slice] args.
  MlxArray sliceAxis(int axis, {int begin = 0, int? end, int stride = 1}) {
    final s = shape;
    final ax = normalizeAxis(axis, s.length);
    final start = List<int>.filled(s.length, 0);
    final stop = List<int>.of(s);
    final step = List<int>.filled(s.length, 1);
    start[ax] = begin;
    stop[ax] = end ?? s[ax];
    step[ax] = stride;
    return slice(begin: start, end: stop, strides: step);
  }
}
