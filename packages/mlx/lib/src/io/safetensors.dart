import 'dart:ffi';

import 'package:ffi/ffi.dart';

import '../core/array.dart';
import '../core/exceptions.dart';
import '../core/stream.dart';
import '../ffi/bindings.dart';
import '../ffi/mlx_bindings.dart';

/// Loads a `.safetensors` file into a map from tensor name to [MlxArray].
///
/// Wraps `mlx_load_safetensors`, which returns two maps: the arrays (`res_0`)
/// and string metadata (`res_1`). Only the arrays are returned here; the
/// metadata map is loaded and freed.
///
/// ## Ownership (verified against mlx-c v0.6.0 headers)
///
/// `mlx_map_string_to_array_iterator_next` (map.cpp:88) yields, per entry:
///   * `*key = it->first.data()` — a **borrowed** pointer into the map entry's
///     `std::string`, valid only while the map lives. We copy it to a Dart
///     `String` immediately, before the map is freed.
///   * `mlx_array_set_(*value, it->second)` (map.cpp:98 → private/array.h:24)
///     copy-constructs a **new, owned** `mlx::core::array` (a reference-counted
///     handle) into our box. It shares the underlying buffer via the internal
///     shared-pointer, so each extracted array survives the map being freed —
///     no `mlx_retain` (which does not exist) is needed, and each array must be
///     freed exactly once (handled by its [MlxArray] box + finalizer).
///
/// Cleanup order: the iterator is freed first, then the array map and the
/// metadata map. Because the extracted arrays are independent owned copies,
/// freeing the source map afterwards does not invalidate them.
Map<String, MlxArray> loadSafetensors(String path) => using((Arena arena) {
      final mapBox = arena<mlx_map_string_to_array>();
      mapBox.ref = b.mlx_map_string_to_array_new();
      final metaBox = arena<mlx_map_string_to_string>();
      metaBox.ref = b.mlx_map_string_to_string_new();
      final pathPtr = path.toNativeUtf8(allocator: arena);

      try {
        // The `Load` primitive is CPU-only in this MLX build (its `eval_gpu`
        // is unimplemented), so the load MUST run on the CPU stream. On Apple
        // Silicon's unified memory the resulting buffers are then usable by GPU
        // ops directly; MLX inserts the cross-stream dependency on eval.
        check(
          b.mlx_load_safetensors(
              mapBox, metaBox, pathPtr.cast(), defaultCpuStream.native),
          'loadSafetensors',
        );

        final result = <String, MlxArray>{};
        final it = b.mlx_map_string_to_array_iterator_new(mapBox.ref);
        try {
          final keyOut = arena<Pointer<Char>>();
          while (true) {
            // Status 2 == iterator exhausted (not an error); see map.cpp:94.
            final entry = MlxArray.fromOpOrNull(
              'loadSafetensors.next',
              2,
              (res) => b.mlx_map_string_to_array_iterator_next(keyOut, res, it),
            );
            if (entry == null) break;
            // Copy the borrowed key out before the map is freed.
            final key = keyOut.value.cast<Utf8>().toDartString();
            result[key] = entry;
          }
        } finally {
          b.mlx_map_string_to_array_iterator_free(it);
        }
        return result;
      } finally {
        b.mlx_map_string_to_array_free(mapBox.ref);
        b.mlx_map_string_to_string_free(metaBox.ref);
      }
    });
