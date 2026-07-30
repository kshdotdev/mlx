import 'dart:ffi';

import 'package:ffi/ffi.dart';

import '../ffi/library.dart';

/// MLX memory-pool controls from `mlx/c/memory.h`.
///
/// These live in `libmlxc.dylib` but are not part of the generated bindings
/// (`mlx_bindings.dart` covers the array/op surface), so they are looked up
/// by hand here. The symbols are resolved lazily and cached on first use.

typedef _ClearCacheNative = Int Function();
typedef _ClearCacheDart = int Function();

_ClearCacheDart? _clearCacheFn;

/// Frees MLX's pool of cached (unused) buffers, wrapping mlx-c's
/// `mlx_clear_cache` (present since mlx-c v0.6.0). A generation loop calls this
/// periodically to keep the working set bounded on long transcripts; the C
/// status is ignored (the call cannot meaningfully fail here).
void clearCache() {
  (_clearCacheFn ??= _resolveClearCache())();
}

_ClearCacheDart _resolveClearCache() {
  final libs = openMlxLibraries();
  return libs.mlxc
      .lookupFunction<_ClearCacheNative, _ClearCacheDart>('mlx_clear_cache');
}

typedef _GetPeakMemoryNative = Int Function(Pointer<Size>);
typedef _GetPeakMemoryDart = int Function(Pointer<Size>);

_GetPeakMemoryDart? _peakMemoryFn;

/// The peak MLX device-memory footprint, in bytes, since the process started
/// (or the last [resetPeakMemory]). Wraps mlx-c's `mlx_get_peak_memory`
/// (`size_t*` out-param). Used to populate `SttOutput.peakMemoryUsage`
/// (mirroring the Swift `Memory.peakMemory`).
int peakMemoryBytes() {
  final fn = _peakMemoryFn ??= openMlxLibraries().mlxc.lookupFunction<
      _GetPeakMemoryNative, _GetPeakMemoryDart>('mlx_get_peak_memory');
  return using((Arena arena) {
    final out = arena<Size>();
    fn(out);
    return out.value;
  });
}

typedef _SetCacheLimitNative = Int Function(Pointer<Size>, Size);
typedef _SetCacheLimitDart = int Function(Pointer<Size>, int);

_SetCacheLimitDart? _setCacheLimitFn;

/// Caps the pool of cached (unused) buffers MLX keeps around, in bytes, and
/// returns the PREVIOUS limit. Wraps mlx-c's `mlx_set_cache_limit`
/// (`size_t* res, size_t limit`; the out-param carries the old value).
///
/// Allocations beyond the limit are freed on release instead of being pooled.
/// A long-lived host process that runs small, bursty inferences (the Swift
/// `GPU.set(cacheLimit:)` call sites) sets this once at model load so the
/// cache cannot grow without bound; a throughput-oriented batch job should
/// leave it alone. `0` disables caching entirely.
int setCacheLimit(int bytes) {
  if (bytes < 0) {
    throw ArgumentError.value(bytes, 'bytes', 'Cache limit must not be negative.');
  }
  final fn = _setCacheLimitFn ??= openMlxLibraries().mlxc
      .lookupFunction<_SetCacheLimitNative, _SetCacheLimitDart>(
          'mlx_set_cache_limit');
  return using((Arena arena) {
    final out = arena<Size>();
    fn(out, bytes);
    return out.value;
  });
}

typedef _ResetPeakMemoryNative = Int Function();
typedef _ResetPeakMemoryDart = int Function();

_ResetPeakMemoryDart? _resetPeakMemoryFn;

/// Resets MLX's peak-memory high-water mark to the current usage, wrapping
/// mlx-c's `mlx_reset_peak_memory`. Call before a generation run so the
/// reported peak reflects that run rather than earlier allocations.
void resetPeakMemory() {
  (_resetPeakMemoryFn ??= openMlxLibraries().mlxc.lookupFunction<
      _ResetPeakMemoryNative, _ResetPeakMemoryDart>('mlx_reset_peak_memory'))();
}
