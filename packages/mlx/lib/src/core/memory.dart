import 'dart:ffi';

import '../ffi/library.dart';

/// MLX memory-pool controls from `mlx/c/memory.h`.
///
/// These live in `libmlxc.dylib` but are not part of the generated bindings
/// (`mlx_bindings.dart` covers the array/op surface), so they are looked up
/// by hand here. The symbol is resolved lazily and cached on first use.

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
