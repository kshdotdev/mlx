/* Dart FFI shim for mlx-c.
 *
 * Declares the small C surface that the Dart bindings need on top of mlx-c:
 *   - heap boxing of the by-value `mlx_array` struct so Dart's NativeFinalizer
 *     (which only accepts a `void(void*)` callback) can own and free it;
 *   - a process-wide error handler that captures the last mlx-c error message
 *     into a static buffer instead of the default handler, which aborts().
 *
 * This header is the ffigen entry point for the shim symbols and is committed
 * to the repo. The dylib that backs it is built by tools/build_mlx_c.sh.
 */
#ifndef MLXC_DART_SHIM_H
#define MLXC_DART_SHIM_H

#include "mlx/c/array.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Allocate a heap `mlx_array` box initialised with `mlx_array_new()`. */
mlx_array* mlxc_box_new(void);

/* Free a box produced by `mlxc_box_new` (releases the array, then the box).
 * Signature is `void(void*)` so it can be used directly as a NativeFinalizer
 * callback. */
void mlxc_box_free(void* p);

/* Install the shim's non-aborting error handler as mlx-c's global handler.
 * Call exactly once at startup. */
void mlxc_shim_install_error_handler(void);

/* Return a pointer to the last captured error message (empty string if none).
 * The pointer is valid for the process lifetime; copy the contents out. */
const char* mlxc_shim_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* MLXC_DART_SHIM_H */
