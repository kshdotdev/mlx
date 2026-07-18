#include "mlxc_dart_shim.h"

#include "mlx/c/array.h"
#include "mlx/c/error.h"

#include <stdlib.h>
#include <string.h>

// Boxes mlx_array (a by-value {void* ctx} struct) on the heap so Dart's
// NativeFinalizer (which needs a void(void*) callback) can free it.
mlx_array* mlxc_box_new(void) {
  mlx_array* box = malloc(sizeof(mlx_array));
  *box = mlx_array_new();
  return box;
}

void mlxc_box_free(void* p) {
  mlx_array* box = (mlx_array*)p;
  // mlx_array_free returns int in the pinned headers; discard it.
  (void)mlx_array_free(*box);
  free(box);
}

// --- Error capture ----------------------------------------------------------
// mlx-c's default error handler prints the message and aborts the process,
// which is unacceptable for a library. Install a handler that copies the last
// message into a static buffer; the Dart layer reads it via
// mlxc_shim_last_error() and raises a Dart exception instead.
//
// NOTE: this buffer is process-global and unsynchronized. That is safe for the
// current single-isolate design (one thread drives mlx-c and reads the error
// immediately after a failed call). Revisit (thread-local storage or a lock) if
// mlx-c calls ever span multiple isolates/threads.
static char mlxc_shim_error_buf[4096];

static void mlxc_shim_error_handler(const char* msg, void* data) {
  (void)data;
  strncpy(mlxc_shim_error_buf, msg, sizeof(mlxc_shim_error_buf) - 1);
  mlxc_shim_error_buf[sizeof(mlxc_shim_error_buf) - 1] = '\0';
}

void mlxc_shim_install_error_handler(void) {
  // Signature (see mlx/c/error.h): void mlx_set_error_handler(
  //   mlx_error_handler_func handler, void* data, void (*dtor)(void*));
  // No user data and no destructor, so pass NULL for both.
  mlx_set_error_handler(mlxc_shim_error_handler, NULL, NULL);
}

const char* mlxc_shim_last_error(void) {
  return mlxc_shim_error_buf;
}
