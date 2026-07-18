#include "mlx/c/array.h"
#include <stdlib.h>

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
