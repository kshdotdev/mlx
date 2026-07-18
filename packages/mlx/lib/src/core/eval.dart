import '../ffi/bindings.dart';
import 'array.dart';
import 'exceptions.dart';

/// Forces evaluation of [arrays] (MLX is lazy).
///
/// Builds a temporary `mlx_vector_array`, evaluates it, and frees the vector.
/// mlx-c vectors retain/release the arrays they hold, so freeing the vector
/// releases only the vector's own references — the caller's [MlxArray]s stay
/// valid.
void eval(List<MlxArray> arrays) {
  if (arrays.isEmpty) return;
  final vec = b.mlx_vector_array_new();
  try {
    for (final a in arrays) {
      check(b.mlx_vector_array_append_value(vec, a.native), 'eval');
    }
    check(b.mlx_eval(vec), 'eval');
  } finally {
    b.mlx_vector_array_free(vec);
  }
}
