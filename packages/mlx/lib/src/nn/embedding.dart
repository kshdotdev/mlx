import '../core/array.dart';
import '../ops/creation.dart';
import '../ops/indexing.dart';
import 'module.dart';

/// A lookup table mapping integer tokens to vectors (python `mlx.nn.Embedding`).
///
/// Parameter: `weight` `[numEmbeddings, dims]`. The call gathers rows at the
/// (int32) [indices] along axis 0 — equivalent to `weight[indices]`.
class Embedding extends Module {
  Embedding(int numEmbeddings, int dims) {
    param('weight', zeros(<int>[numEmbeddings, dims]));
  }

  MlxArray call(MlxArray indices) =>
      take(paramOf('weight')!, indices, axis: 0);
}
