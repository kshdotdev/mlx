import '../core/array.dart';
import '../ops/creation.dart';
import '../ops/indexing.dart';
import 'module.dart';

/// A callable token lookup: either a float [Embedding] or a
/// `QuantizedEmbedding`.
///
/// The embedding counterpart of `LinearLike` — the shared supertype a
/// `QuantizationContext` returns so model constructors thread one typed field
/// regardless of whether the checkpoint quantized this table. (python `mlx.nn`
/// likewise keeps `QuantizedEmbedding` independent of `Embedding`.)
abstract class EmbeddingLike extends Module {
  /// Gathers the rows at [indices] — `indices.shape + [dims]`.
  MlxArray call(MlxArray indices);
}

/// A lookup table mapping integer tokens to vectors (python `mlx.nn.Embedding`).
///
/// Parameter: `weight` `[numEmbeddings, dims]`. The call gathers rows at the
/// (int32) [indices] along axis 0 — equivalent to `weight[indices]`.
class Embedding extends EmbeddingLike {
  Embedding(int numEmbeddings, int dims) {
    param('weight', zeros(<int>[numEmbeddings, dims]));
  }

  @override
  MlxArray call(MlxArray indices) =>
      take(paramOf('weight')!, indices, axis: 0);
}
