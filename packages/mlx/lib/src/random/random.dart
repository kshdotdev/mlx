import '../core/array.dart';
import '../core/stream.dart';
import '../ffi/bindings.dart';
import '../ffi/mlx_bindings.dart';
import '../ops/util.dart';

/// Random number ops from `mlx/c/random.h`.

/// Returns a PRNG key array seeded with [seed].
///
/// Wraps `mlx_random_key`. The key is an `uint32[2]` array that MLX threads
/// through the counter-based generator; two calls with the same [seed] produce
/// identical keys (and therefore identical draws). This mirrors
/// `mx.random.key(seed)` in Python MLX.
MlxArray randomKey(int seed) =>
    MlxArray.fromOp('randomKey', (res) => b.mlx_random_key(res, seed));

/// Samples class indices from unnormalized log-probabilities [logits].
///
/// Wraps `mlx_random_categorical`. One sample is drawn along [axis] (default the
/// last), so the result drops that axis (e.g. `[B, V]` logits → `[B]` indices,
/// dtype uint32). When [key] is null MLX advances its implicit global state;
/// pass an explicit [key] (see [randomKey]) for reproducible draws. Mirrors
/// `mx.random.categorical(logits, axis=axis, key=key)`.
MlxArray categorical(MlxArray logits, {int axis = -1, MlxArray? key}) {
  final ax = normalizeAxis(axis, logits.ndim);
  final mlx_array keyArr = key == null ? b.mlx_array_new() : key.native;
  return MlxArray.fromOp(
    'categorical',
    (res) => b.mlx_random_categorical(
        res, logits.native, ax, keyArr, defaultStream.native),
  );
}
